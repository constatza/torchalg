"""Sparse-tree parity against SciPy and PyAMG on identical CSR operators.

The other sparse tests compare each kernel with its dense sibling, which in
turn is checked against PyAMG; this module closes that chain directly for
every sparse algorithm with a SciPy or PyAMG counterpart (strength graphs,
standard aggregation, prolongation smoothing, Galerkin product, Jacobi and
Gauss-Seidel relaxation, a complete aggregation level, multilevel SA, adaptive SA
with its V-cycle and PCG iteration counts, the compatible-relaxation splitting,
triangular substitution and PCG). On the CPU most of these run the native
kernels. Inputs are a 2D anisotropic Laplacian and a seeded random sparse SPD
matrix, and for the full hierarchies four realistic problems (Poisson 2D 40^2 and
3D 12^3, rotated anisotropy, a coefficient jump; ``tests/conftest.py``).

Discrete decisions (strength graphs, aggregates, level sizes, C/F splittings,
iteration counts) must be identical; continuous results agree within
``tests/support/rounding.assert_within_rounding``. PyAMG aggregates on sorted
strength graphs here (``sorted_pyamg_aggregation``), torchalg's canonical order.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pyamg
import pytest
import scipy.sparse as sp
import torch
from pyamg.aggregation.aggregate import standard_aggregation as pyamg_standard_aggregation
from pyamg.aggregation.smooth import jacobi_prolongation_smoother as pyamg_jacobi_smoother
from pyamg.classical.cr import CR as pyamg_cr
from pyamg.classical.cr import _CRsweep as pyamg_cr_sweep
from pyamg.multilevel import MultilevelSolver
from pyamg.relaxation.relaxation import block_gauss_seidel as pyamg_block_gauss_seidel
from pyamg.relaxation.relaxation import gauss_seidel as pyamg_gauss_seidel
from pyamg.relaxation.relaxation import jacobi as pyamg_jacobi
from pyamg.relaxation.smoothing import change_smoothers
from scipy.sparse.linalg import spsolve_triangular

from tests.conftest import BLOCK_NODE_DOFS, PARITY_ADAPTIVE_SEED
from tests.support.depth import from_pyamg_adaptive
from tests.support.pyamg_reference import (
    ParityProblem,
    aggregate_vector,
    as_torch_preconditioner,
    assert_hierarchy_matches_pyamg,
    assert_sa_hierarchy_matches_pyamg,
    pyamg_sa_two_level,
    pyamg_standard_aggregates,
    pyamg_strong_pairs,
    replay_draw,
    sa_level_in_basis,
    scipy_to_torch_csr,
    strong_structure,
    to_csr,
    with_pointwise_gauss_seidel,
)
from tests.support.rounding import assert_within_rounding, hierarchy_conditions
from tests.support.scipy_reference.models.result import SolverResult as SciPySolverResult
from tests.support.scipy_reference.preconditioners import CallablePreconditioner
from tests.support.scipy_reference.preconditioners import Identity as SciPyIdentity
from tests.support.scipy_reference.scipy_wrapper import SciPyCGSolver
from torchalg import LoopPolicy, pcg
from torchalg.models import SolverResult
from torchalg.monitoring import TraceMode
from torchalg.multigrid import VCycle, keep_torch_cycle
from torchalg.multigrid.depth import LevelCount
from torchalg.multigrid.protocols import MultigridSmoother
from torchalg.preconditioners.implementations.amg.hierarchy import (
    MultigridHierarchy,
)
from torchalg.sparse.kernels.galerkin import form_sparse_sparse
from torchalg.sparse.kernels.strength import sparse_strength_of_connection
from torchalg.sparse.kernels.triangular import PreparedTriangularSolve, prepare_triangular_solve
from torchalg.sparse.preconditioners.amg._compatible_relaxation import _independent_set_of
from torchalg.sparse.preconditioners.amg._gauss_seidel import (
    SweepProducts,
    prepare_csr_gauss_seidel,
)
from torchalg.sparse.preconditioners.amg._jacobi_omega import (
    SMOOTHING_NOMINAL,
    jacobi_spectral_radius,
    scaled_by_inverse_diagonal,
)
from torchalg.sparse.preconditioners.amg._node_strength import sparse_node_strength
from torchalg.sparse.preconditioners.amg._presets import prebuilt_cycle
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAResult, adaptive_sa_hierarchy
from torchalg.sparse.preconditioners.amg.aggregation import (
    sparse_smoothed_prolongation,
    sparse_standard_aggregation,
    sparse_strong_aggregation,
)
from torchalg.sparse.preconditioners.amg.coarse_solve import dense_pseudo_inverse_coarse_solver
from torchalg.sparse.preconditioners.amg.coarsening import AggregationCoarsening
from torchalg.sparse.preconditioners.amg.smoothers import (
    BlockGaussSeidelSmoother,
    GaussSeidelSmoother,
    JacobiSmoother,
)
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner
from torchalg.utils.spectral import approximate_spectral_radius
from torchalg.utils.tentative import NearNullSpace, ScalarTentative, fit_candidates_csr

ATOL = 1e-11
HISTORY_RTOL = 1e-8
HISTORY_ATOL = 1e-12
"""SciPy logs the true residual, PCG its recurrence: they drift apart at roundoff level."""
SOLVE_RTOL = 1e-10
SA_PROLONGATION_OMEGA = 4.0 / 3.0
"""PyAMG's nominal Jacobi prolongation damping, divided by ``rho(D^-1 A)``."""
SMOOTHER_OMEGA = 0.67
"""Fixed weighted-Jacobi damping shared with PyAMG (its ``withrho=False`` form)."""
SPECTRAL_SEED = 5
ADAPTIVE_SEED = 11
# Three levels: PyAMG builds a fourth, a zero one-row matrix, on a level without a strong
# connection, where the port ends the hierarchy (``CoarseningStop.NO_STRONG_CONNECTION``).
ADAPTIVE_OPTIONS: dict[str, Any] = {"num_candidates": 3, "max_levels": 3, "max_coarse": 5}
ADAPTIVE_THETA = 0.25
FOUR_LEVEL_ROWS = 64
# 64, 22, 8 and 3 nodes: the level cap ends it above the two-node limit.
FOUR_LEVEL_OPTIONS: dict[str, Any] = {"num_candidates": 2, "max_levels": 4, "max_coarse": 2}

THETAS = [0.0, 0.25]
ANISOTROPIC_ONLY = pytest.mark.parametrize(
    "reference_matrix", ["aniso_2d_reference_matrix"], indirect=True
)
"""Runs a test on the anisotropic Laplacian alone, where the matrix axis selects no new code."""
RANDOM_SPD_ONLY = pytest.mark.parametrize(
    "reference_matrix", ["random_spd_reference_matrix"], indirect=True
)
"""Runs a test on the random SPD matrix alone, where the matrix axis selects no new code."""
PYAMG_DEFAULT_THETA = 0.0
"""PyAMG's SA and aSA default: ``strength="symmetric"`` with ``theta = 0``."""
PCG_RTOL = 1e-8
SPECTRAL_ESTIMATE_ROUNDING_FACTOR = 1000.0
"""``c`` for the prolongations and the candidates of hierarchies whose Jacobi omega comes from
the restarted-Arnoldi estimate.

A restart starts from a nearly converged Ritz vector, so its Krylov basis is nearly dependent
and amplifies the ulp-level difference between the native real-dtype pass and PyAMG's complex
pass; per-level omegas differ by up to 5e-7 relative. Measured on both smoother cases (jacobi
and symmetric Gauss-Seidel), the largest factor the assertions need is 196 for ``P[1]`` and 464
for the candidates, against the default ``ROUNDING_FACTOR = 100``. ``c = 1000`` keeps a margin
of 2.1x on the candidates. The coarse operators ``A[l]`` need at most 44 and the cycle at most
0.34, so they keep the default."""
CR_THETA = 0.7
"""PyAMG ``CR``'s default target rate ``thetacr`` ([BF10]'s ``delta``)."""
CR_SWEEPS = 3
"""PyAMG ``CR``'s default minimum sweeps per stage ``nu``."""
CR_MAX_STAGES = 20
"""PyAMG ``CR``'s default ``maxiter``."""


type OmegaRule = Callable[[torch.Tensor], tuple[float, JacobiSmoother]]
"""``matrix -> (PyAMG omega, our smoother)`` for one Jacobi damping rule."""


def _fixed_omega(matrix: torch.Tensor) -> tuple[float, JacobiSmoother]:
    """PyAMG's ``withrho=False`` fixed damping."""
    return SMOOTHER_OMEGA, JacobiSmoother(SMOOTHER_OMEGA)


def _four_thirds_over_rho(matrix: torch.Tensor) -> tuple[float, JacobiSmoother]:
    """The SA presets' default: ``omega = 4 / (3 rho)`` with the same ``rho`` on both sides."""
    rho = float(jacobi_spectral_radius(matrix))
    return 4.0 / (3.0 * rho), JacobiSmoother(nominal=SMOOTHING_NOMINAL)


class TestStrengthAndAggregation:
    @pytest.mark.parametrize("theta", THETAS)
    def test_strength_matches_pyamg(self, reference_csr: torch.Tensor, theta: float) -> None:
        ours = sparse_strength_of_connection(reference_csr, theta).to_dense()
        assert np.array_equal(ours.numpy(), pyamg_strong_pairs(reference_csr.to_dense(), theta))

    @pytest.mark.parametrize("theta", THETAS)
    def test_standard_aggregation_matches_pyamg(
        self, reference_csr: torch.Tensor, theta: float
    ) -> None:
        ours = sparse_standard_aggregation(sparse_strength_of_connection(reference_csr, theta))
        expected = pyamg_standard_aggregates(reference_csr.to_dense(), theta)
        assert np.array_equal(ours.numpy(), expected)

    @pytest.mark.parametrize("theta", THETAS)
    def test_fused_strong_aggregation_matches_pyamg(
        self, reference_csr: torch.Tensor, theta: float
    ) -> None:
        ours = sparse_strong_aggregation(reference_csr, theta)
        expected = pyamg_standard_aggregates(reference_csr.to_dense(), theta)
        assert np.array_equal(ours.numpy(), expected)

    def test_stored_order_aggregation_matches_pyamg_on_unsorted_galerkin_graph(
        self, unsorted_coarse_strength: sp.csr_array, unsorted_coarse_strength_csr: torch.Tensor
    ) -> None:
        """``order="stored"`` walks SciPy's column order exactly as PyAMG does."""
        ours = sparse_standard_aggregation(unsorted_coarse_strength_csr, order="stored")
        expected = aggregate_vector(pyamg_standard_aggregation(unsorted_coarse_strength)[0])
        assert np.array_equal(ours.numpy(), expected)

    def test_stored_order_changes_the_aggregates_of_the_unsorted_graph(
        self, unsorted_coarse_strength: sp.csr_array, sorted_coarse_strength: sp.csr_array
    ) -> None:
        """The stored-order case is not vacuous: sorting the graph changes PyAMG's result."""
        assert not unsorted_coarse_strength.has_sorted_indices
        stored = aggregate_vector(pyamg_standard_aggregation(unsorted_coarse_strength)[0])
        canonical = aggregate_vector(pyamg_standard_aggregation(sorted_coarse_strength)[0])
        assert not np.array_equal(stored, canonical)

    def test_sorted_order_aggregation_matches_pyamg_on_the_sorted_graph(
        self, sorted_coarse_strength: sp.csr_array, sorted_coarse_strength_csr: torch.Tensor
    ) -> None:
        """The default canonical order equals PyAMG on a sorted copy of the same graph."""
        ours = sparse_standard_aggregation(sorted_coarse_strength_csr)
        expected = aggregate_vector(pyamg_standard_aggregation(sorted_coarse_strength)[0])
        assert np.array_equal(ours.numpy(), expected)

    def test_sorted_order_rejects_an_unsorted_graph(
        self, unsorted_coarse_strength_csr: torch.Tensor
    ) -> None:
        with pytest.raises(ValueError):
            sparse_standard_aggregation(unsorted_coarse_strength_csr)

    @pytest.mark.parametrize("theta", [0.25])
    def test_scalar_node_strength_matches_pyamg(
        self, reference_csr: torch.Tensor, theta: float
    ) -> None:
        ours = sparse_node_strength(reference_csr, 1, theta).to_dense()
        assert np.array_equal(ours.numpy(), pyamg_strong_pairs(reference_csr.to_dense(), theta))

    @pytest.mark.parametrize("theta", [0.3])
    def test_block_node_strength_matches_pyamg(
        self, block_reference_matrix: torch.Tensor, theta: float
    ) -> None:
        ours = sparse_node_strength(block_reference_matrix.to_sparse_csr(), BLOCK_NODE_DOFS, theta)
        expected = pyamg_strong_pairs(block_reference_matrix, theta, blocksize=BLOCK_NODE_DOFS)
        assert np.array_equal(ours.to_dense().numpy(), expected)


class TestSmoothedAggregationLevel:
    def test_prolongation_smoothing_matches_pyamg_including_estimated_rho(
        self,
        reference_csr: torch.Tensor,
        blocked_aggregate: torch.Tensor,
        reference_constant_candidate: torch.Tensor,
    ) -> None:
        tentative, coarse = fit_candidates_csr(blocked_aggregate, reference_constant_candidate)
        np.random.seed(SPECTRAL_SEED)
        expected = pyamg_jacobi_smoother(
            to_csr(reference_csr.to_dense()),
            sp.csr_matrix(tentative.to_dense().numpy()).tobsr(blocksize=(1, 1)),
            None,
            coarse.numpy(),
            omega=SA_PROLONGATION_OMEGA,
        ).toarray()
        rho = approximate_spectral_radius(
            scaled_by_inverse_diagonal(reference_csr), replay_draw(SPECTRAL_SEED)
        )
        ours = sparse_smoothed_prolongation(reference_csr, tentative, SA_PROLONGATION_OMEGA / rho)
        np.testing.assert_allclose(ours.to_dense().numpy(), expected, atol=ATOL)

    def test_galerkin_product_matches_scipy(
        self, reference_csr: torch.Tensor, smoothed_prolongation_csr: torch.Tensor
    ) -> None:
        prolongation = sp.csr_matrix(smoothed_prolongation_csr.to_dense().numpy())
        expected = (prolongation.T @ to_csr(reference_csr.to_dense()) @ prolongation).toarray()
        ours = form_sparse_sparse(smoothed_prolongation_csr, reference_csr)
        np.testing.assert_allclose(ours.to_dense().numpy(), expected, atol=ATOL)

    @ANISOTROPIC_ONLY
    @pytest.mark.parametrize("theta", [0.0, 0.25])
    def test_aggregation_level_matches_pyamg_smoothed_aggregation(
        self,
        reference_csr: torch.Tensor,
        reference_constant_candidate: torch.Tensor,
        theta: float,
        tentative: ScalarTentative,
    ) -> None:
        """PyAMG's ``(4/3) / rho`` is randomly started, so its effective damping is reused."""
        reference, omega = pyamg_sa_two_level(
            reference_csr.to_dense(),
            reference_constant_candidate,
            theta,
            SA_PROLONGATION_OMEGA,
            1,
            1,
        )
        expected_prolongation, expected_coarse = sa_level_in_basis(reference, tentative)
        coarse, transfer = AggregationCoarsening(
            theta=theta, omega=omega, improve_candidates=0, tentative=tentative
        ).build_transfer(reference_csr)
        prolongation = transfer.prolongate(torch.eye(coarse.shape[0], dtype=coarse.dtype))
        np.testing.assert_allclose(prolongation.numpy(), expected_prolongation, atol=ATOL)
        np.testing.assert_allclose(coarse.to_dense().numpy(), expected_coarse, atol=ATOL)

    @ANISOTROPIC_ONLY
    @pytest.mark.parametrize("theta", [0.0, 0.25])
    def test_improved_candidate_level_matches_pyamg_default(
        self,
        reference_csr: torch.Tensor,
        reference_constant_candidate: torch.Tensor,
        theta: float,
        tentative: ScalarTentative,
    ) -> None:
        """The default fine level relaxes the constant as PyAMG's ``improve_candidates``."""
        reference, omega = pyamg_sa_two_level(
            reference_csr.to_dense(),
            reference_constant_candidate,
            theta,
            SA_PROLONGATION_OMEGA,
            1,
            1,
            improve_candidates=True,
        )
        expected_prolongation, expected_coarse = sa_level_in_basis(reference, tentative)
        coarse, transfer = AggregationCoarsening(
            theta=theta, omega=omega, tentative=tentative
        ).build_transfer(reference_csr)
        prolongation = transfer.prolongate(torch.eye(coarse.shape[0], dtype=coarse.dtype))
        np.testing.assert_allclose(prolongation.numpy(), expected_prolongation, atol=ATOL)
        np.testing.assert_allclose(coarse.to_dense().numpy(), expected_coarse, atol=ATOL)

    @pytest.mark.parametrize("theta", [0.0, 0.25])
    def test_block_candidate_level_matches_pyamg(
        self,
        block_reference_matrix: torch.Tensor,
        block_reference_candidates: torch.Tensor,
        theta: float,
    ) -> None:
        """Node strength over 3-dof blocks, ``fit_candidates``, ``P``, ``A_c`` and coarse ``B``."""
        reference, omega = pyamg_sa_two_level(
            block_reference_matrix,
            block_reference_candidates,
            theta,
            SA_PROLONGATION_OMEGA,
            1,
            1,
            blocksize=BLOCK_NODE_DOFS,
        )
        coarsening = AggregationCoarsening(theta=theta, omega=omega, improve_candidates=0)
        coarse, transfer, coarse_candidates = coarsening.build_level(
            block_reference_matrix.to_sparse_csr(),
            NearNullSpace(block_reference_candidates, BLOCK_NODE_DOFS),
        )
        prolongation = transfer.prolongate(torch.eye(coarse.shape[0], dtype=coarse.dtype))
        np.testing.assert_allclose(prolongation.numpy(), reference.levels[0].P.toarray(), atol=ATOL)
        np.testing.assert_allclose(
            coarse.to_dense().numpy(), reference.levels[1].A.toarray(), atol=ATOL
        )
        np.testing.assert_allclose(
            coarse_candidates.vectors.numpy(), reference.levels[1].B, atol=ATOL
        )
        assert coarse_candidates.dofs_per_node == BLOCK_NODE_DOFS


class TestRelaxation:
    @pytest.mark.parametrize("iterations", [1, 3])
    def test_symmetric_gauss_seidel_matches_pyamg(
        self,
        reference_csr: torch.Tensor,
        reference_iterate_pair: tuple[torch.Tensor, torch.Tensor],
        iterations: int,
    ) -> None:
        x, b = reference_iterate_pair
        expected = x.numpy().copy()
        pyamg_gauss_seidel(
            to_csr(reference_csr.to_dense()),
            expected,
            b.numpy(),
            iterations=iterations,
            sweep="symmetric",
        )
        ours = prepare_csr_gauss_seidel(reference_csr, SweepProducts.FROM_SOLVES).smooth(
            b, x, iterations
        )
        np.testing.assert_allclose(ours.numpy(), expected, atol=ATOL)

    def test_block_gauss_seidel_matches_pyamg(
        self,
        block_smoothing_matrix: torch.Tensor,
        block_reference_iterate_pair: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """PyAMG's SA default smoother, ``block_gauss_seidel`` on one block per node."""
        iterations = 3
        x, b = (column[:, 0] for column in block_reference_iterate_pair)
        expected = x.numpy().copy()
        pyamg_block_gauss_seidel(
            to_csr(block_smoothing_matrix),
            expected,
            b.numpy(),
            iterations=iterations,
            sweep="symmetric",
            blocksize=BLOCK_NODE_DOFS,
        )
        prepared = BlockGaussSeidelSmoother().prepare_blocks(
            block_smoothing_matrix.to_sparse_csr(), BLOCK_NODE_DOFS
        )
        np.testing.assert_allclose(prepared.smooth(b, x, iterations).numpy(), expected, atol=ATOL)

    @RANDOM_SPD_ONLY
    @pytest.mark.parametrize(
        "omega_rule",
        [_fixed_omega, _four_thirds_over_rho],
        ids=["fixed-omega", "four-thirds-over-rho"],
    )
    def test_weighted_jacobi_matches_pyamg(
        self,
        reference_csr: torch.Tensor,
        reference_iterate_pair: tuple[torch.Tensor, torch.Tensor],
        omega_rule: OmegaRule,
    ) -> None:
        x, b = reference_iterate_pair
        pyamg_omega, smoother = omega_rule(reference_csr)
        expected = x.numpy().copy()
        pyamg_jacobi(
            to_csr(reference_csr.to_dense()),
            expected,
            b.numpy(),
            iterations=2,
            omega=pyamg_omega,
        )
        ours = smoother.prepare(reference_csr).smooth(b, x, 2)
        np.testing.assert_allclose(ours.numpy(), expected, atol=ATOL)


CYCLE_SMOOTHERS = [
    pytest.param(
        ("jacobi", {"omega": SMOOTHER_OMEGA, "iterations": 1, "withrho": False}),
        JacobiSmoother(SMOOTHER_OMEGA),
        id="jacobi",
    ),
    pytest.param(
        ("gauss_seidel", {"sweep": "symmetric", "iterations": 1}),
        GaussSeidelSmoother(),
        id="symmetric-gauss-seidel",
    ),
]


def _assert_adaptive_hierarchy_matches(
    result: AdaptiveSAResult, reference: MultilevelSolver, n: int
) -> list[float]:
    """Level matrices, prolongations and candidates against PyAMG's; returns the level conditions."""
    assert len(result.matrices) == len(reference.levels)
    reference_matrices = [level.A.toarray() for level in reference.levels]
    conditions = hierarchy_conditions(reference_matrices)
    for level, (ours, ref) in enumerate(zip(result.matrices, reference_matrices, strict=True)):
        assert_within_rounding(
            ours.to_dense().numpy(), ref, n=n, cond=conditions[level], err_msg=f"A[{level}]"
        )
    for level, ours in enumerate(result.prolongations):
        assert_within_rounding(
            ours.to_dense().numpy(),
            reference.levels[level].P.toarray(),
            n=n,
            cond=conditions[level],
            c=SPECTRAL_ESTIMATE_ROUNDING_FACTOR,
            err_msg=f"P[{level}]",
        )
    assert_within_rounding(
        result.candidates.numpy(),
        reference.levels[0].B,
        n=n,
        cond=conditions[0],
        c=SPECTRAL_ESTIMATE_ROUNDING_FACTOR,
    )
    return conditions


class TestAdaptiveSmoothedAggregation:
    @pytest.mark.parametrize("pyamg_smoother,smoother", CYCLE_SMOOTHERS)
    def test_hierarchy_candidates_and_cycle_match_pyamg(
        self,
        aniso_2d_reference_matrix: torch.Tensor,
        aniso_2d_residual: torch.Tensor,
        pyamg_smoother: tuple[str, dict[str, object]],
        smoother: MultigridSmoother,
    ) -> None:
        result = adaptive_sa_hierarchy(
            aniso_2d_reference_matrix.to_sparse_csr(),
            theta=ADAPTIVE_THETA,
            draw=replay_draw(ADAPTIVE_SEED),
            **from_pyamg_adaptive(ADAPTIVE_OPTIONS),
        )
        np.random.seed(ADAPTIVE_SEED)
        reference, _ = pyamg.aggregation.adaptive_sa_solver(
            to_csr(aniso_2d_reference_matrix),
            strength=("symmetric", {"theta": ADAPTIVE_THETA}),
            **ADAPTIVE_OPTIONS,
        )
        n = aniso_2d_reference_matrix.shape[0]
        conditions = _assert_adaptive_hierarchy_matches(result, reference, n)

        change_smoothers(reference, pyamg_smoother, pyamg_smoother)
        expected = reference.aspreconditioner(cycle="V").matvec(aniso_2d_residual.numpy())
        cycle = prebuilt_cycle(smoother)
        ours = cycle.apply(cycle.prepare(result.hierarchy), aniso_2d_residual)
        assert_within_rounding(ours.numpy(), expected, n=n, cond=max(conditions))

    def test_four_level_hierarchy_matches_pyamg(
        self, poisson_1d_factory: Callable[[int], torch.Tensor]
    ) -> None:
        """Four levels, so the general stage refits two of them, each through its bridge."""
        matrix = poisson_1d_factory(FOUR_LEVEL_ROWS)
        result = adaptive_sa_hierarchy(
            matrix.to_sparse_csr(),
            draw=replay_draw(ADAPTIVE_SEED),
            **from_pyamg_adaptive(FOUR_LEVEL_OPTIONS),
        )
        np.random.seed(ADAPTIVE_SEED)
        reference, _ = pyamg.aggregation.adaptive_sa_solver(to_csr(matrix), **FOUR_LEVEL_OPTIONS)

        assert len(result.matrices) == FOUR_LEVEL_OPTIONS["max_levels"]
        _assert_adaptive_hierarchy_matches(result, reference, matrix.shape[0])

    @pytest.mark.parametrize("asa_num_candidates", [3], indirect=True)
    def test_default_hierarchy_matches_pyamg(
        self,
        parity_problem: ParityProblem,
        asa_num_candidates: int,
        pyamg_asa_reference: MultilevelSolver,
    ) -> None:
        """PyAMG's defaults (theta 0, max_coarse 10) on the realistic problems."""
        result = adaptive_sa_hierarchy(
            scipy_to_torch_csr(parity_problem.matrix),
            draw=replay_draw(PARITY_ADAPTIVE_SEED),
            **from_pyamg_adaptive({"num_candidates": asa_num_candidates}),
        )
        assert_hierarchy_matches_pyamg(result, pyamg_asa_reference)

    @pytest.mark.parametrize("asa_num_candidates", [3], indirect=True)
    def test_pcg_iterations_match_pyamg_cycle(
        self,
        parity_problem: ParityProblem,
        asa_num_candidates: int,
        pyamg_asa_reference: MultilevelSolver,
        parity_rhs: torch.Tensor,
    ) -> None:
        """Our V(1,1) symmetric Gauss-Seidel cycle and PyAMG's take as many PCG steps.

        PyAMG's aSA default smoother, ``gauss_seidel``, is pointwise on its BSR levels too.
        """
        matrix = scipy_to_torch_csr(parity_problem.matrix)
        result = adaptive_sa_hierarchy(
            matrix,
            draw=replay_draw(PARITY_ADAPTIVE_SEED),
            **from_pyamg_adaptive({"num_candidates": asa_num_candidates}),
        )
        ours = _pcg_iterations(matrix, parity_rhs, _gauss_seidel_cycle(result.hierarchy))
        assert ours == _pcg_iterations(matrix, parity_rhs, _pyamg_cycle(pyamg_asa_reference))


def _gauss_seidel_cycle(hierarchy: MultigridHierarchy) -> Callable[[torch.Tensor], torch.Tensor]:
    """torchalg's symmetric Gauss-Seidel V(1,1) cycle on ``hierarchy`` as ``r -> M^-1 r``."""
    cycle = prebuilt_cycle(GaussSeidelSmoother())
    prepared = cycle.prepare(hierarchy)
    return lambda residual: cycle.apply(prepared, residual)


def _assert_block_cycle_matches_pyamg(
    hierarchy: MultigridHierarchy, reference: MultilevelSolver, rhs: torch.Tensor
) -> None:
    """PyAMG's default SA cycle (symmetric block Gauss-Seidel V(1,1)) and ours, same hierarchy.

    One cycle agrees within rounding and the PCG counts are equal. Must run before
    ``with_pointwise_gauss_seidel`` changes ``reference``'s smoothers.
    """
    # The block sweeps have no native form: on the native contract only the torch cycle
    # (``keep_torch_cycle``) applies them; ``prebuilt_cycle``'s shape otherwise.
    cycle = VCycle(
        BlockGaussSeidelSmoother(),
        n_pre=1,
        n_post=1,
        coarse_solver_factory=dense_pseudo_inverse_coarse_solver,
        export=keep_torch_cycle,
    )
    prepared = cycle.prepare(hierarchy)
    conditions = hierarchy_conditions([level.A.toarray() for level in reference.levels])
    assert_within_rounding(
        cycle.apply(prepared, rhs).numpy(),
        _pyamg_cycle(reference)(rhs).numpy(),
        n=rhs.shape[0],
        cond=max(conditions),
    )
    matrix = hierarchy.levels[0].matrix
    ours = _pcg_iterations(matrix, rhs, lambda residual: cycle.apply(prepared, residual))
    assert ours == _pcg_iterations(matrix, rhs, _pyamg_cycle(reference))


def _pyamg_cycle(reference: MultilevelSolver) -> Callable[[torch.Tensor], torch.Tensor]:
    """PyAMG's V-cycle on its own hierarchy as ``r -> M^-1 r``."""
    return as_torch_preconditioner(reference, "V", torch.float64)


def _pcg_iterations(
    matrix: torch.Tensor, rhs: torch.Tensor, preconditioner: Callable[[torch.Tensor], torch.Tensor]
) -> int:
    """PCG steps to ``PCG_RTOL``; only the preconditioner differs between the two sides."""
    _, result = pcg(
        matrix,
        rhs,
        preconditioner=preconditioner,
        rtol=PCG_RTOL,
        atol=0.0,
        trace_mode=TraceMode.MINIMAL,
        # A matvec-callable preconditioner (PyAMG's cycle) has no native form.
        loop=LoopPolicy.TORCH,
    )
    assert result.converged
    return result.iterations


class TestSmoothedAggregationHierarchy:
    """Multilevel SA against ``pyamg.smoothed_aggregation_solver`` with PyAMG's defaults.

    Matching options: symmetric strength at theta 0, standard aggregation, Jacobi
    prolongation smoothing at ``(4/3) / rho(D^-1 A)``, four symmetric Gauss-Seidel sweeps
    improving the fine candidates, PyAMG's level count (``max_coarse`` 10).
    """

    @pytest.mark.parametrize("parity_problem", ["poisson3d_12", "aniso_rot_40"], indirect=True)
    def test_multi_candidate_hierarchy_matches_pyamg(
        self,
        parity_problem: ParityProblem,
        sorted_pyamg_aggregation: None,
        pyamg_rho_start: None,
        parity_rhs: torch.Tensor,
    ) -> None:
        """Candidates ``[1, x, y(, z)]``: both sides fit them by QR per aggregate.

        With the same Arnoldi start both estimate the same ``rho`` per level, so the
        whole hierarchy agrees within rounding and the PCG counts are equal.
        """
        reference = pyamg.smoothed_aggregation_solver(
            parity_problem.matrix, B=parity_problem.candidates, keep=True
        )
        matrix = scipy_to_torch_csr(parity_problem.matrix)
        coarsening = AggregationCoarsening(
            theta=PYAMG_DEFAULT_THETA, candidates=torch.from_numpy(parity_problem.candidates)
        )
        hierarchy = coarsening.build_hierarchy(matrix, LevelCount(len(reference.levels)))

        dofs_per_level = [1] + [parity_problem.candidates.shape[1]] * (len(reference.levels) - 1)
        _assert_sa_decisions_match(hierarchy, reference, dofs_per_level)
        assert_sa_hierarchy_matches_pyamg(hierarchy, reference, coarsening.fine_candidates(matrix))
        _assert_block_cycle_matches_pyamg(hierarchy, reference, parity_rhs)
        ours = _pcg_iterations(matrix, parity_rhs, _gauss_seidel_cycle(hierarchy))
        pointwise = _pyamg_cycle(with_pointwise_gauss_seidel(reference))
        assert ours == _pcg_iterations(matrix, parity_rhs, pointwise)

    @pytest.mark.parametrize("parity_problem", ["poisson2d_40", "jump2d_40"], indirect=True)
    def test_constant_candidate_hierarchy_matches_pyamg(
        self,
        parity_problem: ParityProblem,
        sorted_pyamg_aggregation: None,
        pyamg_rho_start: None,
        parity_rhs: torch.Tensor,
    ) -> None:
        """The default constant candidate, normalised per aggregate as PyAMG's ``fit_candidates``.

        Every level's tentative columns are ``b / |b_agg|`` and the coarse candidate the
        column norms, so with the same Arnoldi start the hierarchy agrees within rounding.
        """
        reference = pyamg.smoothed_aggregation_solver(parity_problem.matrix, keep=True)
        matrix = scipy_to_torch_csr(parity_problem.matrix)
        coarsening = AggregationCoarsening(theta=PYAMG_DEFAULT_THETA)
        hierarchy = coarsening.build_hierarchy(matrix, LevelCount(len(reference.levels)))

        _assert_sa_decisions_match(hierarchy, reference, [1] * len(reference.levels))
        assert_sa_hierarchy_matches_pyamg(hierarchy, reference, coarsening.fine_candidates(matrix))
        ours = _pcg_iterations(matrix, parity_rhs, _gauss_seidel_cycle(hierarchy))
        assert ours == _pcg_iterations(matrix, parity_rhs, _pyamg_cycle(reference))

    @pytest.mark.parametrize("parity_problem", ["poisson2d_40"], indirect=True)
    def test_indicator_tentative_keeps_pyamg_decisions(
        self, parity_problem: ParityProblem, sorted_pyamg_aggregation: None
    ) -> None:
        """``ScalarTentative.INDICATOR``: strength, aggregates and level sizes equal.

        The indicator columns ``b`` restricted to each aggregate make each coarse ``A_l``
        a diagonal rescaling of PyAMG's. The rescaled matrix has the same
        ``rho(D^-1 A)`` but a different Arnoldi estimate from the same start, so the
        values differ beyond rounding below the finest level; the decisions agree.
        """
        reference = pyamg.smoothed_aggregation_solver(parity_problem.matrix, keep=True)
        hierarchy = AggregationCoarsening(
            theta=PYAMG_DEFAULT_THETA, tentative=ScalarTentative.INDICATOR
        ).build_hierarchy(
            scipy_to_torch_csr(parity_problem.matrix), LevelCount(len(reference.levels))
        )
        _assert_sa_decisions_match(hierarchy, reference, [1] * len(reference.levels))


def _assert_sa_decisions_match(
    hierarchy: MultigridHierarchy, reference: MultilevelSolver, dofs_per_level: list[int]
) -> None:
    """Level sizes, node strength graphs and aggregates of each level equal PyAMG's."""
    assert [level.matrix.shape[0] for level in hierarchy.levels] == [
        level.A.shape[0] for level in reference.levels
    ]
    for index, (ours, ref) in enumerate(
        zip(hierarchy.levels[:-1], reference.levels[:-1], strict=True)
    ):
        strength = sparse_node_strength(ours.matrix, dofs_per_level[index], PYAMG_DEFAULT_THETA)
        assert np.array_equal(strength.to_dense().numpy(), strong_structure(ref.C)), f"C[{index}]"
        assert np.array_equal(
            sparse_standard_aggregation(strength).numpy(), aggregate_vector(ref.AggOp)
        ), f"AggOp[{index}]"


class TestCompatibleRelaxationSplitting:
    def test_every_cr_stage_selects_pyamg_cr_helper_points(
        self, parity_problem: ParityProblem
    ) -> None:
        """PyAMG ``CR``'s stages ([BF10] Algorithm 3.1), our independent set at each.

        PyAMG's habituated sweeps from the constant produce each stage's relaxed error
        ``e`` and rate ``rho``; at every stage ``cr_helper`` and ``_independent_set_of``
        pick new C-points from the same ``e``, measure ``|e| / max|e|`` and threshold
        ``1 - rho``, over the matrix graph restricted to the current F-points. The loop
        is PyAMG's ``CR`` verbatim, so the final splitting is ``CR(A)``'s.
        """
        matrix = parity_problem.matrix
        n = matrix.shape[0]
        graph = scipy_to_torch_csr(matrix).to(torch.bool)
        target = np.ones((n, 1))
        splitting = np.zeros(n, dtype=np.intc)
        indices = np.concatenate([[n], np.arange(n)]).astype(np.intc)
        gamma = np.zeros(n)
        rho, error = pyamg_cr_sweep(
            matrix, target, indices[1:], indices[:0], CR_SWEEPS, CR_THETA, "habituated"
        )
        for stage in range(CR_MAX_STAGES):
            fine = splitting == 0
            measure = np.abs(error) / np.abs(error[fine]).max()
            threshold = 1.0 - rho
            ours = _independent_set_of(
                torch.from_numpy(fine & (measure > threshold)),
                graph.to(torch.float64),
                torch.from_numpy(measure),
                torch.from_numpy(fine),
                guidance_graph=graph,
            )
            pyamg.amg_core.cr_helper(
                matrix.indptr,
                matrix.indices,
                target[:, 0],
                error.copy(),
                indices,
                splitting,
                gamma,
                threshold,
            )
            assert np.array_equal(ours.numpy(), fine & (splitting == 1)), f"stage {stage}"
            num_fine = indices[0]
            rho, error = pyamg_cr_sweep(
                matrix,
                target,
                indices[1 : num_fine + 1],
                indices[num_fine + 1 :],
                CR_SWEEPS,
                CR_THETA,
                "habituated",
            )
            if rho < CR_THETA:
                break
        assert np.array_equal(splitting, pyamg_cr(matrix))


class TestTriangularSolve:
    @ANISOTROPIC_ONLY
    @pytest.mark.parametrize("direction", ["forward", "backward"])
    @pytest.mark.parametrize(
        "prepare",
        [prepare_triangular_solve, PreparedTriangularSolve],
        ids=["device-registry", "level-scheduled"],
    )
    def test_matches_scipy_spsolve_triangular(
        self,
        reference_csr: torch.Tensor,
        reference_iterate_pair: tuple[torch.Tensor, torch.Tensor],
        direction: Literal["forward", "backward"],
        prepare: type[PreparedTriangularSolve],
    ) -> None:
        _, b = reference_iterate_pair
        dense = to_csr(reference_csr.to_dense())
        lower = direction == "forward"
        triangle = sp.tril(dense, format="csr") if lower else sp.triu(dense, format="csr")
        expected = spsolve_triangular(triangle, b.numpy(), lower=lower)
        ours = prepare(reference_csr, direction).solve(b)
        np.testing.assert_allclose(ours.numpy(), expected, rtol=1e-12, atol=ATOL)


class TestConjugateGradient:
    @ANISOTROPIC_ONLY
    def test_pcg_residual_history_matches_scipy_cg(
        self,
        reference_csr: torch.Tensor,
        reference_iterate_pair: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        _, b = reference_iterate_pair
        _, expected = SciPyCGSolver(preconditioner=SciPyIdentity()).solve(
            to_csr(reference_csr.to_dense()), b.numpy(), rtol=SOLVE_RTOL, atol=0.0
        )
        _, ours = pcg(reference_csr, b, rtol=SOLVE_RTOL, atol=0.0, trace_mode=TraceMode.MINIMAL)
        self._assert_same_history(ours, expected)

    @RANDOM_SPD_ONLY
    def test_jacobi_pcg_residual_history_matches_scipy_cg(
        self,
        reference_csr: torch.Tensor,
        reference_iterate_pair: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        _, b = reference_iterate_pair
        diagonal = reference_csr.to_dense().diagonal().numpy()
        _, expected = SciPyCGSolver(
            preconditioner=CallablePreconditioner(lambda residual: residual / diagonal)
        ).solve(to_csr(reference_csr.to_dense()), b.numpy(), rtol=SOLVE_RTOL, atol=0.0)
        _, ours = pcg(
            reference_csr,
            b,
            preconditioner=JacobiPreconditioner().setup(reference_csr),
            rtol=SOLVE_RTOL,
            atol=0.0,
            trace_mode=TraceMode.MINIMAL,
        )
        self._assert_same_history(ours, expected)

    @staticmethod
    def _assert_same_history(ours: SolverResult, expected: SciPySolverResult) -> None:
        assert ours.converged and expected.converged
        assert ours.iterations == expected.iterations
        np.testing.assert_allclose(
            np.asarray(ours.residual_history_abs),
            np.asarray(expected.residual_history_abs),
            rtol=HISTORY_RTOL,
            atol=HISTORY_ATOL,
        )
