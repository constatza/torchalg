"""Sparse-tree parity against SciPy and PyAMG on identical CSR operators.

The other sparse tests compare each kernel with its dense sibling, which in
turn is checked against PyAMG; this module closes that chain directly for
every sparse algorithm with a SciPy or PyAMG counterpart (strength graphs,
standard aggregation, prolongation smoothing, Galerkin product, Jacobi and
Gauss-Seidel relaxation, a complete aggregation level, adaptive SA with its
V-cycle, triangular substitution and PCG). On the CPU most of these run the
native kernels. Inputs are a 2D anisotropic Laplacian and a seeded random
sparse SPD matrix (``tests/conftest.py``).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pyamg
import pytest
import scipy.sparse as sp
import torch
from pyamg.aggregation.smooth import jacobi_prolongation_smoother as pyamg_jacobi_smoother
from pyamg.relaxation.relaxation import gauss_seidel as pyamg_gauss_seidel
from pyamg.relaxation.relaxation import jacobi as pyamg_jacobi
from pyamg.relaxation.smoothing import change_smoothers
from scipy.sparse.linalg import spsolve_triangular

from tests.conftest import BLOCK_NODE_DOFS
from tests.support.pyamg_reference import (
    pyamg_sa_two_level,
    pyamg_standard_aggregates,
    pyamg_strong_pairs,
    replay_draw,
    sa_level_in_indicator_basis,
    to_csr,
)
from tests.support.scipy_reference.models.result import SolverResult as SciPySolverResult
from tests.support.scipy_reference.preconditioners import CallablePreconditioner
from tests.support.scipy_reference.preconditioners import Identity as SciPyIdentity
from tests.support.scipy_reference.scipy_wrapper import SciPyCGSolver
from torchalg import pcg
from torchalg.models import SolverResult
from torchalg.monitoring import TraceMode
from torchalg.multigrid.protocols import MultigridSmoother
from torchalg.sparse.kernels.galerkin import form_sparse_sparse
from torchalg.sparse.kernels.strength import sparse_strength_of_connection
from torchalg.sparse.kernels.triangular import PreparedTriangularSolve, prepare_triangular_solve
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
from torchalg.sparse.preconditioners.amg.adaptive import adaptive_sa_hierarchy
from torchalg.sparse.preconditioners.amg.aggregation import (
    sparse_smoothed_prolongation,
    sparse_standard_aggregation,
    sparse_strong_aggregation,
)
from torchalg.sparse.preconditioners.amg.coarsening import AggregationCoarsening
from torchalg.sparse.preconditioners.amg.smoothers import GaussSeidelSmoother, JacobiSmoother
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner
from torchalg.utils.spectral import approximate_spectral_radius
from torchalg.utils.tentative import NearNullSpace, fit_candidates_csr

ATOL = 1e-11
HIERARCHY_ATOL = 1e-9
CYCLE_ATOL = 1e-8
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
ADAPTIVE_OPTIONS: dict[str, Any] = {"num_candidates": 3, "max_levels": 4, "max_coarse": 5}
ADAPTIVE_THETA = 0.25

THETAS = [0.0, 0.1, 0.25]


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

    @pytest.mark.parametrize("theta", [0.0, 0.25])
    def test_scalar_node_strength_matches_pyamg(
        self, reference_csr: torch.Tensor, theta: float
    ) -> None:
        ours = sparse_node_strength(reference_csr, 1, theta).to_dense()
        assert np.array_equal(ours.numpy(), pyamg_strong_pairs(reference_csr.to_dense(), theta))

    @pytest.mark.parametrize("theta", [0.0, 0.3])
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

    @pytest.mark.parametrize("theta", [0.0, 0.25])
    def test_aggregation_level_matches_pyamg_smoothed_aggregation(
        self,
        reference_csr: torch.Tensor,
        reference_constant_candidate: torch.Tensor,
        theta: float,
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
        expected_prolongation, expected_coarse = sa_level_in_indicator_basis(reference)
        coarse, transfer = AggregationCoarsening(
            theta=theta, omega=omega, improve_candidates=0
        ).build_transfer(reference_csr)
        prolongation = transfer.prolongate(torch.eye(coarse.shape[0], dtype=coarse.dtype))
        np.testing.assert_allclose(prolongation.numpy(), expected_prolongation, atol=ATOL)
        np.testing.assert_allclose(coarse.to_dense().numpy(), expected_coarse, atol=ATOL)

    @pytest.mark.parametrize("theta", [0.0, 0.25])
    def test_improved_candidate_level_matches_pyamg_default(
        self,
        reference_csr: torch.Tensor,
        reference_constant_candidate: torch.Tensor,
        theta: float,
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
        expected_prolongation, expected_coarse = sa_level_in_indicator_basis(reference)
        coarse, transfer = AggregationCoarsening(theta=theta, omega=omega).build_transfer(
            reference_csr
        )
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
    @pytest.mark.parametrize("products", list(SweepProducts), ids=lambda p: p.name)
    @pytest.mark.parametrize("iterations", [1, 3])
    def test_symmetric_gauss_seidel_matches_pyamg(
        self,
        reference_csr: torch.Tensor,
        reference_iterate_pair: tuple[torch.Tensor, torch.Tensor],
        products: SweepProducts,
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
        ours = prepare_csr_gauss_seidel(reference_csr, products).smooth(b, x, iterations)
        np.testing.assert_allclose(ours.numpy(), expected, atol=ATOL)

    def test_weighted_jacobi_matches_pyamg(
        self,
        reference_csr: torch.Tensor,
        reference_iterate_pair: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        x, b = reference_iterate_pair
        expected = x.numpy().copy()
        pyamg_jacobi(
            to_csr(reference_csr.to_dense()),
            expected,
            b.numpy(),
            iterations=2,
            omega=SMOOTHER_OMEGA,
        )
        ours = JacobiSmoother(SMOOTHER_OMEGA).prepare(reference_csr).smooth(b, x, 2)
        np.testing.assert_allclose(ours.numpy(), expected, atol=ATOL)

    def test_smoothing_rule_matches_pyamg_jacobi_at_four_thirds_over_rho(
        self,
        reference_csr: torch.Tensor,
        reference_iterate_pair: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """The SA presets' default: PyAMG ``jacobi`` with ``omega = 4 / (3 rho)``, same ``rho``."""
        x, b = reference_iterate_pair
        rho = float(jacobi_spectral_radius(reference_csr))
        expected = x.numpy().copy()
        pyamg_jacobi(
            to_csr(reference_csr.to_dense()),
            expected,
            b.numpy(),
            iterations=2,
            omega=4.0 / (3.0 * rho),
        )
        smoother = JacobiSmoother(nominal=SMOOTHING_NOMINAL)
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
            **ADAPTIVE_OPTIONS,
        )
        np.random.seed(ADAPTIVE_SEED)
        reference, _ = pyamg.aggregation.adaptive_sa_solver(
            to_csr(aniso_2d_reference_matrix),
            strength=("symmetric", {"theta": ADAPTIVE_THETA}),
            **ADAPTIVE_OPTIONS,
        )
        assert len(result.matrices) == len(reference.levels)
        for level, (ours, ref) in enumerate(zip(result.matrices, reference.levels, strict=True)):
            np.testing.assert_allclose(
                ours.to_dense().numpy(), ref.A.toarray(), atol=HIERARCHY_ATOL, err_msg=f"A[{level}]"
            )
        for level, ours in enumerate(result.prolongations):
            np.testing.assert_allclose(
                ours.to_dense().numpy(),
                reference.levels[level].P.toarray(),
                atol=HIERARCHY_ATOL,
                err_msg=f"P[{level}]",
            )
        np.testing.assert_allclose(
            result.candidates.numpy(), reference.levels[0].B, atol=HIERARCHY_ATOL
        )

        change_smoothers(reference, pyamg_smoother, pyamg_smoother)
        expected = reference.aspreconditioner(cycle="V").matvec(aniso_2d_residual.numpy())
        cycle = prebuilt_cycle(smoother)
        ours = cycle.apply(cycle.prepare(result.hierarchy), aniso_2d_residual)
        np.testing.assert_allclose(ours.numpy(), expected, atol=CYCLE_ATOL)


class TestTriangularSolve:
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
