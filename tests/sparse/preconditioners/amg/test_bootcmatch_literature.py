"""BootCMatch literature options (TOMS 2018), each checked against the dense oracle.

Every option of ``torchalg.utils.bootcmatch_options`` and the TOMS 2018 preset runs in
the sparse and the dense tree on the same matrix; the hierarchies and one application
must agree. Option-specific checks pin the behaviour each option documents.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import pytest
import torch

from torchalg import LoopPolicy, flexible_cg
from torchalg.multigrid import (
    KCycle,
    MultigridCoarsestLevel,
    MultigridFineLevel,
    VCycle,
    keep_torch_cycle,
)
from torchalg.multigrid.bootcmatch_setup import toms_max_coarse
from torchalg.multigrid.coarse_solve import (
    CoarseSolverFactory,
    lu_coarse_solver,
    pseudo_inverse_coarse_solver,
)
from torchalg.multigrid.hierarchy import MultigridHierarchy
from torchalg.preconditioners.implementations.amg.bootcmatch import (
    BootCMatchPreconditioner as DenseBootCMatch,
)
from torchalg.preconditioners.implementations.amg.bootcmatch import (
    toms2018_preconditioner as dense_toms2018,
)
from torchalg.preconditioners.implementations.amg.bootcmatch_coarsening import (
    BootCMatchCoarsening as DenseCoarsening,
)
from torchalg.preconditioners.implementations.amg.smoothers import (
    ForwardBackwardGaussSeidelSmoother as DenseForwardBackward,
)
from torchalg.sparse.preconditioners.amg.bootcmatch import BootCMatchPreconditioner
from torchalg.sparse.preconditioners.amg.bootcmatch import (
    toms2018_preconditioner as sparse_toms2018,
)
from torchalg.sparse.preconditioners.amg.bootcmatch_coarsening import (
    BootCMatchCoarsening as SparseCoarsening,
)
from torchalg.sparse.preconditioners.amg.coarse_solve import dense_lu_coarse_solver
from torchalg.sparse.preconditioners.amg.smoothers import (
    ForwardBackwardGaussSeidelSmoother as SparseForwardBackward,
)
from torchalg.sparse.preconditioners.amg.transfer import SparseTransferOperator
from torchalg.utils.bootcmatch_options import (
    SLOW_COARSENING_FACTOR,
    TOMS2018_KRYLOV,
    TOMS_MAX_LEVELS,
    CoarseBound,
    CoarseSizeRule,
    CompositeOrder,
    MatchingWeights,
    SolveCycle,
    matching_weight_values,
)
from torchalg.utils.dense_transfer import DenseTransferOperator

# --- fixtures -----------------------------------------------------------------------


@pytest.fixture
def poisson_900(anisotropic_2d_factory: Callable[[int, float], torch.Tensor]) -> torch.Tensor:
    """Dense 900x900 2-D Poisson matrix, above the ``40 n^(1/3)`` bound."""
    return anisotropic_2d_factory(30, 1.0)


@pytest.fixture
def rotated_900(anisotropic_2d_factory: Callable[[int, float], torch.Tensor]) -> torch.Tensor:
    """Dense 900x900 anisotropic Poisson matrix (eps 0.01)."""
    return anisotropic_2d_factory(30, 0.01)


@pytest.fixture
def slow_coarsening_matrix() -> torch.Tensor:
    """Dense SPD 900x900: a 1-D Laplacian block on the first 100 rows, the rest diagonal.

    A pairwise sweep can pair only rows of the coupled block, so it coarsens by at most
    ``900 / 850``, well below the slow-coarsening ratio.
    """
    n, coupled = 900, 100
    matrix = 4.0 * torch.eye(n, dtype=torch.float64)
    index = torch.arange(coupled - 1)
    matrix[index, index + 1] = -1.0
    matrix[index + 1, index] = -1.0
    return matrix


@pytest.fixture
def residual_900() -> torch.Tensor:
    return torch.randn(900, dtype=torch.float64, generator=torch.Generator().manual_seed(7))


@pytest.fixture
def smooth_vector_900() -> torch.Tensor:
    return torch.rand(900, dtype=torch.float64, generator=torch.Generator().manual_seed(3)) + 0.5


def _level_sizes(preconditioner: BootCMatchPreconditioner | DenseBootCMatch) -> list[list[int]]:
    return [
        [level.matrix.shape[0] for level in h.levels.levels] for h in preconditioner.hierarchies
    ]


def _assert_oracle(
    dense: DenseBootCMatch,
    sparse: BootCMatchPreconditioner,
    residual: torch.Tensor,
) -> None:
    assert _level_sizes(sparse) == _level_sizes(dense)
    for dense_h, sparse_h in zip(dense.hierarchies, sparse.hierarchies, strict=True):
        for dense_level, sparse_level in zip(
            dense_h.levels.levels, sparse_h.levels.levels, strict=True
        ):
            torch.testing.assert_close(sparse_level.matrix.to_dense(), dense_level.matrix)
    torch.testing.assert_close(sparse.apply(residual), dense.apply(residual))


# --- matching weights ---------------------------------------------------------------


def test_log_product_keeps_non_edges_and_takes_the_log_of_the_magnitude() -> None:
    values = torch.tensor([float("-inf"), 0.5, 1.5, -2.0], dtype=torch.float64)

    transformed = matching_weight_values(values, MatchingWeights.LOG_PRODUCT)

    expected = torch.tensor([float("-inf"), 0.5, 1.5, 2.0], dtype=torch.float64).log()
    expected[0] = float("-inf")
    torch.testing.assert_close(transformed, expected)
    assert matching_weight_values(values, MatchingWeights.RAW) is values


@pytest.mark.parametrize("matrix_name", ["poisson_900", "rotated_900"])
def test_log_product_matching_matches_the_dense_oracle_and_the_raw_matching(
    matrix_name: str, smooth_vector_900: torch.Tensor, request: pytest.FixtureRequest
) -> None:
    matrix: torch.Tensor = request.getfixturevalue(matrix_name)
    dense = DenseCoarsening(smooth_vector_900.clone(), weights=MatchingWeights.LOG_PRODUCT)
    sparse = SparseCoarsening(smooth_vector_900.clone(), weights=MatchingWeights.LOG_PRODUCT)
    raw = SparseCoarsening(smooth_vector_900.clone(), weights=MatchingWeights.RAW)

    dense_coarse, _ = dense.build_transfer(matrix)
    sparse_coarse, _ = sparse.build_transfer(matrix.to_sparse_csr())
    raw.build_transfer(matrix.to_sparse_csr())

    torch.testing.assert_close(sparse_coarse.to_dense(), dense_coarse)
    torch.testing.assert_close(sparse.last_prolongation.to_dense(), dense.last_prolongation)
    # On an SPD matrix every weight is positive, so the log changes no comparison.
    torch.testing.assert_close(
        sparse.last_prolongation.to_dense(), raw.last_prolongation.to_dense()
    )


# --- coarse-size rule ---------------------------------------------------------------


def test_fixed_bound_never_stops_the_sweeps() -> None:
    bound = CoarseBound(max_coarse=10, rule=CoarseSizeRule.FIXED)

    assert not bound.sweep_done(1000, 999)
    assert not bound.sweep_done(20, 5)
    assert bound.limit == 10


def test_slow_coarsening_raises_the_bound_for_the_rest_of_the_hierarchy() -> None:
    bound = CoarseBound(max_coarse=10, rule=CoarseSizeRule.SLOW_COARSENING)

    assert not bound.sweep_done(1000, 500)
    assert bound.limit == 10
    assert bound.sweep_done(110, 100)
    assert bound.limit == 10 * SLOW_COARSENING_FACTOR
    assert bound.sweep_done(100, 50)
    assert bound.limit == 10 * SLOW_COARSENING_FACTOR


def test_slow_coarsening_bound_stops_the_level_sweeps_in_both_trees(
    poisson_900: torch.Tensor,
) -> None:
    w = torch.ones(900, dtype=torch.float64)
    # One sweep of 900 lands near 450, already within a bound of 600.
    dense = DenseCoarsening(
        w.clone(),
        matching_sweeps=2,
        bound=CoarseBound(max_coarse=600, rule=CoarseSizeRule.SLOW_COARSENING),
    )
    sparse = SparseCoarsening(
        w.clone(),
        matching_sweeps=2,
        bound=CoarseBound(max_coarse=600, rule=CoarseSizeRule.SLOW_COARSENING),
    )
    single = SparseCoarsening(w.clone(), matching_sweeps=1)

    dense_coarse, _ = dense.build_transfer(poisson_900)
    sparse_coarse, _ = sparse.build_transfer(poisson_900.to_sparse_csr())
    single_coarse, _ = single.build_transfer(poisson_900.to_sparse_csr())

    assert sparse_coarse.shape == single_coarse.shape
    torch.testing.assert_close(sparse_coarse.to_dense(), dense_coarse)


def test_slow_coarsening_rule_stops_at_two_levels_on_slow_coarsening(
    slow_coarsening_matrix: torch.Tensor, residual_900: torch.Tensor
) -> None:
    slow = CoarseSizeRule.SLOW_COARSENING
    dense = DenseBootCMatch(seed=0, max_hierarchies=1, coarse_size_rule=slow)
    dense.setup(slow_coarsening_matrix)
    sparse = BootCMatchPreconditioner(seed=0, max_hierarchies=1, coarse_size_rule=slow)
    sparse.setup(slow_coarsening_matrix.to_sparse_csr())
    fixed = BootCMatchPreconditioner(
        seed=0, max_hierarchies=1, coarse_size_rule=CoarseSizeRule.FIXED
    ).setup(slow_coarsening_matrix.to_sparse_csr())

    sizes = _level_sizes(sparse)[0]
    assert len(sizes) == 2
    assert sizes[-1] > toms_max_coarse(900)
    assert len(_level_sizes(fixed)[0]) > 2
    _assert_oracle(dense, sparse, residual_900)


# --- coarse solver, levels, composite order ------------------------------------------


def test_lu_coarse_solver_matches_the_dense_oracle_and_the_pseudo_inverse(
    poisson_900: torch.Tensor, residual_900: torch.Tensor
) -> None:
    dense = DenseBootCMatch(seed=0, coarse_solver=lu_coarse_solver).setup(poisson_900)
    sparse = BootCMatchPreconditioner(seed=0, coarse_solver=dense_lu_coarse_solver).setup(
        poisson_900.to_sparse_csr()
    )
    pinv = DenseBootCMatch(seed=0, coarse_solver=pseudo_inverse_coarse_solver).setup(poisson_900)

    _assert_oracle(dense, sparse, residual_900)
    torch.testing.assert_close(dense.apply(residual_900), pinv.apply(residual_900))


def test_symmetrized_composite_applies_the_hierarchies_forward_then_back(
    rotated_900: torch.Tensor, residual_900: torch.Tensor
) -> None:
    symmetrized = CompositeOrder.SYMMETRIZED
    dense = DenseBootCMatch(
        seed=0, rho_desired=0.0, max_hierarchies=2, composite_order=symmetrized
    ).setup(rotated_900)
    sparse = BootCMatchPreconditioner(
        seed=0, rho_desired=0.0, max_hierarchies=2, composite_order=symmetrized
    )
    sparse.setup(rotated_900.to_sparse_csr())

    assert len(sparse.hierarchies) == 2
    _assert_oracle(dense, sparse, residual_900)
    # B = B0 B1 B0: symmetric, so u^T B v == v^T B u.
    other = torch.randn(900, dtype=torch.float64, generator=torch.Generator().manual_seed(11))
    torch.testing.assert_close(
        other @ sparse.apply(residual_900), residual_900 @ sparse.apply(other)
    )


@pytest.mark.parametrize(
    ("preconditioner_class", "lu_factory"),
    [(BootCMatchPreconditioner, dense_lu_coarse_solver), (DenseBootCMatch, lu_coarse_solver)],
)
def test_defaults_are_the_measured_choices(
    preconditioner_class: type[BootCMatchPreconditioner | DenseBootCMatch],
    lu_factory: CoarseSolverFactory,
) -> None:
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(preconditioner_class).parameters.items()
    }

    assert defaults["matching_weights"] is MatchingWeights.LOG_PRODUCT
    assert defaults["max_levels"] == TOMS_MAX_LEVELS
    assert defaults["coarse_solver"] is lu_factory
    assert defaults["composite_order"] is CompositeOrder.SYMMETRIZED
    assert defaults["coarse_size_rule"] is CoarseSizeRule.FIXED
    assert defaults["solve_cycle"] is SolveCycle.V_CYCLE
    assert defaults["smoother"] is None


# --- forward/backward Gauss-Seidel and the K-cycle -----------------------------------


def test_forward_backward_gauss_seidel_sweeps_match_triangular_solves(
    poisson_900: torch.Tensor, residual_900: torch.Tensor
) -> None:
    lower = torch.tril(poisson_900)
    upper = torch.triu(poisson_900)
    strict_lower = torch.tril(poisson_900, -1)
    forward = torch.linalg.solve_triangular(lower, residual_900.unsqueeze(1), upper=False)
    forward = forward.squeeze(1)
    backward = torch.linalg.solve_triangular(
        upper, (residual_900 - strict_lower @ forward).unsqueeze(1), upper=True
    ).squeeze(1)

    for prepared in (
        DenseForwardBackward().prepare(poisson_900),
        SparseForwardBackward().prepare(poisson_900.to_sparse_csr()),
    ):
        pre = prepared.smooth_from_zero(residual_900, 1)
        torch.testing.assert_close(pre, forward)
        torch.testing.assert_close(prepared.smooth(residual_900, pre, 1), backward)


def _two_level_pair(
    matrix: torch.Tensor, w: torch.Tensor, levels: int
) -> tuple[MultigridHierarchy, MultigridHierarchy]:
    """The same BootCMatch hierarchy of ``levels`` levels, dense and sparse CSR."""
    dense_c, sparse_c = DenseCoarsening(w.clone()), SparseCoarsening(w.clone())
    dense_fine, sparse_fine = [], []
    dense_a, sparse_a = matrix, matrix.to_sparse_csr()
    for _ in range(levels - 1):
        dense_next, dense_t = dense_c.build_transfer(dense_a)
        sparse_next, sparse_t = sparse_c.build_transfer(sparse_a)
        assert isinstance(dense_t, DenseTransferOperator)
        assert isinstance(sparse_t, SparseTransferOperator)
        dense_fine.append(MultigridFineLevel(matrix=dense_a, transfer=dense_t))
        sparse_fine.append(MultigridFineLevel(matrix=sparse_a, transfer=sparse_t))
        dense_a, sparse_a = dense_next, sparse_next
    return (
        MultigridHierarchy(fine=tuple(dense_fine), coarsest=MultigridCoarsestLevel(dense_a)),
        MultigridHierarchy(fine=tuple(sparse_fine), coarsest=MultigridCoarsestLevel(sparse_a)),
    )


def test_k_cycle_matches_the_dense_oracle(
    poisson_900: torch.Tensor, residual_900: torch.Tensor
) -> None:
    dense_h, sparse_h = _two_level_pair(poisson_900, torch.ones(900, dtype=torch.float64), 4)
    dense_cycle = KCycle(DenseForwardBackward(), coarse_solver_factory=lu_coarse_solver)
    sparse_cycle = KCycle(
        SparseForwardBackward(),
        coarse_solver_factory=dense_lu_coarse_solver,
        export=keep_torch_cycle,
    )

    torch.testing.assert_close(
        sparse_cycle.apply(sparse_cycle.prepare(sparse_h), residual_900),
        dense_cycle.apply(dense_cycle.prepare(dense_h), residual_900),
    )


def test_k_cycle_on_two_levels_is_the_v_cycle(
    poisson_900: torch.Tensor, residual_900: torch.Tensor
) -> None:
    _, sparse_h = _two_level_pair(poisson_900, torch.ones(900, dtype=torch.float64), 2)
    smoother = SparseForwardBackward()
    k_cycle = KCycle(
        smoother, coarse_solver_factory=dense_lu_coarse_solver, export=keep_torch_cycle
    )
    # The test smoother has no native form: the V-cycle runs torch by design.
    v_cycle = VCycle(
        smoother,
        n_pre=1,
        n_post=1,
        coarse_solver_factory=dense_lu_coarse_solver,
        export=keep_torch_cycle,
    )

    torch.testing.assert_close(
        k_cycle.apply(k_cycle.prepare(sparse_h), residual_900),
        v_cycle.apply(v_cycle.prepare(sparse_h), residual_900),
    )


def test_k_cycle_preconditioner_requires_flexible_cg(
    poisson_900: torch.Tensor, residual_900: torch.Tensor
) -> None:
    k_cycle = SolveCycle.K_CYCLE
    dense = DenseBootCMatch(seed=0, solve_cycle=k_cycle, max_hierarchies=1).setup(poisson_900)
    sparse = _torch_k_cycle(
        BootCMatchPreconditioner(seed=0, solve_cycle=k_cycle, max_hierarchies=1)
    ).setup(poisson_900.to_sparse_csr())

    assert sparse.requires_flexible_cg
    assert not BootCMatchPreconditioner(seed=0).requires_flexible_cg
    _assert_oracle(dense, sparse, residual_900)


def _torch_k_cycle(preconditioner: BootCMatchPreconditioner) -> BootCMatchPreconditioner:
    """``preconditioner``, before ``setup``, with its K-cycle kept torch on the contract.

    A K-cycle has no native form yet, so on the contract it is ``Refused`` and raises; the
    replication runs it as the torch reference (``keep_torch_cycle``).
    """
    cycle = vars(preconditioner)["_cycle"]
    assert isinstance(cycle, KCycle)
    cycle._export = keep_torch_cycle
    return preconditioner


# --- TOMS 2018 preset ---------------------------------------------------------------


def test_toms2018_preset_matches_the_dense_oracle(
    poisson_900: torch.Tensor, residual_900: torch.Tensor
) -> None:
    dense = dense_toms2018().setup(poisson_900)
    sparse = _torch_k_cycle(sparse_toms2018()).setup(poisson_900.to_sparse_csr())

    assert len(sparse.hierarchies) == 1
    assert sparse.requires_flexible_cg
    _assert_oracle(dense, sparse, residual_900)


def test_toms2018_preset_solves_with_fcg1_to_the_paper_tolerance(
    poisson_900: torch.Tensor,
) -> None:
    matrix = poisson_900.to_sparse_csr()
    rhs = torch.ones(900, dtype=torch.float64)
    preconditioner = _torch_k_cycle(sparse_toms2018()).setup(matrix)

    solution, info = flexible_cg(
        matrix,
        rhs,
        preconditioner=preconditioner,
        m_max=TOMS2018_KRYLOV.fcg_window,
        rtol=TOMS2018_KRYLOV.rtol,
        maxiter=TOMS2018_KRYLOV.maxiter,
        # A BootCMatch composite has no native form yet.
        loop=LoopPolicy.TORCH,
    )

    assert info.converged
    assert info.iterations < 20
    assert torch.linalg.norm(rhs - poisson_900 @ solution) <= 1e-6 * torch.linalg.norm(rhs)
