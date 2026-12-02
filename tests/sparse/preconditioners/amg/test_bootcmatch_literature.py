"""Forward/backward Gauss-Seidel and the K-cycle, each checked against the dense oracle.

The sparse and the dense tree run the same matrix; the sweeps and one K-cycle
application must agree.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg.multigrid import KCycle, MultigridCoarsestLevel, MultigridFineLevel, VCycle
from torchalg.multigrid.coarse_solve import lu_coarse_solver
from torchalg.multigrid.hierarchy import MultigridHierarchy
from torchalg.preconditioners.implementations.amg.bootcmatch_coarsening import (
    BootCMatchCoarsening as DenseCoarsening,
)
from torchalg.preconditioners.implementations.amg.smoothers import (
    ForwardBackwardGaussSeidelSmoother as DenseForwardBackward,
)
from torchalg.sparse.preconditioners.amg.bootcmatch_coarsening import (
    BootCMatchCoarsening as SparseCoarsening,
)
from torchalg.sparse.preconditioners.amg.coarse_solve import dense_lu_coarse_solver
from torchalg.sparse.preconditioners.amg.smoothers import (
    ForwardBackwardGaussSeidelSmoother as SparseForwardBackward,
)
from torchalg.sparse.preconditioners.amg.transfer import SparseTransferOperator
from torchalg.utils.dense_transfer import DenseTransferOperator

# --- fixtures -----------------------------------------------------------------------


@pytest.fixture
def poisson_900(anisotropic_2d_factory: Callable[[int, float], torch.Tensor]) -> torch.Tensor:
    """Dense 900x900 2-D Poisson matrix, above the ``40 n^(1/3)`` bound."""
    return anisotropic_2d_factory(30, 1.0)


@pytest.fixture
def residual_900() -> torch.Tensor:
    return torch.randn(900, dtype=torch.float64, generator=torch.Generator().manual_seed(7))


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
    sparse_cycle = KCycle(SparseForwardBackward(), coarse_solver_factory=dense_lu_coarse_solver)

    torch.testing.assert_close(
        sparse_cycle.apply(sparse_cycle.prepare(sparse_h), residual_900),
        dense_cycle.apply(dense_cycle.prepare(dense_h), residual_900),
    )


def test_k_cycle_on_two_levels_is_the_v_cycle(
    poisson_900: torch.Tensor, residual_900: torch.Tensor
) -> None:
    _, sparse_h = _two_level_pair(poisson_900, torch.ones(900, dtype=torch.float64), 2)
    smoother = SparseForwardBackward()
    k_cycle = KCycle(smoother, coarse_solver_factory=dense_lu_coarse_solver)
    v_cycle = VCycle(smoother, n_pre=1, n_post=1, coarse_solver_factory=dense_lu_coarse_solver)

    torch.testing.assert_close(
        k_cycle.apply(k_cycle.prepare(sparse_h), residual_900),
        v_cycle.apply(v_cycle.prepare(sparse_h), residual_900),
    )
