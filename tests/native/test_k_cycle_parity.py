"""Parity of the native K-cycle (A3, rounding class).

On the native contract a ``KCycle`` compiles like a V-cycle (``NativeCycle``,
``KCycleGamma`` shape): every level runs in one extension call, the inner flexible-CG
steps below each intermediate level included. One apply must equal the torch ``KCycle``
over the same hierarchy (its form kept torch, ``TorchCycleCause.KEPT``) to
``rel <= 1e-12``; a block's column ``j`` is bitwise the one-column apply. The K-cycle
depends on its input nonlinearly, so the solve that pairs with it is flexible CG: the
native and the torch cycle must take the same iterations and reach the same solution to
``rel <= 1e-10``.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable

import pytest
import torch

from tests.support.depth import capped_at
from torchalg import flexible_cg, pcg
from torchalg.batched_cg import BatchedPCGSolver
from torchalg.conjugate_gradient import PCGSolver
from torchalg.multigrid import (
    AMGPreconditioner,
    Compiled,
    KCycle,
    KCycleGamma,
    MultigridSmoother,
    TorchCycle,
)
from torchalg.multigrid.depth import LevelCount
from torchalg.multigrid.hierarchy import TorchCycleCause
from torchalg.sparse.preconditioners.amg._jacobi_omega import SMOOTHING_NOMINAL
from torchalg.sparse.preconditioners.amg._native_cycle import NativeCycle
from torchalg.sparse.preconditioners.amg.coarse_solve import dense_lu_coarse_solver
from torchalg.sparse.preconditioners.amg.smoothers import (
    ForwardBackwardGaussSeidelSmoother,
    GaussSeidelSmoother,
    resolve_jacobi_default,
)
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.utils import native

# Four levels: the K-cycle runs its inner steps on the two intermediate ones.
_N_LEVELS = 4
_THETA = 0.02
_APPLY_REL_TOL = 1e-12
_SOLUTION_REL_TOL = 1e-10
_SOLVE_RTOL = 1e-10
_MAXITER = 500
_COLUMNS = 3

_SMOOTHERS: dict[str, Callable[[], MultigridSmoother]] = {
    "jacobi": lambda: resolve_jacobi_default(None, None, SMOOTHING_NOMINAL),
    "gauss_seidel": GaussSeidelSmoother,
    "forward_backward": ForwardBackwardGaussSeidelSmoother,
}


@pytest.fixture(params=list(_SMOOTHERS))
def smoother(request: pytest.FixtureRequest) -> MultigridSmoother:
    return _SMOOTHERS[request.param]()


@pytest.fixture
def one_smoother() -> MultigridSmoother:
    """A single smoother for the tests whose subject is not the smoother kind."""
    return GaussSeidelSmoother()


@pytest.fixture
def grid_csr(lap2d_dense: torch.Tensor) -> torch.Tensor:
    """Pins this module to the 2-D grid: the cycle code does not depend on the grid."""
    return lap2d_dense.to_sparse_csr()


@pytest.fixture
def matrix(grid_csr: torch.Tensor, index_dtype: torch.dtype) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        grid_csr.crow_indices().to(index_dtype),
        grid_csr.col_indices().to(index_dtype),
        grid_csr.values(),
        grid_csr.shape,
        check_invariants=False,
    )


@pytest.fixture
def rhs(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(17)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)


@pytest.fixture
def block(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(19)
    return torch.rand(matrix.shape[0], _COLUMNS, generator=generator, dtype=torch.float64)


def _k_cycle_amg(smoother: MultigridSmoother, matrix: torch.Tensor) -> AMGPreconditioner:
    amg = AMGPreconditioner(
        coarsening=vcycle_amg(depth=capped_at(_N_LEVELS), theta=_THETA).coarsening,
        cycle=KCycle(smoother, coarse_solver_factory=dense_lu_coarse_solver),
        depth=LevelCount(_N_LEVELS),
    ).setup(matrix)
    assert amg._hierarchy is not None
    assert len(amg._hierarchy.fine) == _N_LEVELS - 1
    return amg


def _torch_twin(native_amg: AMGPreconditioner) -> AMGPreconditioner:
    """The torch K-cycle over the very hierarchy ``native_amg`` prepared."""
    assert native_amg._hierarchy is not None
    preconditioner = pickle.loads(pickle.dumps(native_amg))
    preconditioner._hierarchy = native_amg._hierarchy.levels.exported(
        TorchCycle(TorchCycleCause.KEPT)
    )
    return preconditioner


@pytest.fixture
def native_amg(one_smoother: MultigridSmoother, matrix: torch.Tensor) -> AMGPreconditioner:
    return _k_cycle_amg(one_smoother, matrix)


@pytest.fixture
def torch_amg(native_amg: AMGPreconditioner) -> AMGPreconditioner:
    return _torch_twin(native_amg)


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


def test_one_apply_matches_the_torch_k_cycle(
    smoother: MultigridSmoother, matrix: torch.Tensor, rhs: torch.Tensor
) -> None:
    native_amg = _k_cycle_amg(smoother, matrix)
    form = native_amg.cycle_form()
    assert isinstance(form, Compiled)
    assert isinstance(form.cycle, NativeCycle)
    assert isinstance(form.cycle.handle, native.Multigrid)
    assert isinstance(form.cycle.shape.gamma, KCycleGamma)
    torch_amg = _torch_twin(native_amg)
    assert isinstance(torch_amg.cycle_form(), TorchCycle)
    assert _relative(native_amg.apply(rhs), torch_amg.apply(rhs)) <= _APPLY_REL_TOL


def test_block_columns_equal_one_column_applies_bitwise(
    native_amg: AMGPreconditioner, block: torch.Tensor
) -> None:
    got = native_amg.apply(block)
    assert got.shape == block.shape
    for j in range(_COLUMNS):
        assert torch.equal(got[:, j], native_amg.apply(block[:, j].contiguous()))


def test_flexible_cg_matches_the_torch_k_cycle(
    native_amg: AMGPreconditioner,
    torch_amg: AMGPreconditioner,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
) -> None:
    x_native, got = flexible_cg(
        matrix, rhs, preconditioner=native_amg, rtol=_SOLVE_RTOL, maxiter=_MAXITER
    )
    x_torch, want = flexible_cg(
        matrix, rhs, preconditioner=torch_amg, rtol=_SOLVE_RTOL, maxiter=_MAXITER
    )
    assert got.converged
    assert got.iterations == want.iterations
    assert _relative(x_native, x_torch) <= _SOLUTION_REL_TOL


def test_pcg_rejects_the_nonlinear_k_cycle(
    native_amg: AMGPreconditioner, matrix: torch.Tensor, rhs: torch.Tensor
) -> None:
    with pytest.raises(ValueError):
        pcg(matrix, rhs, preconditioner=native_amg)
    with pytest.raises(ValueError):
        PCGSolver(preconditioner=native_amg)


def test_batched_pcg_rejects_the_nonlinear_k_cycle(
    native_amg: AMGPreconditioner, matrix: torch.Tensor, block: torch.Tensor
) -> None:
    solver = BatchedPCGSolver(native_amg)
    with pytest.raises(ValueError):
        solver.solve(matrix, block, iterations=2)
    with pytest.raises(ValueError):
        solver.trace(matrix, block, iterations=2)
