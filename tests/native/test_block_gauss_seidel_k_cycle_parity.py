"""Block Gauss-Seidel levels under the native K-cycle (rounding class).

A rigid-body-mode smoothed-aggregation hierarchy with ``dofs_per_node > 1`` smooths each
level with ``PreparedBlockGaussSeidel``; a ``KCycle`` over it compiles into ``NativeCycle``
(``KCycleGamma`` shape) with the inner flexible-CG steps below each intermediate level. One
apply must equal the torch ``KCycle`` over the same hierarchy (``TorchCycleCause.KEPT``) to
``rel <= 1e-12``, a block column is bitwise the one-column apply, and flexible CG takes the
same iterations on both cycles and reaches the same solution to ``rel <= 1e-10``.
"""

from __future__ import annotations

import pickle

import pytest
import torch

from tests.support.depth import capped_at
from torchalg import flexible_cg
from torchalg.multigrid import AMGPreconditioner, Compiled, KCycle, KCycleGamma, TorchCycle
from torchalg.multigrid.depth import LevelCount
from torchalg.multigrid.hierarchy import TorchCycleCause
from torchalg.sparse.preconditioners.amg._native_cycle import NativeCycle
from torchalg.sparse.preconditioners.amg.coarse_solve import dense_lu_coarse_solver
from torchalg.sparse.preconditioners.amg.smoothers import BlockGaussSeidelSmoother
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg

# Three levels: the K-cycle runs its inner Krylov step on the one intermediate level.
_N_LEVELS = 3
_ELASTICITY_NODE_DOFS = 2
_APPLY_REL_TOL = 1e-12
_SOLUTION_REL_TOL = 1e-10
_SOLVE_RTOL = 1e-10
_MAXITER = 500
_COLUMNS = 3


@pytest.fixture
def matrix(elasticity_2d: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    return elasticity_2d[0]


@pytest.fixture
def native_amg(elasticity_2d: tuple[torch.Tensor, torch.Tensor]) -> AMGPreconditioner:
    matrix, modes = elasticity_2d
    coarsening = vcycle_amg(
        depth=capped_at(_N_LEVELS),
        theta=0.0,
        candidates=modes,
        dofs_per_node=_ELASTICITY_NODE_DOFS,
        smoother=BlockGaussSeidelSmoother(),
    ).coarsening
    amg = AMGPreconditioner(
        coarsening=coarsening,
        cycle=KCycle(BlockGaussSeidelSmoother(), coarse_solver_factory=dense_lu_coarse_solver),
        depth=LevelCount(_N_LEVELS),
    ).setup(matrix)
    assert amg._hierarchy is not None
    assert len(amg._hierarchy.fine) == _N_LEVELS - 1
    return amg


@pytest.fixture
def torch_amg(native_amg: AMGPreconditioner) -> AMGPreconditioner:
    """The torch K-cycle over the very hierarchy ``native_amg`` prepared."""
    assert native_amg._hierarchy is not None
    preconditioner = pickle.loads(pickle.dumps(native_amg))
    preconditioner._hierarchy = native_amg._hierarchy.levels.exported(
        TorchCycle(TorchCycleCause.KEPT)
    )
    return preconditioner


@pytest.fixture
def rhs(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)


@pytest.fixture
def block(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(11)
    return torch.rand(matrix.shape[0], _COLUMNS, generator=generator, dtype=torch.float64)


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


def test_k_cycle_compiles(native_amg: AMGPreconditioner) -> None:
    form = native_amg.cycle_form()
    assert isinstance(form, Compiled)
    assert isinstance(form.cycle, NativeCycle)
    assert isinstance(form.cycle.shape.gamma, KCycleGamma)


def test_one_apply_matches_the_torch_k_cycle(
    native_amg: AMGPreconditioner, torch_amg: AMGPreconditioner, rhs: torch.Tensor
) -> None:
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
    assert want.converged
    assert got.iterations == want.iterations
    assert _relative(x_native, x_torch) <= _SOLUTION_REL_TOL
