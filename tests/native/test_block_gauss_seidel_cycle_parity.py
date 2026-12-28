"""Block Gauss-Seidel levels in the native cycle (rounding class).

A sparse smoothed-aggregation hierarchy with ``dofs_per_node > 1`` smooths each level with
``PreparedBlockGaussSeidel``: pointwise sweeps on ``M = D^+ A`` after scaling the
right-hand side by ``D^+``, the residual on ``A``. It compiles into ``NativeCycle`` like the
scalar levels: one apply equals the torch cycle over the same hierarchy to ``rel <= 1e-12``
(a block column bitwise the one-column apply), and PCG runs in the native loop with the
torch loop's iteration count.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tests.support.depth import capped_at
from torchalg import LoopPolicy, pcg
from torchalg.models.execution import NativeApply, NativeLoop
from torchalg.multigrid import (
    AMGPreconditioner,
    Compiled,
    CycleExport,
    PreparedHierarchy,
    TorchCycle,
    export_registered,
    keep_torch_cycle,
)
from torchalg.sparse.preconditioners.amg._native_cycle import NativeCycle
from torchalg.sparse.preconditioners.amg.smoothers import BlockGaussSeidelSmoother
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg

from .conftest import with_cycle_export

_N_LEVELS = 3
_ELASTICITY_NODE_DOFS = 2
_REL_TOL = 1e-12
_SOLVE_RTOL = 1e-8
_MAXITER = 500
_BLOCK_COLUMNS = 3

type Build = Callable[[CycleExport], AMGPreconditioner]


@pytest.fixture
def matrix(elasticity_2d: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    return elasticity_2d[0]


@pytest.fixture
def build(elasticity_2d: tuple[torch.Tensor, torch.Tensor]) -> Build:
    """Rigid-body-mode SA-AMG with block Gauss-Seidel levels, set up with a cycle export."""
    matrix, modes = elasticity_2d

    def make(export: CycleExport) -> AMGPreconditioner:
        preconditioner = vcycle_amg(
            depth=capped_at(_N_LEVELS),
            theta=0.0,
            candidates=modes,
            dofs_per_node=_ELASTICITY_NODE_DOFS,
            smoother=BlockGaussSeidelSmoother(),
        )
        return with_cycle_export(preconditioner, export).setup(matrix)

    return make


def _hierarchy(preconditioner: AMGPreconditioner) -> PreparedHierarchy:
    assert preconditioner._hierarchy is not None
    return preconditioner._hierarchy


@pytest.fixture
def native_amg(build: Build) -> AMGPreconditioner:
    preconditioner = build(export_registered)
    form = _hierarchy(preconditioner).form
    assert isinstance(form, Compiled)
    assert isinstance(form.cycle, NativeCycle)
    return preconditioner


@pytest.fixture
def torch_amg(build: Build) -> AMGPreconditioner:
    preconditioner = build(keep_torch_cycle)
    assert isinstance(_hierarchy(preconditioner).form, TorchCycle)
    return preconditioner


@pytest.fixture
def rhs(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)


@pytest.fixture
def block(rhs: torch.Tensor) -> torch.Tensor:
    """``_BLOCK_COLUMNS`` distinct right-hand sides derived from ``rhs``, one per column."""
    return torch.stack([rhs * (j + 1) - j for j in range(_BLOCK_COLUMNS)], dim=-1)


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


def test_one_apply_matches_the_torch_cycle(
    native_amg: AMGPreconditioner, torch_amg: AMGPreconditioner, rhs: torch.Tensor
) -> None:
    assert _relative(native_amg.apply(rhs), torch_amg.apply(rhs)) <= _REL_TOL


def test_block_columns_equal_one_column_applies_bitwise(
    native_amg: AMGPreconditioner, torch_amg: AMGPreconditioner, block: torch.Tensor
) -> None:
    got = native_amg.apply(block)
    for j in range(_BLOCK_COLUMNS):
        assert torch.equal(got[:, j], native_amg.apply(block[:, j].contiguous()))
    assert _relative(got, torch_amg.apply(block)) <= _REL_TOL


def test_pcg_runs_the_native_loop_like_the_torch_loop(
    native_amg: AMGPreconditioner,
    torch_amg: AMGPreconditioner,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
) -> None:
    want, torch_info = pcg(
        matrix,
        rhs,
        preconditioner=torch_amg,
        rtol=_SOLVE_RTOL,
        maxiter=_MAXITER,
        loop=LoopPolicy.TORCH,
    )
    got, native_info = pcg(
        matrix, rhs, preconditioner=native_amg, rtol=_SOLVE_RTOL, maxiter=_MAXITER
    )
    assert native_info.execution.loop == NativeLoop(NativeApply.CYCLE)
    assert native_info.iterations == torch_info.iterations
    assert _relative(got, want) <= 1e-10
