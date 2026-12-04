"""Weighted-Jacobi and dense-transfer hierarchies in the native cycle (A3, rounding class).

The default weighted-Jacobi presets (aggregation V and W, adaptive SA, bootstrap AMG) and
POD2G (a dense basis transfer), hand-built as ``AMGPreconditioner(VCycle(...))`` with no
``export``, compile into ``NativeCycle`` on the CPU like the Gauss-Seidel ones: one apply equals the torch cycle over the same hierarchy to
``rel <= 1e-12``, PCG takes the same number of iterations, and the solve runs in the
native PCG loop (``NATIVE_PCG_BY_DEVICE["cpu"]``). A hand-built hierarchy with a level
that has no native form refuses the native loop with ``NO_EXPORT``, and so does applying it
to an on-contract right-hand side; with no compiler registered an on-contract hierarchy is
refused too, the refusal is decided once and narrows nothing; a dense hierarchy keeps the
torch cycle. The torch-cycle oracle is each build with ``export=keep_torch_cycle``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import MappingProxyType

import pytest
import torch

from torchalg import LoopPolicy, NativeLoopUnavailable, _native_pcg, flexible_cg, pcg
from torchalg.models.execution import NativeApply, NativeLoop, RefusalReason
from torchalg.multigrid import (
    AMGPreconditioner,
    Compiled,
    CycleExport,
    CycleShape,
    MultigridCoarsestLevel,
    MultigridHierarchy,
    PreparedHierarchy,
    Refused,
    TorchCycle,
    VCycle,
    VGamma,
    export_registered,
    keep_torch_cycle,
)
from torchalg.multigrid import cycle as cycle_module
from torchalg.multigrid.protocols import PreparedSmoother
from torchalg.preconditioners.base import Placement
from torchalg.preconditioners.implementations.amg.smoothers import JacobiSmoother
from torchalg.sparse.preconditioners.amg._native_cycle import (
    NATIVE_SMOOTHER_BY_TYPE,
    NativeCycle,
    compile_native_cycle,
)
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAPreconditioner
from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner
from torchalg.sparse.preconditioners.amg.smoothers import resolve_jacobi_default
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg, wcycle_amg
from torchalg.utils import native

from .conftest import Pod2gBuild, with_cycle_export

_N_LEVELS = 3
_THETA = 0.02
_REL_TOL = 1e-12
_SOLVE_RTOL = 1e-8
_MAXITER = 500
_BLOCK_COLUMNS = 3

type Build = Callable[[torch.Tensor, CycleExport], AMGPreconditioner]


_PRESETS: dict[str, Callable[[], AMGPreconditioner]] = {
    "aggregation_v": lambda: vcycle_amg(n_levels=_N_LEVELS, theta=_THETA),
    "aggregation_w": lambda: wcycle_amg(n_levels=_N_LEVELS, theta=_THETA),
    "adaptive_sa": AdaptiveSAPreconditioner,
    # The default delta (0.7) leaves the 6^3 box a single level; 0.5 coarsens it.
    "bootstrap": lambda: BootstrapAMGPreconditioner(delta=0.5),
}
_POD2G = "pod2g"


@pytest.fixture(params=[*_PRESETS, _POD2G])
def build(request: pytest.FixtureRequest, pod2g: Pod2gBuild) -> Build:
    """Each weighted-Jacobi preset, and POD2G built by hand, set up with a cycle export."""
    if request.param == _POD2G:
        return lambda matrix, export: pod2g(matrix, export=export)
    make = _PRESETS[request.param]
    return lambda matrix, export: with_cycle_export(make(), export).setup(matrix)


@pytest.fixture
def rhs(grid_csr: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    return torch.rand(grid_csr.shape[0], generator=generator, dtype=torch.float64)


def _hierarchy(preconditioner: AMGPreconditioner) -> PreparedHierarchy:
    assert preconditioner._hierarchy is not None
    return preconditioner._hierarchy


def _is_native(hierarchy: PreparedHierarchy) -> bool:
    return isinstance(hierarchy.form, Compiled) and isinstance(hierarchy.form.cycle, NativeCycle)


@pytest.fixture
def native_amg(build: Build, grid_csr: torch.Tensor) -> AMGPreconditioner:
    preconditioner = build(grid_csr, export_registered)
    assert len(_hierarchy(preconditioner).fine) >= 1
    assert _is_native(_hierarchy(preconditioner))
    return preconditioner


@pytest.fixture
def torch_amg(build: Build, grid_csr: torch.Tensor) -> AMGPreconditioner:
    preconditioner = build(grid_csr, keep_torch_cycle)
    assert isinstance(_hierarchy(preconditioner).form, TorchCycle)
    return preconditioner


@pytest.fixture
def native_pcg_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Counts the solves the native PCG loop runs."""
    calls: list[int] = []
    real = _native_pcg.NATIVE_PCG_BY_DEVICE["cpu"]

    def spy(plan: _native_pcg.PcgPlan, rhs_norm: float, maxiter: int) -> object:
        calls.append(maxiter)
        return real(plan, rhs_norm, maxiter)

    monkeypatch.setattr(_native_pcg, "NATIVE_PCG_BY_DEVICE", MappingProxyType({"cpu": spy}))
    yield calls


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


def test_one_apply_matches_the_torch_cycle(
    native_amg: AMGPreconditioner, torch_amg: AMGPreconditioner, rhs: torch.Tensor
) -> None:
    assert _relative(native_amg.apply(rhs), torch_amg.apply(rhs)) <= _REL_TOL


@pytest.fixture
def block(rhs: torch.Tensor) -> torch.Tensor:
    """``_BLOCK_COLUMNS`` distinct right-hand sides derived from ``rhs``, one per column."""
    return torch.stack([rhs * (j + 1) - j for j in range(_BLOCK_COLUMNS)], dim=-1)


def test_block_columns_equal_one_column_applies_bitwise(
    native_amg: AMGPreconditioner,
    torch_amg: AMGPreconditioner,
    block: torch.Tensor,
) -> None:
    got = native_amg.apply(block)
    for j in range(_BLOCK_COLUMNS):
        assert torch.equal(got[:, j], native_amg.apply(block[:, j].contiguous()))
    assert _relative(got, torch_amg.apply(block)) <= _REL_TOL


def test_pcg_iterations_identical_in_the_native_loop(
    native_amg: AMGPreconditioner,
    torch_amg: AMGPreconditioner,
    grid_csr: torch.Tensor,
    rhs: torch.Tensor,
    native_pcg_calls: list[int],
) -> None:
    _, torch_info = pcg(
        grid_csr,
        rhs,
        preconditioner=torch_amg,
        rtol=_SOLVE_RTOL,
        maxiter=_MAXITER,
        loop=LoopPolicy.TORCH,
    )
    assert native_pcg_calls == []
    _, native_info = pcg(
        grid_csr, rhs, preconditioner=native_amg, rtol=_SOLVE_RTOL, maxiter=_MAXITER
    )
    assert native_pcg_calls == [_MAXITER]
    assert native_info.iterations == torch_info.iterations


_SOLUTION_REL_TOL = 1e-10


def test_hand_built_pod2g_runs_the_native_loop_like_the_torch_loop(
    pod2g: Pod2gBuild, grid_csr: torch.Tensor, rhs: torch.Tensor
) -> None:
    """The benchmark registry's ``_pod_amg`` form: AUTO runs native, TORCH is the oracle."""
    preconditioner = pod2g(grid_csr)
    want, torch_info = pcg(
        grid_csr,
        rhs,
        preconditioner=preconditioner,
        rtol=_SOLVE_RTOL,
        maxiter=_MAXITER,
        loop=LoopPolicy.TORCH,
    )
    got, native_info = pcg(
        grid_csr, rhs, preconditioner=preconditioner, rtol=_SOLVE_RTOL, maxiter=_MAXITER
    )
    assert native_info.execution.loop == NativeLoop(NativeApply.CYCLE)
    assert native_info.iterations == torch_info.iterations
    assert _relative(got, want) <= _SOLUTION_REL_TOL


@dataclass(frozen=True, slots=True)
class _UserPrepared:
    """A user's prepared smoother: weighted-Jacobi sweeps behind a type with no native form."""

    sweeps: PreparedSmoother

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.sweeps.residual(rhs, x)

    def smooth(self, rhs: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
        return self.sweeps.smooth(rhs, x, steps)

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        return self.sweeps.smooth_from_zero(rhs, steps)


class _UserSmoother:
    """A user ``MultigridSmoother`` the extension has no form for: ``Refused`` on the contract."""

    placement = Placement.SPMV_BOUND

    def prepare(self, A: torch.Tensor) -> _UserPrepared:
        return _UserPrepared(resolve_jacobi_default(None, None).prepare(A))


def test_hand_built_level_without_a_native_form_refuses_the_native_loop(
    pod2g: Pod2gBuild, grid_csr: torch.Tensor, rhs: torch.Tensor
) -> None:
    preconditioner = pod2g(grid_csr, smoother=_UserSmoother())
    assert isinstance(_hierarchy(preconditioner).form, Refused)
    with pytest.raises(NativeLoopUnavailable) as raised:
        pcg(grid_csr, rhs, preconditioner=preconditioner, rtol=_SOLVE_RTOL)
    assert raised.value.reason is RefusalReason.NO_EXPORT


@pytest.fixture
def refused_pod2g(pod2g: Pod2gBuild, grid_csr: torch.Tensor) -> AMGPreconditioner:
    """Hand-built POD2G whose smoother has no native form: ``Refused`` on the contract."""
    preconditioner = pod2g(grid_csr, smoother=_UserSmoother())
    assert isinstance(_hierarchy(preconditioner).form, Refused)
    return preconditioner


def test_refused_apply_raises_on_an_on_contract_rhs(
    refused_pod2g: AMGPreconditioner, grid_csr: torch.Tensor, rhs: torch.Tensor
) -> None:
    """No silent torch cycle on the contract: a direct apply, and so FCG, raise ``NO_EXPORT``."""
    with pytest.raises(NativeLoopUnavailable) as raised:
        refused_pod2g.apply(rhs)
    assert raised.value.reason is RefusalReason.NO_EXPORT
    with pytest.raises(NativeLoopUnavailable):
        flexible_cg(grid_csr, rhs, preconditioner=refused_pod2g)


@pytest.fixture
def csr_operand_calls(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """Records every index narrowing a cycle export asks for."""
    calls: list[torch.Tensor] = []
    real = native.csr_operand

    def spy(matrix: torch.Tensor) -> torch.Tensor | None:
        calls.append(matrix)
        return real(matrix)

    monkeypatch.setattr(native, "csr_operand", spy)
    return calls


def test_refusal_narrows_nothing_and_is_decided_once(
    refused_pod2g: AMGPreconditioner, csr_operand_calls: list[torch.Tensor]
) -> None:
    hierarchy = _hierarchy(refused_pod2g)
    csr_operand_calls.clear()
    shape = CycleShape(gamma=VGamma(), n_pre=2, n_post=2)
    assert isinstance(export_registered(hierarchy.levels, shape), Refused)
    assert csr_operand_calls == []
    assert refused_pod2g._cycle.prepare(hierarchy) is hierarchy


def test_unregistered_smoother_type_refuses_the_compile(refused_pod2g: AMGPreconditioner) -> None:
    levels = _hierarchy(refused_pod2g).levels
    assert type(levels.fine[0].smoother) not in NATIVE_SMOOTHER_BY_TYPE
    shape = CycleShape(gamma=VGamma(), n_pre=2, n_post=2)
    assert isinstance(compile_native_cycle(levels, shape), Refused)


def test_on_contract_hierarchy_without_a_compiler_is_refused(
    pod2g: Pod2gBuild, grid_csr: torch.Tensor, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shared cycle decides the contract: an empty registry refuses, never torch."""
    monkeypatch.setattr(cycle_module, "CYCLE_EXPORT_BY_DEVICE", {})
    assert isinstance(_hierarchy(pod2g(grid_csr)).form, Refused)


def test_dense_single_level_hierarchy_keeps_the_torch_cycle(
    grid_csr: torch.Tensor, rhs: torch.Tensor
) -> None:
    """Only the coarse solve, which alone would export, over a dense matrix: off the contract."""
    dense = grid_csr.to_dense()
    cycle = VCycle(JacobiSmoother())
    prepared = cycle.prepare(MultigridHierarchy((), MultigridCoarsestLevel(dense)))
    assert isinstance(prepared.form, TorchCycle)
    assert torch.allclose(dense @ cycle.apply(prepared, rhs), rhs)
