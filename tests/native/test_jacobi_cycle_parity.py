"""Weighted-Jacobi and dense-transfer hierarchies in the native cycle (A3, rounding class).

The default weighted-Jacobi presets (aggregation V and W, adaptive SA, bootstrap AMG) and
POD2G (a dense basis transfer) compile into ``NativeCycle`` on the CPU like the
Gauss-Seidel ones: one apply equals the torch cycle over the same hierarchy to
``rel <= 1e-12``, PCG takes the same number of iterations, and the solve runs in the
native PCG loop (``NATIVE_PCG_BY_DEVICE["cpu"]``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
from types import MappingProxyType

import pytest
import torch

from torchalg import LoopPolicy, _native_pcg, pcg
from torchalg.multigrid import AMGPreconditioner, PreparedHierarchy, VCycle
from torchalg.preconditioners.implementations.pod import PODCoarseningStrategy
from torchalg.sparse.preconditioners.amg import _native_cycle as native_cycle_module
from torchalg.sparse.preconditioners.amg._native_cycle import NativeCycle, export_cycle
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAPreconditioner
from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner
from torchalg.sparse.preconditioners.amg.coarse_solve import dense_lu_coarse_solver
from torchalg.sparse.preconditioners.amg.smoothers import resolve_jacobi_default
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg, wcycle_amg
from torchalg.utils.pod_basis import compute_pod_basis

_N_LEVELS = 3
_THETA = 0.02
_REL_TOL = 1e-12
_SOLVE_RTOL = 1e-8
_MAXITER = 500
_POD_SNAPSHOTS = 30
_POD_RANK = 12
_BLOCK_COLUMNS = 3

type Build = Callable[[torch.Tensor], AMGPreconditioner]


@pytest.fixture
def pod_basis(grid_csr: torch.Tensor) -> torch.Tensor:
    """POD basis of seeded snapshots; parity needs a dense basis, not a good one."""
    generator = torch.Generator().manual_seed(11)
    snapshots = torch.randn(
        _POD_SNAPSHOTS, grid_csr.shape[0], generator=generator, dtype=torch.float64
    )
    return compute_pod_basis(snapshots, _POD_RANK)


def _pod2g(basis: torch.Tensor, matrix: torch.Tensor) -> AMGPreconditioner:
    cycle = VCycle(
        resolve_jacobi_default(None, None),
        n_pre=2,
        n_post=2,
        coarse_solver_factory=dense_lu_coarse_solver,
        export=export_cycle,
    )
    return AMGPreconditioner(
        coarsening=PODCoarseningStrategy(basis), cycle=cycle, n_levels=2, linear=True
    ).setup(matrix)


_PRESETS: dict[str, Callable[[torch.Tensor], Build]] = {
    "aggregation_v": lambda _: lambda m: vcycle_amg(n_levels=_N_LEVELS, theta=_THETA).setup(m),
    "aggregation_w": lambda _: lambda m: wcycle_amg(n_levels=_N_LEVELS, theta=_THETA).setup(m),
    "adaptive_sa": lambda _: lambda m: AdaptiveSAPreconditioner().setup(m),
    # The default delta (0.7) leaves the 6^3 box a single level; 0.5 coarsens it.
    "bootstrap": lambda _: lambda m: BootstrapAMGPreconditioner(delta=0.5).setup(m),
    "pod2g": lambda basis: partial(_pod2g, basis),
}


@pytest.fixture(params=list(_PRESETS), ids=list(_PRESETS))
def build(request: pytest.FixtureRequest, pod_basis: torch.Tensor) -> Build:
    """Each weighted-Jacobi preset, POD2G bound to its fixture basis."""
    return _PRESETS[request.param](pod_basis)


@pytest.fixture
def rhs(grid_csr: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    return torch.rand(grid_csr.shape[0], generator=generator, dtype=torch.float64)


def _hierarchy(preconditioner: AMGPreconditioner) -> PreparedHierarchy:
    assert preconditioner._hierarchy is not None
    return preconditioner._hierarchy


@pytest.fixture
def native_amg(build: Build, grid_csr: torch.Tensor) -> AMGPreconditioner:
    preconditioner = build(grid_csr)
    assert len(_hierarchy(preconditioner).fine) >= 1
    assert isinstance(_hierarchy(preconditioner).compiled, NativeCycle)
    return preconditioner


@pytest.fixture
def torch_amg(
    build: Build, grid_csr: torch.Tensor, monkeypatch: pytest.MonkeyPatch
) -> AMGPreconditioner:
    with monkeypatch.context() as patch:
        patch.setattr(native_cycle_module, "CYCLE_EXPORT_BY_DEVICE", {})
        preconditioner = build(grid_csr)
    assert _hierarchy(preconditioner).compiled is None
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
