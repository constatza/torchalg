"""Parity and dispatch of the native multigrid cycle (A3, rounding class).

One apply of a Gauss-Seidel smoothed V- or W-cycle compiled into the extension must
equal the torch cycle over the same hierarchy to ``rel <= 1e-12``, and PCG and flexible
CG must take the same number of iterations. That holds for the aggregation presets (LU
coarse solve) and for the prebuilt-hierarchy presets (adaptive SA, bootstrap AMG and
BootCMatch, pseudo-inverse coarse solve). An ``(n, k)`` block runs the k-wide native cycle,
whose column ``j`` equals the one-column native cycle on column ``j`` bitwise. Operands the
extension does not take (autograd, float32) and hierarchies it does not export (moved
hierarchies) keep the torch cycle. ``test_jacobi_cycle_parity`` covers the weighted-Jacobi
and POD2G hierarchies.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from functools import partial

import pytest
import torch

from torchalg import LoopPolicy, _native_pcg, flexible_cg, pcg
from torchalg.models.result import SolverResult
from torchalg.multigrid import AMGPreconditioner, PreparedHierarchy
from torchalg.preconditioners.base import MatrixSetupPreconditioner
from torchalg.sparse.preconditioners.amg import _native_cycle as native_cycle_module
from torchalg.sparse.preconditioners.amg._native_cycle import NativeCycle
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAPreconditioner
from torchalg.sparse.preconditioners.amg.bootcmatch import BootCMatchPreconditioner
from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner
from torchalg.sparse.preconditioners.amg.smoothers import (
    GaussSeidelSmoother,
    MulticolorGaussSeidelSmoother,
)
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg, wcycle_amg
from torchalg.utils import native
from torchalg.utils.device import moved_to

_N_LEVELS = 3
_THETA = 0.02
_REL_TOL = 1e-12
_SOLVE_RTOL = 1e-8
_MAXITER = 500

type Preset = Callable[..., AMGPreconditioner]
type GaussSeidelKind = type[GaussSeidelSmoother | MulticolorGaussSeidelSmoother]


@pytest.fixture(params=[vcycle_amg, wcycle_amg], ids=["V", "W"])
def preset(request: pytest.FixtureRequest) -> Preset:
    return request.param


@pytest.fixture(
    params=[GaussSeidelSmoother, MulticolorGaussSeidelSmoother], ids=["natural", "multicolor"]
)
def gauss_seidel(request: pytest.FixtureRequest) -> GaussSeidelKind:
    """Both sweep orders the native cycle exports."""
    return request.param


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
    generator = torch.Generator().manual_seed(7)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)


def _gauss_seidel_amg(
    preset: Preset, matrix: torch.Tensor, gauss_seidel: GaussSeidelKind
) -> AMGPreconditioner:
    return preset(n_levels=_N_LEVELS, theta=_THETA, smoother=gauss_seidel()).setup(matrix)


def _hierarchy(preconditioner: AMGPreconditioner) -> PreparedHierarchy:
    assert preconditioner._hierarchy is not None
    return preconditioner._hierarchy


@pytest.fixture
def native_amg(
    preset: Preset, matrix: torch.Tensor, gauss_seidel: GaussSeidelKind
) -> AMGPreconditioner:
    preconditioner = _gauss_seidel_amg(preset, matrix, gauss_seidel)
    assert isinstance(_hierarchy(preconditioner).compiled, NativeCycle)
    return preconditioner


@pytest.fixture
def torch_amg(
    preset: Preset,
    matrix: torch.Tensor,
    gauss_seidel: GaussSeidelKind,
    monkeypatch: pytest.MonkeyPatch,
) -> AMGPreconditioner:
    with monkeypatch.context() as patch:
        patch.setattr(native_cycle_module, "CYCLE_EXPORT_BY_DEVICE", {})
        preconditioner = _gauss_seidel_amg(preset, matrix, gauss_seidel)
    assert _hierarchy(preconditioner).compiled is None
    return preconditioner


@pytest.fixture
def forbid_native_apply(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(handle: native.Multigrid, rhs: torch.Tensor) -> torch.Tensor:
        raise AssertionError("the native cycle must not run here")

    monkeypatch.setattr(native, "multigrid_apply", refuse)


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


def test_one_apply_matches_the_torch_cycle(
    native_amg: AMGPreconditioner, torch_amg: AMGPreconditioner, rhs: torch.Tensor
) -> None:
    assert _relative(native_amg.apply(rhs), torch_amg.apply(rhs)) <= _REL_TOL


def test_single_column_block_takes_the_native_cycle(
    native_amg: AMGPreconditioner, torch_amg: AMGPreconditioner, rhs: torch.Tensor
) -> None:
    got = native_amg.apply(rhs.unsqueeze(-1))
    assert got.shape == (rhs.shape[0], 1)
    assert _relative(got, torch_amg.apply(rhs.unsqueeze(-1))) <= _REL_TOL


@pytest.mark.parametrize("k", [2, 9])
def test_block_columns_equal_one_column_applies_bitwise(
    native_amg: AMGPreconditioner, torch_amg: AMGPreconditioner, rhs: torch.Tensor, k: int
) -> None:
    block = torch.stack([rhs * (j + 1) - j for j in range(k)], dim=-1)
    got = native_amg.apply(block)
    assert got.shape == block.shape
    for j in range(k):
        assert torch.equal(got[:, j], native_amg.apply(block[:, j].contiguous()))
    assert _relative(got, torch_amg.apply(block)) <= _REL_TOL


# FCG has no native loop: its native-cycle run is the torch loop applying the compiled cycle.
@pytest.mark.parametrize(
    ("solve", "loop"),
    [(pcg, LoopPolicy.AUTO), (flexible_cg, LoopPolicy.TORCH)],
    ids=["pcg", "fcg"],
)
def test_solver_iterations_identical(
    native_amg: AMGPreconditioner,
    torch_amg: AMGPreconditioner,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    solve: Callable[..., tuple[torch.Tensor, SolverResult]],
    loop: LoopPolicy,
) -> None:
    def iterations(preconditioner: AMGPreconditioner, policy: LoopPolicy) -> int:
        _, info = solve(
            matrix,
            rhs,
            preconditioner=preconditioner,
            rtol=_SOLVE_RTOL,
            maxiter=_MAXITER,
            loop=policy,
        )
        return info.iterations

    assert iterations(native_amg, loop) == iterations(torch_amg, LoopPolicy.TORCH)


def test_pcg_loop_takes_the_compiled_cycle(
    native_amg: AMGPreconditioner, torch_amg: AMGPreconditioner, matrix: torch.Tensor
) -> None:
    export = _native_pcg.preconditioner_export(native_amg)
    assert isinstance(export, native.PcgMultigrid)
    assert isinstance(_hierarchy(native_amg).compiled, NativeCycle)
    assert _native_pcg.preconditioner_export(torch_amg) is None


def test_native_pcg_loop_matches_the_torch_loop(
    native_amg: AMGPreconditioner,
    torch_amg: AMGPreconditioner,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
) -> None:
    x_native, _ = pcg(matrix, rhs, preconditioner=native_amg, rtol=_SOLVE_RTOL, maxiter=_MAXITER)
    x_torch, _ = pcg(
        matrix,
        rhs,
        preconditioner=torch_amg,
        rtol=_SOLVE_RTOL,
        maxiter=_MAXITER,
        loop=LoopPolicy.TORCH,
    )
    assert _relative(x_native, x_torch) <= _SOLVE_RTOL


def test_other_cycle_shape_does_not_export_to_the_pcg_loop(native_amg: AMGPreconditioner) -> None:
    hierarchy = _hierarchy(native_amg)
    assert isinstance(hierarchy.compiled, NativeCycle)
    other = wcycle_amg if hierarchy.compiled.shape.gamma == 1 else vcycle_amg
    native_amg._cycle = other(
        n_levels=_N_LEVELS, theta=_THETA, smoother=GaussSeidelSmoother()
    )._cycle
    assert _native_pcg.preconditioner_export(native_amg) is None


@pytest.mark.usefixtures("forbid_native_apply")
class TestTorchCycleOperands:
    """Operands and hierarchies the extension does not take run the torch cycle."""

    def test_rhs_tracked_by_autograd(
        self, native_amg: AMGPreconditioner, rhs: torch.Tensor
    ) -> None:
        tracked = rhs.clone().requires_grad_()
        native_amg.apply(tracked).sum().backward()
        assert tracked.grad is not None

    def test_float32_hierarchy_does_not_export(
        self,
        preset: Preset,
        matrix: torch.Tensor,
        rhs: torch.Tensor,
        gauss_seidel: GaussSeidelKind,
    ) -> None:
        preconditioner = _gauss_seidel_amg(preset, matrix.to(torch.float32), gauss_seidel)
        assert _hierarchy(preconditioner).compiled is None
        preconditioner.apply(rhs.to(torch.float32))

    def test_move_drops_the_compiled_cycle(
        self, native_amg: AMGPreconditioner, rhs: torch.Tensor
    ) -> None:
        assert moved_to(_hierarchy(native_amg), torch.device("cpu"), torch.float64).compiled is None
        moved = native_amg.to(torch.float32)
        assert _hierarchy(moved).compiled is None
        moved.apply(rhs.to(torch.float32))

    def test_other_cycle_shape_runs_its_own_recursion(
        self, native_amg: AMGPreconditioner, rhs: torch.Tensor
    ) -> None:
        hierarchy = _hierarchy(native_amg)
        assert isinstance(hierarchy.compiled, NativeCycle)
        other = wcycle_amg if hierarchy.compiled.shape.gamma == 1 else vcycle_amg
        cycle = other(n_levels=_N_LEVELS, theta=_THETA, smoother=GaussSeidelSmoother())._cycle
        cycle.apply(hierarchy, rhs)


type Prebuilt = Callable[..., MatrixSetupPreconditioner]

_PREBUILT: dict[str, Prebuilt] = {
    "adaptive_sa": AdaptiveSAPreconditioner,
    # The default delta (0.7) leaves the 6^3 box a single level; 0.5 coarsens it.
    "bootstrap": partial(BootstrapAMGPreconditioner, delta=0.5),
    # The default 40 n^(1/3) coarse bound leaves these n <= 216 grids a single level.
    "bootcmatch": partial(BootCMatchPreconditioner, max_coarse=10),
}


@pytest.fixture(params=list(_PREBUILT), ids=list(_PREBUILT))
def prebuilt(request: pytest.FixtureRequest) -> Prebuilt:
    """The prebuilt-hierarchy presets, whose cycles solve the coarsest level by pseudo-inverse."""
    return _PREBUILT[request.param]


def _prebuilt_hierarchies(
    preconditioner: MatrixSetupPreconditioner,
) -> tuple[PreparedHierarchy, ...]:
    if isinstance(preconditioner, BootCMatchPreconditioner):
        return preconditioner.hierarchies
    assert isinstance(preconditioner, AMGPreconditioner)
    return (_hierarchy(preconditioner),)


def _gauss_seidel_prebuilt(build: Prebuilt, matrix: torch.Tensor) -> MatrixSetupPreconditioner:
    return build(smoother=GaussSeidelSmoother()).setup(matrix)


@pytest.fixture
def native_prebuilt(prebuilt: Prebuilt, matrix: torch.Tensor) -> MatrixSetupPreconditioner:
    preconditioner = _gauss_seidel_prebuilt(prebuilt, matrix)
    hierarchies = _prebuilt_hierarchies(preconditioner)
    assert all(isinstance(h.compiled, NativeCycle) for h in hierarchies)
    return preconditioner


@pytest.fixture
def torch_prebuilt(
    prebuilt: Prebuilt, matrix: torch.Tensor, monkeypatch: pytest.MonkeyPatch
) -> MatrixSetupPreconditioner:
    with monkeypatch.context() as patch:
        patch.setattr(native_cycle_module, "CYCLE_EXPORT_BY_DEVICE", {})
        preconditioner = _gauss_seidel_prebuilt(prebuilt, matrix)
    assert all(h.compiled is None for h in _prebuilt_hierarchies(preconditioner))
    return preconditioner


def test_prebuilt_pcg_loop_export(
    native_prebuilt: MatrixSetupPreconditioner, torch_prebuilt: MatrixSetupPreconditioner
) -> None:
    """Single-hierarchy presets run in the native PCG loop; BootCMatch's composite does not."""
    want = None if isinstance(native_prebuilt, BootCMatchPreconditioner) else native.PcgMultigrid
    export = _native_pcg.preconditioner_export(native_prebuilt)
    assert (export if want is None else type(export)) is want
    assert _native_pcg.preconditioner_export(torch_prebuilt) is None


def test_prebuilt_apply_matches_the_torch_cycle(
    native_prebuilt: MatrixSetupPreconditioner,
    torch_prebuilt: MatrixSetupPreconditioner,
    rhs: torch.Tensor,
) -> None:
    assert _relative(native_prebuilt.apply(rhs), torch_prebuilt.apply(rhs)) <= _REL_TOL


@pytest.mark.parametrize(
    ("solve", "loop"),
    [(pcg, LoopPolicy.AUTO), (flexible_cg, LoopPolicy.TORCH)],
    ids=["pcg", "fcg"],
)
def test_prebuilt_solver_iterations_identical(
    native_prebuilt: MatrixSetupPreconditioner,
    torch_prebuilt: MatrixSetupPreconditioner,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    solve: Callable[..., tuple[torch.Tensor, SolverResult]],
    loop: LoopPolicy,
) -> None:
    def iterations(preconditioner: MatrixSetupPreconditioner, policy: LoopPolicy) -> int:
        _, info = solve(
            matrix,
            rhs,
            preconditioner=preconditioner,
            rtol=_SOLVE_RTOL,
            maxiter=_MAXITER,
            loop=policy,
        )
        return info.iterations

    # A composite with no single compiled cycle (BootCMatch) has no native loop form.
    native_loop = loop if _native_pcg.preconditioner_export(native_prebuilt) else LoopPolicy.TORCH
    assert iterations(native_prebuilt, native_loop) == iterations(torch_prebuilt, LoopPolicy.TORCH)


def test_jacobi_prebuilt_apply_matches_the_torch_cycle(
    prebuilt: Prebuilt, matrix: torch.Tensor, rhs: torch.Tensor, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default weighted-Jacobi levels export too, BootCMatch's composite included."""
    native_jacobi = prebuilt().setup(matrix)
    assert all(isinstance(h.compiled, NativeCycle) for h in _prebuilt_hierarchies(native_jacobi))
    with monkeypatch.context() as patch:
        patch.setattr(native_cycle_module, "CYCLE_EXPORT_BY_DEVICE", {})
        torch_jacobi = prebuilt().setup(matrix)
    assert _relative(native_jacobi.apply(rhs), torch_jacobi.apply(rhs)) <= _REL_TOL


def _round_trip[T: MatrixSetupPreconditioner](preconditioner: T) -> T:
    return pickle.loads(pickle.dumps(preconditioner))


def test_pickle_drops_the_compiled_cycle(
    native_amg: AMGPreconditioner,
    torch_amg: AMGPreconditioner,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
) -> None:
    """A load applies the torch cycle until the next setup, as after ``.to()``."""
    loaded = _round_trip(native_amg)

    assert _hierarchy(loaded).compiled is None
    assert torch.equal(loaded.apply(rhs), torch_amg.apply(rhs))
    assert _relative(loaded.apply(rhs), native_amg.apply(rhs)) <= _REL_TOL
    assert isinstance(_hierarchy(loaded.setup(matrix)).compiled, NativeCycle)
