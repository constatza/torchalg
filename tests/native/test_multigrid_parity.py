"""Parity and dispatch of the native multigrid cycle (A3, rounding class).

One apply of a Gauss-Seidel smoothed V- or W-cycle compiled into the extension must
equal the torch cycle over the same hierarchy to ``rel <= 1e-12``, and PCG and flexible
CG must take the same number of iterations. That holds for the aggregation presets (LU
coarse solve) and for the prebuilt-hierarchy presets (adaptive SA, bootstrap AMG and
BootCMatch, pseudo-inverse coarse solve). An ``(n, k)`` block runs the k-wide native cycle,
whose column ``j`` equals the one-column native cycle on column ``j`` bitwise. Operands the
extension does not take (autograd, float32) keep the torch cycle; a preconditioner moved
or loaded back onto the native contract compiles its cycle again, and one set up off the
contract names that cause when an on-contract solve refuses it. The torch-cycle oracle is
the same preset with ``export=keep_torch_cycle``. ``test_jacobi_cycle_parity`` covers the
weighted-Jacobi and POD2G hierarchies.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from functools import partial

import pytest
import torch

from tests.support.depth import capped_at
from torchalg import LoopPolicy, NativeLoopUnavailable, _native_pcg, flexible_cg, pcg
from torchalg.models.execution import NativeApply, NativeLoop, RefusalReason
from torchalg.models.result import SolverResult
from torchalg.multigrid import (
    AMGPreconditioner,
    Compiled,
    PreparedHierarchy,
    TorchCycle,
    Undecided,
    VGamma,
    keep_torch_cycle,
)
from torchalg.preconditioners.base import MatrixSetupPreconditioner
from torchalg.sparse.preconditioners.amg._native_cycle import NativeCycle
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAPreconditioner
from torchalg.sparse.preconditioners.amg.bootcmatch import BootCMatchPreconditioner
from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner
from torchalg.sparse.preconditioners.amg.smoothers import (
    ForwardBackwardGaussSeidelSmoother,
    GaussSeidelSmoother,
    MulticolorGaussSeidelSmoother,
)
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg, wcycle_amg
from torchalg.utils import native
from torchalg.utils.device import moved_to

from .conftest import with_cycle_export

_N_LEVELS = 3
_THETA = 0.02
_REL_TOL = 1e-12
_SOLVE_RTOL = 1e-8
_MAXITER = 500

type Preset = Callable[..., AMGPreconditioner]
type GaussSeidelKind = type[
    GaussSeidelSmoother | MulticolorGaussSeidelSmoother | ForwardBackwardGaussSeidelSmoother
]


@pytest.fixture(params=[vcycle_amg, wcycle_amg], ids=["V", "W"])
def preset(request: pytest.FixtureRequest) -> Preset:
    return request.param


@pytest.fixture(
    params=[GaussSeidelSmoother, MulticolorGaussSeidelSmoother, ForwardBackwardGaussSeidelSmoother],
    ids=["natural", "multicolor", "forward_backward"],
)
def gauss_seidel(request: pytest.FixtureRequest) -> GaussSeidelKind:
    """Every Gauss-Seidel smoother the native cycle exports: both symmetric sweep orders,
    and forward pre- with backward post-smoothing (TOMS 2018)."""
    return request.param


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
    generator = torch.Generator().manual_seed(7)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)


def _gauss_seidel_amg(
    preset: Preset, matrix: torch.Tensor, gauss_seidel: GaussSeidelKind
) -> AMGPreconditioner:
    return preset(depth=capped_at(_N_LEVELS), theta=_THETA, smoother=gauss_seidel()).setup(matrix)


def _hierarchy(preconditioner: AMGPreconditioner) -> PreparedHierarchy:
    assert preconditioner._hierarchy is not None
    return preconditioner._hierarchy


def _native_cycle(hierarchy: PreparedHierarchy) -> NativeCycle:
    """The hierarchy's compiled ``NativeCycle``; fails the test on any other form."""
    assert isinstance(hierarchy.form, Compiled)
    assert isinstance(hierarchy.form.cycle, NativeCycle)
    return hierarchy.form.cycle


def _is_native(hierarchy: PreparedHierarchy) -> bool:
    return isinstance(hierarchy.form, Compiled) and isinstance(hierarchy.form.cycle, NativeCycle)


@pytest.fixture
def native_amg(
    preset: Preset, matrix: torch.Tensor, gauss_seidel: GaussSeidelKind
) -> AMGPreconditioner:
    preconditioner = _gauss_seidel_amg(preset, matrix, gauss_seidel)
    assert _is_native(_hierarchy(preconditioner))
    return preconditioner


@pytest.fixture
def torch_amg(
    preset: Preset, matrix: torch.Tensor, gauss_seidel: GaussSeidelKind
) -> AMGPreconditioner:
    unset = preset(depth=capped_at(_N_LEVELS), theta=_THETA, smoother=gauss_seidel())
    preconditioner = with_cycle_export(unset, keep_torch_cycle).setup(matrix)
    assert isinstance(_hierarchy(preconditioner).form, TorchCycle)
    return preconditioner


@pytest.fixture
def v_native_amg(matrix: torch.Tensor, gauss_seidel: GaussSeidelKind) -> AMGPreconditioner:
    """V-cycle over each smoother kind: the smoother selects the native code, the preset does not."""
    preconditioner = _gauss_seidel_amg(vcycle_amg, matrix, gauss_seidel)
    assert _is_native(_hierarchy(preconditioner))
    return preconditioner


@pytest.fixture
def v_torch_amg(matrix: torch.Tensor, gauss_seidel: GaussSeidelKind) -> AMGPreconditioner:
    unset = vcycle_amg(depth=capped_at(_N_LEVELS), theta=_THETA, smoother=gauss_seidel())
    preconditioner = with_cycle_export(unset, keep_torch_cycle).setup(matrix)
    assert isinstance(_hierarchy(preconditioner).form, TorchCycle)
    return preconditioner


@pytest.fixture
def one_native(matrix: torch.Tensor) -> AMGPreconditioner:
    """One native V-cycle (natural Gauss-Seidel) for the dispatch and round-trip tests."""
    preconditioner = _gauss_seidel_amg(vcycle_amg, matrix, GaussSeidelSmoother)
    assert _is_native(_hierarchy(preconditioner))
    return preconditioner


@pytest.fixture
def one_torch(matrix: torch.Tensor) -> AMGPreconditioner:
    unset = vcycle_amg(depth=capped_at(_N_LEVELS), theta=_THETA, smoother=GaussSeidelSmoother())
    preconditioner = with_cycle_export(unset, keep_torch_cycle).setup(matrix)
    assert isinstance(_hierarchy(preconditioner).form, TorchCycle)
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


@pytest.mark.slow
def test_one_apply_matches_the_torch_cycle_at_10k(lap2d_10k_csr: torch.Tensor) -> None:
    generator = torch.Generator().manual_seed(7)
    rhs_10k = torch.rand(lap2d_10k_csr.shape[0], generator=generator, dtype=torch.float64)
    native_amg = _gauss_seidel_amg(vcycle_amg, lap2d_10k_csr, GaussSeidelSmoother)
    assert _is_native(_hierarchy(native_amg))
    unset = vcycle_amg(depth=capped_at(_N_LEVELS), theta=_THETA, smoother=GaussSeidelSmoother())
    torch_amg = with_cycle_export(unset, keep_torch_cycle).setup(lap2d_10k_csr)

    assert _relative(native_amg.apply(rhs_10k), torch_amg.apply(rhs_10k)) <= _REL_TOL


# k = 1 is the (n, 1) block, 9 crosses the native column group of 8.
@pytest.mark.parametrize("k", [1, 2, 9])
def test_block_columns_equal_one_column_applies_bitwise(
    v_native_amg: AMGPreconditioner, v_torch_amg: AMGPreconditioner, rhs: torch.Tensor, k: int
) -> None:
    block = torch.stack([rhs * (j + 1) - j for j in range(k)], dim=-1)
    got = v_native_amg.apply(block)
    assert got.shape == block.shape
    for j in range(k):
        assert torch.equal(got[:, j], v_native_amg.apply(block[:, j].contiguous()))
    assert _relative(got, v_torch_amg.apply(block)) <= _REL_TOL


# FCG has no native loop: its native-cycle run is the torch loop applying the compiled cycle.
@pytest.mark.parametrize("solve", [pcg, flexible_cg], ids=["pcg", "fcg"])
def test_solver_iterations_identical(
    native_amg: AMGPreconditioner,
    torch_amg: AMGPreconditioner,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    solve: Callable[..., tuple[torch.Tensor, SolverResult]],
) -> None:
    def run(
        preconditioner: AMGPreconditioner, policy: LoopPolicy
    ) -> tuple[torch.Tensor, SolverResult]:
        return solve(
            matrix,
            rhs,
            preconditioner=preconditioner,
            rtol=_SOLVE_RTOL,
            maxiter=_MAXITER,
            loop=policy,
        )

    x_native, native_info = run(native_amg, LoopPolicy.AUTO)
    x_torch, torch_info = run(torch_amg, LoopPolicy.TORCH)
    assert native_info.iterations == torch_info.iterations
    assert _relative(x_native, x_torch) <= _SOLVE_RTOL


def test_pcg_loop_takes_the_compiled_cycle(
    one_native: AMGPreconditioner, one_torch: AMGPreconditioner
) -> None:
    assert isinstance(_native_pcg.preconditioner_export(one_native), native.PcgMultigrid)
    assert isinstance(_native_pcg.preconditioner_export(one_torch), RefusalReason)


def test_other_cycle_shape_has_no_native_export(
    one_native: AMGPreconditioner, rhs: torch.Tensor
) -> None:
    """A W-cycle over the V-cycle's levels: neither the PCG export nor a direct apply takes it."""
    hierarchy = _hierarchy(one_native)
    assert _native_cycle(hierarchy).shape.gamma == VGamma()
    other = wcycle_amg(
        depth=capped_at(_N_LEVELS), theta=_THETA, smoother=GaussSeidelSmoother()
    )._cycle
    with pytest.raises(NativeLoopUnavailable) as raised:
        other.apply(hierarchy, rhs)
    assert raised.value.reason is RefusalReason.NO_EXPORT
    one_native._cycle = other
    assert _native_pcg.preconditioner_export(one_native) is RefusalReason.NO_EXPORT


@pytest.mark.usefixtures("forbid_native_apply")
class TestTorchCycleOperands:
    """Operands and hierarchies the extension does not take run the torch cycle."""

    def test_float32_hierarchy_does_not_export(
        self, matrix: torch.Tensor, rhs: torch.Tensor
    ) -> None:
        preconditioner = _gauss_seidel_amg(
            vcycle_amg, matrix.to(torch.float32), GaussSeidelSmoother
        )
        assert isinstance(_hierarchy(preconditioner).form, TorchCycle)
        preconditioner.apply(rhs.to(torch.float32))

    def test_float32_move_keeps_the_torch_cycle(
        self, one_native: AMGPreconditioner, rhs: torch.Tensor
    ) -> None:
        moved_hierarchy = moved_to(_hierarchy(one_native), torch.device("cpu"), torch.float64)
        assert isinstance(moved_hierarchy.form, Undecided)
        moved = one_native.to(torch.float32)
        assert isinstance(_hierarchy(moved).form, TorchCycle)
        moved.apply(rhs.to(torch.float32))


def _pcg_loop(
    preconditioner: MatrixSetupPreconditioner, matrix: torch.Tensor, rhs: torch.Tensor
) -> object:
    _, info = pcg(matrix, rhs, preconditioner=preconditioner, rtol=_SOLVE_RTOL, maxiter=_MAXITER)
    return info.execution.loop


def test_dtype_round_trip_compiles_the_cycle_again(
    one_native: AMGPreconditioner, matrix: torch.Tensor, rhs: torch.Tensor
) -> None:
    """``.double()`` of a float32-moved AMG lands back on the contract: native, no setup."""
    round_trip = one_native.to(torch.float32).double()
    assert _is_native(_hierarchy(round_trip))
    assert _pcg_loop(round_trip, matrix, rhs) == NativeLoop(NativeApply.CYCLE)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_device_round_trip_compiles_the_cycle_again(
    one_native: AMGPreconditioner, matrix: torch.Tensor, rhs: torch.Tensor
) -> None:
    on_gpu = one_native.to("cuda")
    assert isinstance(_hierarchy(on_gpu).form, TorchCycle)
    back = on_gpu.to("cpu")
    assert _is_native(_hierarchy(back))
    assert _pcg_loop(back, matrix, rhs) == NativeLoop(NativeApply.CYCLE)


def test_preconditioner_set_up_off_the_contract_names_the_cause(
    matrix: torch.Tensor, rhs: torch.Tensor
) -> None:
    single = _gauss_seidel_amg(vcycle_amg, matrix.to(torch.float32), GaussSeidelSmoother)
    with pytest.raises(NativeLoopUnavailable) as raised:
        pcg(matrix, rhs, preconditioner=single, rtol=_SOLVE_RTOL)
    assert raised.value.reason is RefusalReason.PRECONDITIONER_OFF_CONTRACT


def test_a_kept_torch_cycle_names_its_own_cause(
    one_torch: AMGPreconditioner, matrix: torch.Tensor, rhs: torch.Tensor
) -> None:
    """``keep_torch_cycle`` on the contract is a choice, not a set-up off the contract."""
    kept = one_torch
    with pytest.raises(NativeLoopUnavailable) as raised:
        pcg(matrix, rhs, preconditioner=kept, rtol=_SOLVE_RTOL)
    assert raised.value.reason is RefusalReason.TORCH_CYCLE_KEPT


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
    assert all(_is_native(h) for h in hierarchies)
    return preconditioner


@pytest.fixture
def torch_prebuilt(prebuilt: Prebuilt, matrix: torch.Tensor) -> MatrixSetupPreconditioner:
    unset = with_cycle_export(prebuilt(smoother=GaussSeidelSmoother()), keep_torch_cycle)
    preconditioner = unset.setup(matrix)
    assert all(isinstance(h.form, TorchCycle) for h in _prebuilt_hierarchies(preconditioner))
    return preconditioner


def test_prebuilt_apply_matches_the_torch_cycle(
    native_prebuilt: MatrixSetupPreconditioner,
    torch_prebuilt: MatrixSetupPreconditioner,
    rhs: torch.Tensor,
) -> None:
    assert _relative(native_prebuilt.apply(rhs), torch_prebuilt.apply(rhs)) <= _REL_TOL


@pytest.mark.parametrize("solve", [pcg, flexible_cg], ids=["pcg", "fcg"])
def test_prebuilt_solver_iterations_identical(
    native_prebuilt: MatrixSetupPreconditioner,
    torch_prebuilt: MatrixSetupPreconditioner,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    solve: Callable[..., tuple[torch.Tensor, SolverResult]],
) -> None:
    """Every prebuilt preset runs in the native PCG loop, BootCMatch's composite included."""
    assert isinstance(_native_pcg.preconditioner_export(native_prebuilt), native.PcgMultigrid)
    assert isinstance(_native_pcg.preconditioner_export(torch_prebuilt), RefusalReason)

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

    assert iterations(native_prebuilt, LoopPolicy.AUTO) == iterations(
        torch_prebuilt, LoopPolicy.TORCH
    )


def test_jacobi_prebuilt_apply_matches_the_torch_cycle(
    prebuilt: Prebuilt, matrix: torch.Tensor, rhs: torch.Tensor
) -> None:
    """The default weighted-Jacobi levels export too, BootCMatch's composite included."""
    native_jacobi = prebuilt().setup(matrix)
    assert all(_is_native(h) for h in _prebuilt_hierarchies(native_jacobi))
    torch_jacobi = with_cycle_export(prebuilt(), keep_torch_cycle).setup(matrix)
    assert _relative(native_jacobi.apply(rhs), torch_jacobi.apply(rhs)) <= _REL_TOL


def _round_trip[T: MatrixSetupPreconditioner](preconditioner: T) -> T:
    return pickle.loads(pickle.dumps(preconditioner))


def test_pickle_compiles_the_loaded_cycle_again(
    one_native: AMGPreconditioner, matrix: torch.Tensor, rhs: torch.Tensor
) -> None:
    """A load compiles the loaded levels, no setup: the same native cycle, bitwise."""
    loaded = _round_trip(one_native)

    assert _is_native(_hierarchy(loaded))
    assert torch.equal(loaded.apply(rhs), one_native.apply(rhs))
    assert _pcg_loop(loaded, matrix, rhs) == NativeLoop(NativeApply.CYCLE)


def test_prebuilt_dtype_round_trip_compiles_every_cycle_again(
    native_prebuilt: MatrixSetupPreconditioner, rhs: torch.Tensor
) -> None:
    """BootCMatch's composite included: each moved hierarchy compiles again, no setup."""
    assert isinstance(native_prebuilt, torch.nn.Module)
    round_trip = native_prebuilt.to(torch.float32).double()
    assert isinstance(round_trip, MatrixSetupPreconditioner)
    assert all(_is_native(h) for h in _prebuilt_hierarchies(round_trip))
    assert torch.isfinite(round_trip.apply(rhs)).all()
