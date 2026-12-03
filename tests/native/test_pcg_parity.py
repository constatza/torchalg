"""Parity and dispatch of the native PCG loop (A4, rounding class; iteration-count gate).

A CPU float64 CSR solve whose preconditioner exports to the extension (identity, sparse
Jacobi, and the IC(0), ILU(0) and incomplete-Cholesky triangular pairs) runs the whole
PCG loop in one extension call, also when it tracks ``x_exact``. It must take exactly the
torch loop's iteration count and agree with its solution to ``rel <= 1e-10``, with the same
residual, energy and ``x_exact`` error histories to rounding. Everything else keeps the
torch loop: FULL tracing, float32, autograd, other devices, preconditioners without an
export, FCG and reorthogonalized PCG. A loop that meets a non-finite value reruns in torch.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import replace
from typing import Any

import pytest
import torch

from torchalg import LoopPolicy, NativeLoopUnavailable, _native_pcg, flexible_cg, pcg
from torchalg.models.execution import TorchReason
from torchalg.models.result import SolverResult
from torchalg.preconditioners.base import Identity, Preconditioner
from torchalg.sparse.preconditioners.amg import _native_cycle as native_cycle_module
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.sparse.preconditioners.ic0 import IC0Preconditioner, sparse_ic0
from torchalg.sparse.preconditioners.icholesky import ICholeskyPreconditioner
from torchalg.sparse.preconditioners.ilu import ILUPreconditioner
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner
from torchalg.utils import native

_SOLVE_RTOL = 1e-8
_SOLUTION_REL_TOL = 1e-10
_HISTORY_REL_TOL = 1e-12
_MAXITER = 2000
_SHORT_MAXITER = 5
_THETA = 0.02

type Build = Callable[[torch.Tensor], Preconditioner | None]

_PRECONDITIONERS: dict[str, Build] = {
    "identity": lambda _a: None,
    "jacobi": lambda a: JacobiPreconditioner().setup(a),
    "ic0": lambda a: IC0Preconditioner().setup(a),
    "ilu": lambda a: ILUPreconditioner().setup(a),
    "icholesky": lambda a: ICholeskyPreconditioner().setup(sparse_ic0(a)),
}


@pytest.fixture(params=list(_PRECONDITIONERS))
def build(request: pytest.FixtureRequest) -> Build:
    return _PRECONDITIONERS[request.param]


@pytest.fixture
def matrix(grid_csr: torch.Tensor) -> torch.Tensor:
    return grid_csr


@pytest.fixture
def rhs(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(11)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)


@pytest.fixture
def uncompiled_amg(matrix: torch.Tensor, monkeypatch: pytest.MonkeyPatch) -> Preconditioner:
    """An AMG preconditioner set up with no whole-cycle export: it has no native form."""
    with monkeypatch.context() as patch:
        patch.setattr(native_cycle_module, "CYCLE_EXPORT_BY_DEVICE", {})
        return vcycle_amg(n_levels=2, theta=_THETA).setup(matrix)


@pytest.fixture
def initial_guess(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(12)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)


@pytest.fixture
def exact(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(13)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64) - 0.5


@pytest.fixture
def native_calls(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Counts extension loops; the real loop still runs."""
    calls: list[int] = []
    real = native.pcg

    def counting(*args: Any, **kwargs: Any) -> native.PcgRun:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(native, "pcg", counting)
    return calls


@pytest.fixture
def torch_loop() -> Callable[..., tuple[torch.Tensor, SolverResult]]:
    """``pcg`` forced onto the torch loop: the reference."""

    def solve(
        *args: Any, loop: LoopPolicy = LoopPolicy.TORCH, **kwargs: Any
    ) -> tuple[torch.Tensor, SolverResult]:
        return pcg(*args, loop=loop, **kwargs)

    return solve


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


def _histories_close(got: tuple[float, ...] | None, want: tuple[float, ...] | None) -> bool:
    """Equal length, every entry within ``_HISTORY_REL_TOL`` of the history's largest value.

    Normwise, not entrywise: the loops differ in summation order, so their iterates drift
    apart by rounding of the early, large values; late residuals and the ``x_exact``
    error (which subtracts the iterate from ``x_exact``) are many orders smaller and carry
    that drift at a large relative size (the torch loop alone moves its late errors by
    ~4e-11 relative between 1 and 6 threads).
    """
    if got is None or want is None:
        return got is want
    scale = max(map(abs, want), default=0.0)
    return len(got) == len(want) and all(
        abs(g - w) <= _HISTORY_REL_TOL * scale for g, w in zip(got, want, strict=True)
    )


def test_native_loop_matches_torch(
    build: Build,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    native_calls: list[int],
    torch_loop: Callable[..., tuple[torch.Tensor, SolverResult]],
) -> None:
    preconditioner = build(matrix)
    want_x, want = torch_loop(
        matrix, rhs, preconditioner=preconditioner, rtol=_SOLVE_RTOL, maxiter=_MAXITER
    )
    got_x, got = pcg(matrix, rhs, preconditioner=preconditioner, rtol=_SOLVE_RTOL, maxiter=_MAXITER)
    assert native_calls == [1]
    assert got.converged and want.converged
    assert got.iterations == want.iterations
    assert _relative(got_x, want_x) <= _SOLUTION_REL_TOL
    assert _histories_close(got.residual_history_abs, want.residual_history_abs)
    assert _histories_close(got.energy_decrements, want.energy_decrements)
    assert (got.info, got.stopping_criterion) == (want.info, want.stopping_criterion)


@pytest.fixture(params=["jacobi", "ic0", "ilu", "icholesky"])
def float32_build(request: pytest.FixtureRequest) -> Build:
    """Builds a preconditioner on a float32 matrix; each call is a fresh, equal one."""
    builders: dict[str, Build] = {
        "jacobi": lambda a: JacobiPreconditioner().setup(a),
        "ic0": lambda a: IC0Preconditioner().setup(a),
        "ilu": lambda a: ILUPreconditioner().setup(a),
        "icholesky": lambda a: ICholeskyPreconditioner().setup(sparse_ic0(a)),
    }
    return builders[request.param]


def test_float32_preconditioner_runs_native_in_a_float64_solve(
    float32_build: Build,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    native_calls: list[int],
    torch_loop: Callable[..., tuple[torch.Tensor, SolverResult]],
) -> None:
    """The export widens the float32 factor exactly; only the arithmetic differs by rounding.

    The torch loop cannot apply a float32 triangular solve to a float64 residual, so its
    oracle is the same preconditioner moved to float64, which holds the same values.
    """
    single = matrix.to(torch.float32)
    narrow = float32_build(single)
    wide = float32_build(single)
    assert isinstance(wide, torch.nn.Module)
    wide = wide.to(torch.float64)
    want_x, want = torch_loop(matrix, rhs, preconditioner=wide, rtol=_SOLVE_RTOL, maxiter=_MAXITER)
    got_x, got = pcg(matrix, rhs, preconditioner=narrow, rtol=_SOLVE_RTOL, maxiter=_MAXITER)
    assert native_calls == [1]
    assert got.converged and want.converged
    assert got.iterations == want.iterations
    assert _relative(got_x, want_x) <= _SOLUTION_REL_TOL


_PARALLEL_ITERATIONS = 50


def test_native_loop_is_bitwise_equal_across_thread_counts(
    lap2d_10k_csr: torch.Tensor,
    native_calls: list[int],
    with_threads: Callable[[int], AbstractContextManager[None]],
) -> None:
    """n = 10 000 splits its rows and dots across threads; the result must not move."""
    matrix = lap2d_10k_csr.to_sparse_csr()
    rhs = torch.linspace(-1.0, 1.0, matrix.shape[0], dtype=torch.float64)
    jacobi = JacobiPreconditioner().setup(matrix)
    runs = []
    for count in (1, 4):
        with with_threads(count):
            runs.append(
                pcg(matrix, rhs, preconditioner=jacobi, rtol=0.0, maxiter=_PARALLEL_ITERATIONS)
            )
    (x_one, one), (x_four, four) = runs
    assert native_calls == [1, 1]
    assert torch.equal(x_one, x_four)
    assert one.residual_history_abs == four.residual_history_abs


def test_native_loop_with_initial_guess(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    initial_guess: torch.Tensor,
    native_calls: list[int],
    torch_loop: Callable[..., tuple[torch.Tensor, SolverResult]],
) -> None:
    preconditioner = JacobiPreconditioner().setup(matrix)
    want_x, want = torch_loop(
        matrix, rhs, initial_guess, preconditioner=preconditioner, rtol=_SOLVE_RTOL
    )
    got_x, got = pcg(matrix, rhs, initial_guess, preconditioner=preconditioner, rtol=_SOLVE_RTOL)
    assert native_calls == [1]
    assert got.iterations == want.iterations
    assert _relative(got_x, want_x) <= _SOLUTION_REL_TOL


def test_native_loop_stops_at_maxiter(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    native_calls: list[int],
    torch_loop: Callable[..., tuple[torch.Tensor, SolverResult]],
) -> None:
    want_x, want = torch_loop(matrix, rhs, rtol=_SOLVE_RTOL, maxiter=_SHORT_MAXITER)
    got_x, got = pcg(matrix, rhs, rtol=_SOLVE_RTOL, maxiter=_SHORT_MAXITER)
    assert native_calls == [1]
    assert not got.converged
    assert (got.iterations, got.info, got.stopping_criterion) == (
        want.iterations,
        want.info,
        want.stopping_criterion,
    )
    assert _relative(got_x, want_x) <= _SOLUTION_REL_TOL


def test_disabled_trace_takes_the_native_loop(
    matrix: torch.Tensor, rhs: torch.Tensor, native_calls: list[int]
) -> None:
    _, info = pcg(matrix, rhs, rtol=_SOLVE_RTOL, trace_mode="disabled")
    assert native_calls == [1]
    assert info.converged
    assert info.residual_history_abs is None


def test_native_loop_tracks_x_exact(
    build: Build,
    matrix: torch.Tensor,
    exact: torch.Tensor,
    native_calls: list[int],
    torch_loop: Callable[..., tuple[torch.Tensor, SolverResult]],
) -> None:
    preconditioner = build(matrix)
    rhs = matrix @ exact
    options: dict[str, Any] = {
        "preconditioner": preconditioner,
        "rtol": _SOLVE_RTOL,
        "maxiter": _MAXITER,
        "x_exact": exact,
    }
    want_x, want = torch_loop(matrix, rhs, **options)
    got_x, got = pcg(matrix, rhs, **options)
    assert native_calls == [1]
    assert got.iterations == want.iterations
    assert _relative(got_x, want_x) <= _SOLUTION_REL_TOL
    assert got.error_history_a_norm is not None
    assert len(got.error_history_a_norm) == got.iterations + 1
    assert _histories_close(got.error_history_a_norm, want.error_history_a_norm)
    assert _histories_close(got.residual_history_abs, want.residual_history_abs)


def test_tracking_x_exact_leaves_the_native_solve_bitwise_unchanged(
    matrix: torch.Tensor, exact: torch.Tensor, native_calls: list[int]
) -> None:
    """An untimed solve that tracks ``x_exact`` reproduces the timed solve's iterates."""
    preconditioner = JacobiPreconditioner().setup(matrix)
    rhs = matrix @ exact
    plain_x, plain = pcg(matrix, rhs, preconditioner=preconditioner, rtol=_SOLVE_RTOL)
    tracked_x, tracked = pcg(
        matrix, rhs, preconditioner=preconditioner, rtol=_SOLVE_RTOL, x_exact=exact
    )
    assert native_calls == [1, 1]
    assert torch.equal(plain_x, tracked_x)
    assert plain.residual_history_abs == tracked.residual_history_abs
    assert plain.error_history_a_norm is None


def _marked(**changes: Any) -> Callable[..., native.PcgRun]:
    """``native.pcg`` with ``changes`` applied to its run."""
    real = native.pcg

    def run(*args: Any, **kwargs: Any) -> native.PcgRun:
        return replace(real(*args, **kwargs), **changes)

    return run


def test_non_finite_error_norm_is_refused(
    matrix: torch.Tensor,
    exact: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-finite ``(x_exact - x, r)`` is a refusal on the contract, not a torch rerun."""
    rhs = matrix @ exact
    monkeypatch.setattr(native, "pcg", _marked(error_norms=torch.tensor([torch.inf])))
    with pytest.raises(NativeLoopUnavailable) as raised:
        pcg(matrix, rhs, rtol=_SOLVE_RTOL, x_exact=exact)
    assert raised.value.reason is TorchReason.NATIVE_NON_FINITE


def test_non_finite_loop_is_refused(
    matrix: torch.Tensor, rhs: torch.Tensor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(native, "pcg", _marked(status=native.PcgStatus.NON_FINITE))
    with pytest.raises(NativeLoopUnavailable) as raised:
        pcg(matrix, rhs, rtol=_SOLVE_RTOL)
    assert raised.value.reason is TorchReason.NATIVE_NON_FINITE


@pytest.fixture
def forbid_native(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> native.PcgRun:
        raise AssertionError("the native PCG loop must not run here")

    monkeypatch.setattr(native, "pcg", refuse)


@pytest.mark.usefixtures("forbid_native")
class TestTorchLoopFallbacks:
    """Solves the extension does not take run the torch loop."""

    def test_full_trace(self, matrix: torch.Tensor, rhs: torch.Tensor) -> None:
        assert pcg(matrix, rhs, rtol=_SOLVE_RTOL, trace_mode="full", loop=LoopPolicy.TORCH)[
            1
        ].converged

    def test_float32_x_exact(self, matrix: torch.Tensor, exact: torch.Tensor) -> None:
        _, info = pcg(matrix, matrix @ exact, rtol=_SOLVE_RTOL, x_exact=exact.float())
        assert info.converged
        assert info.error_history_a_norm is not None

    def test_float32(self, matrix: torch.Tensor, rhs: torch.Tensor) -> None:
        single = matrix.to(torch.float32)
        assert pcg(single, rhs.to(torch.float32), rtol=1e-5)[1].converged

    def test_autograd(self, matrix: torch.Tensor, rhs: torch.Tensor) -> None:
        tracked = rhs.clone().requires_grad_(True)
        solution, _ = pcg(matrix, tracked, rtol=_SOLVE_RTOL, differentiable=True)
        assert solution.requires_grad

    def test_preconditioner_without_export_is_refused(
        self, matrix: torch.Tensor, rhs: torch.Tensor, uncompiled_amg: Preconditioner
    ) -> None:
        with pytest.raises(NativeLoopUnavailable) as raised:
            pcg(matrix, rhs, preconditioner=uncompiled_amg, rtol=_SOLVE_RTOL)
        assert raised.value.reason is TorchReason.NO_EXPORT

    def test_preconditioner_without_export_runs_torch_when_forced(
        self, matrix: torch.Tensor, rhs: torch.Tensor, uncompiled_amg: Preconditioner
    ) -> None:
        forced = pcg(
            matrix, rhs, preconditioner=uncompiled_amg, rtol=_SOLVE_RTOL, loop=LoopPolicy.TORCH
        )
        assert forced[1].converged

    def test_callable_preconditioner(self, matrix: torch.Tensor, rhs: torch.Tensor) -> None:
        forced = pcg(
            matrix, rhs, preconditioner=lambda r: r.clone(), rtol=_SOLVE_RTOL, loop=LoopPolicy.TORCH
        )
        assert forced[1].converged

    def test_dense_matrix(self, matrix: torch.Tensor, rhs: torch.Tensor) -> None:
        assert pcg(matrix.to_dense(), rhs, rtol=_SOLVE_RTOL)[1].converged

    def test_flexible_cg(self, matrix: torch.Tensor, rhs: torch.Tensor) -> None:
        assert flexible_cg(matrix, rhs, rtol=_SOLVE_RTOL, m_max=2, loop=LoopPolicy.TORCH)[
            1
        ].converged

    def test_reorthogonalized_pcg(self, matrix: torch.Tensor, rhs: torch.Tensor) -> None:
        assert pcg(matrix, rhs, rtol=_SOLVE_RTOL, m_max=2, loop=LoopPolicy.TORCH)[1].converged

    def test_float32_preconditioner(self, matrix: torch.Tensor, rhs: torch.Tensor) -> None:
        jacobi = JacobiPreconditioner().setup(matrix.to(torch.float32))
        # A float32 preconditioner is not on the native contract for a float64 solve.
        assert pcg(matrix, rhs, preconditioner=jacobi, rtol=1e-5, loop=LoopPolicy.TORCH)[
            1
        ].converged

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    def test_cuda(self, matrix: torch.Tensor, rhs: torch.Tensor) -> None:
        cuda = torch.device("cuda")
        assert pcg(matrix, rhs, rtol=_SOLVE_RTOL, device=cuda)[1].converged


def test_plan_is_none_for_unsupported_preconditioner(uncompiled_amg: Preconditioner) -> None:
    assert _native_pcg.preconditioner_export(uncompiled_amg) is None


def test_plan_exports_jacobi_and_pairs(matrix: torch.Tensor) -> None:
    assert isinstance(_native_pcg.preconditioner_export(Identity()), native.PcgIdentity)
    jacobi = JacobiPreconditioner().setup(matrix)
    assert isinstance(_native_pcg.preconditioner_export(jacobi), native.PcgJacobi)
    ic0 = IC0Preconditioner().setup(matrix)
    assert isinstance(_native_pcg.preconditioner_export(ic0), native.PcgTriangularPair)
