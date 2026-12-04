"""Parity of the native deflated PCG loop with the torch loop (rounding class).

``deflated_pcg`` on a CPU float64 CSR matrix runs ``P A`` inside the extension's PCG loop
(``q = A d - A Z E^-1 Z^T (A d)``, then ``(d, q)``) instead of handing the torch loop a
Python callable. It must take exactly the torch loop's iteration count, agree with its
solution to ``rel <= 1e-10`` and with its residual history to ``1e-12`` normwise (the
tolerances of ``test_pcg_parity``), for each exportable preconditioner, for an exact
eigenvector basis and a POD basis, from a zero and from a given ``x_hat``. A dense matrix
keeps the torch loop.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

from torchalg import _native_pcg
from torchalg.deflation import Deflation
from torchalg.factories import deflated_pcg
from torchalg.models.result import SolverResult
from torchalg.preconditioners.base import Preconditioner
from torchalg.sparse.preconditioners.amg.smoothers import GaussSeidelSmoother
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.sparse.preconditioners.ic0 import IC0Preconditioner
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner
from torchalg.utils import native
from torchalg.utils.pod_basis import compute_pod_basis

_SOLVE_RTOL = 1e-8
_SOLUTION_REL_TOL = 1e-10
_HISTORY_REL_TOL = 1e-12
_MAXITER = 500
_MODES = 4
_SNAPSHOTS = 12
_THETA = 0.02
_AMG_LEVELS = 3

type Build = Callable[[torch.Tensor], Preconditioner | None]
type Solve = Callable[..., tuple[torch.Tensor, SolverResult]]

_PRECONDITIONERS: dict[str, Build] = {
    "identity": lambda _a: None,
    "jacobi": lambda a: JacobiPreconditioner().setup(a),
    "ic0": lambda a: IC0Preconditioner().setup(a),
    "amg_gs": lambda a: vcycle_amg(
        n_levels=_AMG_LEVELS, theta=_THETA, smoother=GaussSeidelSmoother()
    ).setup(a),
}


@pytest.fixture(params=list(_PRECONDITIONERS))
def build(request: pytest.FixtureRequest) -> Build:
    return _PRECONDITIONERS[request.param]


@pytest.fixture(params=["lap2d", "box3d"])
def dense(request: pytest.FixtureRequest) -> torch.Tensor:
    return request.getfixturevalue(f"{request.param}_dense")


@pytest.fixture
def matrix(dense: torch.Tensor) -> torch.Tensor:
    return dense.to_sparse_csr()


@pytest.fixture(params=["eigenvectors", "pod"])
def basis(request: pytest.FixtureRequest, dense: torch.Tensor) -> torch.Tensor:
    """``_MODES`` smallest eigenvectors, or a POD basis of seeded solution snapshots."""
    if request.param == "eigenvectors":
        return torch.linalg.eigh(dense).eigenvectors[:, :_MODES].contiguous()
    generator = torch.Generator().manual_seed(21)
    rhs = torch.rand(dense.shape[0], _SNAPSHOTS, generator=generator, dtype=torch.float64)
    snapshots = torch.linalg.solve(dense, rhs).mT.contiguous()  # (n_samples, n_dofs)
    return compute_pod_basis(snapshots, _MODES)


@pytest.fixture
def deflation(matrix: torch.Tensor, basis: torch.Tensor) -> Deflation:
    return Deflation.build(matrix, basis)


@pytest.fixture
def rhs(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(11)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)


@pytest.fixture(params=["zero", "given"])
def initial_guess(request: pytest.FixtureRequest, matrix: torch.Tensor) -> torch.Tensor | None:
    if request.param == "zero":
        return None
    generator = torch.Generator().manual_seed(12)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)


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
def torch_loop(monkeypatch: pytest.MonkeyPatch) -> Solve:
    """``deflated_pcg`` with the native loop unregistered: the torch reference."""

    def solve(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, SolverResult]:
        with monkeypatch.context() as patch:
            patch.setattr(_native_pcg, "NATIVE_PCG_BY_DEVICE", {})
            return deflated_pcg(*args, **kwargs)

    return solve


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


def _histories_close(got: tuple[float, ...] | None, want: tuple[float, ...] | None) -> bool:
    """Equal length, every entry within ``_HISTORY_REL_TOL`` of the history's largest value."""
    if got is None or want is None:
        return got is want
    scale = max(map(abs, want), default=0.0)
    return len(got) == len(want) and all(
        abs(g - w) <= _HISTORY_REL_TOL * scale for g, w in zip(got, want, strict=True)
    )


def test_native_deflated_loop_matches_torch(
    build: Build,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    initial_guess: torch.Tensor | None,
    deflation: Deflation,
    native_calls: list[int],
    torch_loop: Solve,
) -> None:
    preconditioner = build(matrix)
    kwargs: dict[str, Any] = {
        "deflation": deflation,
        "preconditioner": preconditioner,
        "rtol": _SOLVE_RTOL,
        "maxiter": _MAXITER,
    }
    want_x, want = torch_loop(matrix, rhs, initial_guess, **kwargs)
    got_x, got = deflated_pcg(matrix, rhs, initial_guess, **kwargs)
    assert native_calls == [1]
    assert got.converged and want.converged
    assert got.iterations == want.iterations
    assert _relative(got_x, want_x) <= _SOLUTION_REL_TOL
    assert _histories_close(got.residual_history_abs, want.residual_history_abs)
    assert _histories_close(got.energy_decrements, want.energy_decrements)


def test_dense_matrix_keeps_the_torch_loop(
    dense: torch.Tensor, rhs: torch.Tensor, native_calls: list[int]
) -> None:
    deflation = Deflation.build(dense, torch.linalg.eigh(dense).eigenvectors[:, :_MODES])
    _, result = deflated_pcg(dense, rhs, deflation=deflation, rtol=_SOLVE_RTOL, maxiter=_MAXITER)
    assert result.converged
    assert native_calls == []
