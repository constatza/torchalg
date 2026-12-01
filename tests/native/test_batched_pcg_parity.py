"""Parity and dispatch of the native batched PCG loop (``BatchedPCGSolver`` on the CPU).

A float64 CSR solve or trace whose preconditioner is an IC(0), ILU(0) or
incomplete-Cholesky triangular pair or a Gauss-Seidel AMG cycle runs ``native.pcg_block``.
Column ``j`` must equal the native single-column loop on ``B[:, j]`` bitwise, and every
traced iterate must agree with the torch batched loop to ``rel <= 1e-10`` normwise
(residuals relative to ``||B||``). The identity and sparse Jacobi export to the
single-column loop but keep the torch batched loop, as does anything else.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NoReturn

import pytest
import torch

from torchalg import BatchedPCGSolver, _native_pcg
from torchalg.preconditioners.base import Identity, Preconditioner
from torchalg.preconditioners.implementations.callable import CallablePreconditioner
from torchalg.sparse.preconditioners.amg.smoothers import GaussSeidelSmoother
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.sparse.preconditioners.ic0 import IC0Preconditioner, sparse_ic0
from torchalg.sparse.preconditioners.icholesky import ICholeskyPreconditioner
from torchalg.sparse.preconditioners.ilu import ILUPreconditioner
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner
from torchalg.utils import native

_ITERATIONS = 12
_COLUMNS = 5
_ITERATE_REL_TOL = 1e-10

type Build = Callable[[torch.Tensor], Preconditioner]

_TORCH_LOOP_PRECONDITIONERS: dict[str, Build] = {
    "identity": lambda _a: Identity(),
    "jacobi": lambda a: JacobiPreconditioner().setup(a),
}

_PRECONDITIONERS: dict[str, Build] = {
    "ic0": lambda a: IC0Preconditioner().setup(a),
    "ilu": lambda a: ILUPreconditioner().setup(a),
    "icholesky": lambda a: ICholeskyPreconditioner().setup(sparse_ic0(a)),
    "amg_gs": lambda a: vcycle_amg(n_levels=3, theta=0.02, smoother=GaussSeidelSmoother()).setup(a),
}


@pytest.fixture(params=list(_PRECONDITIONERS))
def preconditioner(request: pytest.FixtureRequest, grid_csr: torch.Tensor) -> Preconditioner:
    return _PRECONDITIONERS[request.param](grid_csr)


@pytest.fixture(params=list(_TORCH_LOOP_PRECONDITIONERS))
def torch_loop_preconditioner(
    request: pytest.FixtureRequest, grid_csr: torch.Tensor
) -> Preconditioner:
    return _TORCH_LOOP_PRECONDITIONERS[request.param](grid_csr)


@pytest.fixture
def block(grid_csr: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(11)
    return torch.rand(grid_csr.shape[0], _COLUMNS, generator=generator, dtype=torch.float64)


@pytest.fixture
def torch_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_native_pcg, "NATIVE_BATCHED_PCG_BY_DEVICE", {})


@pytest.fixture
def forbid_native_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object) -> NoReturn:
        raise AssertionError("the native batched loop must not run here")

    monkeypatch.setattr(native, "pcg_block", refuse)
    loop = _native_pcg.NativeBatchedPcg(solve=refuse, trace=refuse)
    monkeypatch.setattr(_native_pcg, "NATIVE_BATCHED_PCG_BY_DEVICE", {"cpu": loop})


def test_columns_equal_the_native_single_column_loop_bitwise(
    grid_csr: torch.Tensor, block: torch.Tensor, preconditioner: Preconditioner
) -> None:
    plan = _native_pcg.batched_pcg_plan(matrix=grid_csr, b=block, preconditioner=preconditioner)
    assert plan is not None
    x = BatchedPCGSolver(preconditioner).solve(grid_csr, block, iterations=_ITERATIONS)
    for j in range(_COLUMNS):
        column = block[:, j].contiguous()
        # rtol = atol = 0 never stops a run whose residual stays non-zero.
        run = native.pcg(plan.matrix, column, None, plan.preconditioner, 1.0, 0.0, 0.0, _ITERATIONS)
        assert run.iterations == _ITERATIONS
        assert torch.equal(x[:, j], run.x)


def _relative(got: torch.Tensor, want: torch.Tensor, scale: torch.Tensor) -> float:
    return float((got - want).norm() / scale.norm())


def test_trace_matches_the_torch_loop_per_iterate(
    grid_csr: torch.Tensor,
    block: torch.Tensor,
    preconditioner: Preconditioner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solver = BatchedPCGSolver(preconditioner)
    got = solver.trace(grid_csr, block, iterations=_ITERATIONS)
    with monkeypatch.context() as patch:
        patch.setattr(_native_pcg, "NATIVE_BATCHED_PCG_BY_DEVICE", {})
        want = solver.trace(grid_csr, block, iterations=_ITERATIONS)
    assert got.residuals.shape == want.residuals.shape == (_ITERATIONS + 1, *block.shape)
    assert torch.equal(got.residuals[0], block)
    assert torch.equal(got.iterates[0], torch.zeros_like(block))
    # Residuals against ||B||: a residual that converged to rounding has no relative digits.
    for step in range(1, _ITERATIONS + 1):
        assert _relative(got.residuals[step], want.residuals[step], block) <= _ITERATE_REL_TOL
        iterate = want.iterates[step]
        assert _relative(got.iterates[step], iterate, iterate) <= _ITERATE_REL_TOL


def test_solve_is_the_last_traced_iterate(
    grid_csr: torch.Tensor, block: torch.Tensor, preconditioner: Preconditioner
) -> None:
    solver = BatchedPCGSolver(preconditioner)
    trace = solver.trace(grid_csr, block, iterations=_ITERATIONS)
    assert torch.equal(solver.solve(grid_csr, block, iterations=_ITERATIONS), trace.iterates[-1])


@pytest.mark.usefixtures("forbid_native_loop")
class TestTorchLoopOperands:
    """Operands and preconditioners the extension does not take run the torch loop."""

    def test_dense_matrix(self, grid_csr: torch.Tensor, block: torch.Tensor) -> None:
        BatchedPCGSolver().solve(grid_csr.to_dense(), block, iterations=2)

    def test_callable_operator(self, grid_csr: torch.Tensor, block: torch.Tensor) -> None:
        BatchedPCGSolver().solve(lambda v: grid_csr @ v, block, iterations=2)

    def test_float32(self, grid_csr: torch.Tensor, block: torch.Tensor) -> None:
        BatchedPCGSolver().solve(grid_csr.to(torch.float32), block.float(), iterations=2)

    def test_identity_and_jacobi(
        self, grid_csr: torch.Tensor, block: torch.Tensor, torch_loop_preconditioner: Preconditioner
    ) -> None:
        assert _native_pcg.preconditioner_export(torch_loop_preconditioner) is not None
        plan = _native_pcg.batched_pcg_plan(
            matrix=grid_csr, b=block, preconditioner=torch_loop_preconditioner
        )
        assert plan is None
        BatchedPCGSolver(torch_loop_preconditioner).solve(grid_csr, block, iterations=2)

    def test_preconditioner_without_an_export(
        self, grid_csr: torch.Tensor, block: torch.Tensor
    ) -> None:
        BatchedPCGSolver(CallablePreconditioner(lambda r: r)).solve(grid_csr, block, iterations=2)


@pytest.mark.usefixtures("torch_loop")
def test_unregistered_device_keeps_the_torch_loop(
    grid_csr: torch.Tensor, block: torch.Tensor, preconditioner: Preconditioner
) -> None:
    plan = _native_pcg.batched_pcg_plan(matrix=grid_csr, b=block, preconditioner=preconditioner)
    assert plan is None
