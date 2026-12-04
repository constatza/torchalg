"""Tests for automatic device placement in ``IterativeSolverBase.solve()``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from torchalg.conjugate_gradient import PCGSolver
from torchalg.preconditioners.implementations.jacobi import JacobiPreconditioner
from torchalg.strategies.convergence import CombinedToleranceCriterion

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from tests.conftest import ToTorch

# (rtol, atol) for float32 solves: loose enough for its headroom.
_FLOAT32_TOLERANCES: tuple[float, float] = (1e-4, 1e-6)


def test_solve_moves_module_preconditioner_to_resolved_device(
    tridiagonal_system_known_solution_torch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """A ``nn.Module``-based preconditioner built on CPU ends up on the resolved device.

    Exercises the exact hazard the design guards against: without moving the
    preconditioner alongside the system, a CPU-built ``JacobiPreconditioner``
    would crash inside ``apply()`` the moment the residual moved to a
    different device.
    """
    matrix, rhs, _ = tridiagonal_system_known_solution_torch
    preconditioner = JacobiPreconditioner().setup(matrix)
    solver = PCGSolver(
        preconditioner=preconditioner,
        convergence_criterion=CombinedToleranceCriterion(rtol=1e-10, atol=1e-14),
    )

    solver.solve(matrix, rhs, maxiter=100)

    assert preconditioner.inv_diag.device == torch.device("cpu")


def test_place_on_device_failure_leaves_preconditioner_untouched(
    tridiagonal_system_known_solution_torch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed move of ``b`` must not have already mutated the preconditioner.

    Simulates the CUDA-OOM scenario: ``A`` is moved successfully but ``b``'s
    move fails. Per the ordering rationale in ``_place_on_device``, the
    preconditioner (moved last, in place) must be untouched so the caller
    can safely retry.
    """
    matrix, rhs, _ = tridiagonal_system_known_solution_torch
    preconditioner = JacobiPreconditioner().setup(matrix)
    solver = PCGSolver(preconditioner=preconditioner)
    original_inv_diag = preconditioner.inv_diag

    real_to = torch.Tensor.to

    def _failing_to(self: torch.Tensor, device: torch.device) -> torch.Tensor:
        if self is rhs:
            raise RuntimeError("simulated device-move failure")
        return real_to(self, device)

    monkeypatch.setattr(torch.Tensor, "to", _failing_to)

    with pytest.raises(RuntimeError, match="simulated device-move failure"):
        solver.solve(matrix, rhs, maxiter=100)

    assert preconditioner.inv_diag is original_inv_diag


def test_solve_leaves_matvec_callable_device_untouched(
    diagonal_system_known_solution_torch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """A matvec callable for ``A`` is never touched by device placement.

    Only a plain tensor ``A`` is moved; an opaque callable's captured
    tensors remain the caller's responsibility, matching torchalg's
    "device follows the caller" convention for anything it doesn't own.
    """
    matrix, rhs, x_exact = diagonal_system_known_solution_torch

    def matvec(vector: torch.Tensor) -> torch.Tensor:
        assert vector.device == rhs.device
        return matrix @ vector

    solver = PCGSolver(convergence_criterion=CombinedToleranceCriterion(rtol=1e-10, atol=1e-14))
    solution, result = solver.solve(matvec, rhs, maxiter=100)

    assert result.converged is True
    assert torch.allclose(solution, x_exact.to(solution.device), rtol=1e-8, atol=1e-10)


def test_solve_preserves_input_dtype(
    tridiagonal_spd_small: NDArray,
    rhs_ones_small: NDArray,
    to_torch: ToTorch,
) -> None:
    """Device placement in solve() never coerces a float32 system to another dtype."""
    matrix = to_torch(tridiagonal_spd_small, dtype=torch.float32)
    rhs = to_torch(rhs_ones_small, dtype=torch.float32)
    rtol, atol = _FLOAT32_TOLERANCES
    solver = PCGSolver(convergence_criterion=CombinedToleranceCriterion(rtol=rtol, atol=atol))

    solution, _ = solver.solve(matrix, rhs, maxiter=200)

    assert solution.dtype == torch.float32


def test_solve_preserves_preconditioner_buffer_dtype(
    tridiagonal_spd_small: NDArray,
    rhs_ones_small: NDArray,
    to_torch: ToTorch,
) -> None:
    """Moving an nn.Module preconditioner during placement never coerces its float32 buffer."""
    matrix = to_torch(tridiagonal_spd_small, dtype=torch.float32)
    rhs = to_torch(rhs_ones_small, dtype=torch.float32)
    preconditioner = JacobiPreconditioner().setup(matrix)
    rtol, atol = _FLOAT32_TOLERANCES
    solver = PCGSolver(
        preconditioner=preconditioner,
        convergence_criterion=CombinedToleranceCriterion(rtol=rtol, atol=atol),
    )

    solver.solve(matrix, rhs, maxiter=200)

    assert preconditioner.inv_diag.dtype == torch.float32


@pytest.fixture
def cuda_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend no CUDA device is visible, so the cost policy alone would pick the CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def meta_system(
    tridiagonal_system_known_solution_torch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The small system on the ``meta`` device, standing in for an accelerator.

    A copy out of ``meta`` raises, so any move to the CPU fails loudly.
    """
    matrix, rhs, _ = tridiagonal_system_known_solution_torch
    return matrix.to("meta"), rhs.to("meta")


@pytest.mark.usefixtures("cuda_absent")
def test_operands_already_on_an_accelerator_stay_there(
    meta_system: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """With no explicit device, a non-CPU system matrix keeps its device.

    The cost policy would choose the CPU for this small dense system; it decides
    only for CPU-resident input, so no per-solve device-to-host copy happens.
    """
    matrix, rhs = meta_system
    solver = PCGSolver()

    placed_matrix, placed_rhs, placed_guess = solver._place_on_device(
        matrix, rhs, torch.zeros_like(rhs), placement=solver._decide_placement(matrix, rhs, None)
    )

    assert isinstance(placed_matrix, torch.Tensor)
    assert placed_matrix.device == matrix.device
    assert placed_rhs.device == matrix.device
    assert placed_guess is not None
    assert placed_guess.device == matrix.device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_solve_runs_on_cuda_when_available(
    tridiagonal_system_known_solution_torch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """End-to-end: CPU-constructed tensors actually execute and solve on CUDA."""
    matrix, rhs, _ = tridiagonal_system_known_solution_torch
    solver = PCGSolver(convergence_criterion=CombinedToleranceCriterion(rtol=1e-10, atol=1e-14))

    solution, result = solver.solve(matrix, rhs, maxiter=100)

    assert solution.device.type == "cuda"
    assert result.converged is True
