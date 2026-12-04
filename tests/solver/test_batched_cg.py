"""Batched PCG: each column follows the single-RHS PCG recurrence on its own right-hand side."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg import BatchedPCGSolver, LoopPolicy, pcg
from torchalg.monitoring import TraceMode
from torchalg.preconditioners.base import Linearity, Preconditioner
from torchalg.preconditioners.implementations.callable import CallablePreconditioner

Operator = torch.Tensor | Callable[[torch.Tensor], torch.Tensor]

# Column dots (vecdot) and the SpMM may sum in another order than torch.dot and the
# SpMV, so columns agree with single-RHS PCG to rounding, not bitwise.
ROUNDING_RTOL = 1e-10
ROUNDING_ATOL = 1e-12


@pytest.mark.parametrize(
    ("batched_operator", "batched_preconditioner"),
    [("dense", "identity"), ("csr", "jacobi"), ("callable", "identity")],
    indirect=True,
)
def test_trace_columns_match_single_rhs_pcg(
    batched_operator: Operator,
    batched_rhs: torch.Tensor,
    batched_preconditioner: Preconditioner | None,
    batched_iterations: int,
) -> None:
    trace = BatchedPCGSolver(batched_preconditioner).trace(
        batched_operator, batched_rhs, iterations=batched_iterations, loop=LoopPolicy.TORCH
    )

    for j in range(batched_rhs.shape[1]):
        x, info = pcg(
            batched_operator,
            batched_rhs[:, j],
            preconditioner=batched_preconditioner,
            maxiter=batched_iterations,
            rtol=0.0,
            atol=0.0,
            trace_mode=TraceMode.MINIMAL,
            device=torch.device("cpu"),
            # The torch loop is the oracle here.
            loop=LoopPolicy.TORCH,
        )
        assert info.iterations == batched_iterations
        torch.testing.assert_close(
            trace.residuals[:, :, j].norm(dim=1),
            torch.tensor(info.residual_history_abs, dtype=trace.residuals.dtype),
            rtol=ROUNDING_RTOL,
            atol=ROUNDING_ATOL,
        )
        torch.testing.assert_close(
            trace.iterates[-1, :, j], x, rtol=ROUNDING_RTOL, atol=ROUNDING_ATOL
        )


def test_trace_shape_and_initial_row(
    batched_spd_matrix: torch.Tensor, batched_rhs: torch.Tensor, batched_iterations: int
) -> None:
    trace = BatchedPCGSolver().trace(batched_spd_matrix, batched_rhs, iterations=batched_iterations)

    expected = (batched_iterations + 1, *batched_rhs.shape)
    assert trace.residuals.shape == expected
    assert trace.iterates.shape == expected
    assert torch.equal(trace.residuals[0], batched_rhs)
    assert torch.equal(trace.iterates[0], torch.zeros_like(batched_rhs))


def test_csr_matches_dense(
    batched_spd_matrix: torch.Tensor,
    batched_rhs: torch.Tensor,
    batched_preconditioner: Preconditioner | None,
    batched_iterations: int,
) -> None:
    solver = BatchedPCGSolver(batched_preconditioner)
    # The dense-built preconditioner has no native form; both runs are the torch loop.
    dense = solver.trace(
        batched_spd_matrix, batched_rhs, iterations=batched_iterations, loop=LoopPolicy.TORCH
    )
    sparse = solver.trace(
        batched_spd_matrix.to_sparse_csr(),
        batched_rhs,
        iterations=batched_iterations,
        loop=LoopPolicy.TORCH,
    )

    torch.testing.assert_close(
        sparse.residuals, dense.residuals, rtol=ROUNDING_RTOL, atol=ROUNDING_ATOL
    )
    torch.testing.assert_close(
        sparse.iterates, dense.iterates, rtol=ROUNDING_RTOL, atol=ROUNDING_ATOL
    )


@pytest.mark.parametrize(
    ("batched_operator", "batched_preconditioner"), [("csr", "jacobi")], indirect=True
)
def test_solve_is_last_traced_iterate(
    batched_operator: Operator,
    batched_rhs: torch.Tensor,
    batched_preconditioner: Preconditioner | None,
    batched_iterations: int,
) -> None:
    solver = BatchedPCGSolver(batched_preconditioner)

    # A dense-built preconditioner has no native form on a CSR operator: pin the torch loop.
    loop = LoopPolicy.TORCH
    solution = solver.solve(batched_operator, batched_rhs, iterations=batched_iterations, loop=loop)
    trace = solver.trace(batched_operator, batched_rhs, iterations=batched_iterations, loop=loop)

    assert torch.equal(solution, trace.iterates[-1])


def test_columns_are_independent(
    batched_spd_matrix: torch.Tensor, batched_rhs: torch.Tensor, batched_iterations: int
) -> None:
    solver = BatchedPCGSolver()
    block = solver.solve(batched_spd_matrix, batched_rhs, iterations=batched_iterations)
    one_at_a_time = torch.cat(
        [
            solver.solve(
                batched_spd_matrix, batched_rhs[:, j : j + 1], iterations=batched_iterations
            )
            for j in range(batched_rhs.shape[1])
        ],
        dim=1,
    )

    torch.testing.assert_close(block, one_at_a_time, rtol=ROUNDING_RTOL, atol=ROUNDING_ATOL)


def test_zero_iterations(batched_spd_matrix: torch.Tensor, batched_rhs: torch.Tensor) -> None:
    solver = BatchedPCGSolver()

    trace = solver.trace(batched_spd_matrix, batched_rhs, iterations=0)

    assert trace.residuals.shape == (1, *batched_rhs.shape)
    assert torch.equal(trace.residuals[0], batched_rhs)
    assert torch.equal(
        solver.solve(batched_spd_matrix, batched_rhs, iterations=0), torch.zeros_like(batched_rhs)
    )


@pytest.mark.parametrize(
    ("batched_layout_matrix", "invalid_batched_rhs"),
    [
        ("dense", "vector"),
        ("dense", "row_mismatch"),
        ("dense", "non_finite"),
        ("csr", "non_finite"),
    ],
    indirect=True,
)
def test_rejects_invalid_rhs(
    batched_layout_matrix: torch.Tensor, invalid_batched_rhs: tuple[torch.Tensor, str]
) -> None:
    rhs, _ = invalid_batched_rhs

    with pytest.raises(ValueError):
        BatchedPCGSolver().solve(batched_layout_matrix, rhs, iterations=1)
    with pytest.raises(ValueError):
        BatchedPCGSolver().trace(batched_layout_matrix, rhs, iterations=1)


def test_rejects_negative_iterations(
    batched_spd_matrix: torch.Tensor, batched_rhs: torch.Tensor
) -> None:
    with pytest.raises(ValueError):
        BatchedPCGSolver().solve(batched_spd_matrix, batched_rhs, iterations=-1)


def test_rejects_shape_changing_preconditioner(
    batched_spd_matrix: torch.Tensor, batched_rhs: torch.Tensor
) -> None:
    solver = BatchedPCGSolver(CallablePreconditioner(lambda r: r[:, :1], Linearity.LINEAR))

    with pytest.raises(ValueError):
        solver.solve(batched_spd_matrix, batched_rhs, iterations=1)
