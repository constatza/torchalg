"""Tests for scheduled preconditioner functionality.

This module tests the ``ScheduledPreconditioner`` class, which switches
between a primary and fallback preconditioner based on ``start_iter``/
``limit_iters``.
"""

from __future__ import annotations

import pytest
import torch

from torchalg.placement import placement_problem
from torchalg.preconditioners.base import Placement, Preconditioner, PreconditionerContext
from torchalg.preconditioners.implementations import (
    IC0Preconditioner,
    Identity,
    JacobiPreconditioner,
    ScheduledPreconditioner,
)


@pytest.fixture
def diagonal_matrix(torch_dtype: torch.dtype) -> torch.Tensor:
    """Provide a diagonal matrix for Jacobi schedule tests.

    Returns:
        torch.Tensor: ``diag([2.0, 2.0])``.
    """
    return torch.diag(torch.tensor([2.0, 2.0], dtype=torch_dtype))


@pytest.fixture
def residual_vector(torch_dtype: torch.dtype) -> torch.Tensor:
    """Provide a residual vector for schedule tests.

    Returns:
        torch.Tensor: ``[2.0, 4.0]``.
    """
    return torch.tensor([2.0, 4.0], dtype=torch_dtype)


@pytest.fixture
def spd_diagonal_matrix(torch_dtype: torch.dtype) -> torch.Tensor:
    """Provide an SPD diagonal matrix that IC(0) factorizes.

    Returns:
        torch.Tensor: ``diag([2.0, 4.0, 8.0])``.
    """
    return torch.diag(torch.tensor([2.0, 4.0, 8.0], dtype=torch_dtype))


@pytest.fixture
def indefinite_matrix(torch_dtype: torch.dtype) -> torch.Tensor:
    """Provide a symmetric indefinite matrix: IC(0) breaks down at its second pivot.

    Returns:
        torch.Tensor: ``[[1, 2, 0], [2, 1, 0], [0, 0, 1]]``.
    """
    return torch.tensor([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch_dtype)


@pytest.mark.parametrize(
    ("fallback", "start_iter", "limit_iters", "iteration", "expected_preconditioner"),
    [
        pytest.param(Identity(), 0, 5, 3, "primary", id="before-limit"),
        pytest.param(Identity(), 0, 5, 5, "fallback", id="at-limit"),
        pytest.param(Identity(), 0, 5, 10, "fallback", id="after-limit"),
        pytest.param(None, 0, 2, 5, "fallback", id="default-fallback-after-limit"),
        pytest.param(Identity(), 0, None, 0, "primary", id="no-limit-iter-0"),
        pytest.param(Identity(), 0, None, 5, "primary", id="no-limit-iter-5"),
        pytest.param(Identity(), 0, None, 10, "primary", id="no-limit-iter-10"),
        pytest.param(Identity(), 0, None, 100, "primary", id="no-limit-iter-100"),
        pytest.param(Identity(), 3, None, 2, "fallback", id="before-start-iter"),
        pytest.param(Identity(), 3, None, 3, "primary", id="at-start-iter"),
        pytest.param(Identity(), 3, 2, 4, "primary", id="delayed-limit-active"),
        pytest.param(Identity(), 3, 2, 5, "fallback", id="delayed-limit-switches-back"),
    ],
)
def test_scheduled_preconditioner_selects_primary_or_fallback(
    diagonal_matrix: torch.Tensor,
    residual_vector: torch.Tensor,
    fallback: Preconditioner | None,
    start_iter: int,
    limit_iters: int | None,
    iteration: int,
    expected_preconditioner: str,
) -> None:
    """The primary is active for ``start_iter <= iteration < start_iter + limit_iters``.

    Outside that window, and with no limit before ``start_iter``, the fallback
    is used; ``fallback=None`` selects the default ``Identity``.
    """
    primary = JacobiPreconditioner().setup(diagonal_matrix)
    scheduled = ScheduledPreconditioner(
        primary, fallback, limit_iters=limit_iters, start_iter=start_iter
    )
    scheduled.setup(diagonal_matrix)

    ctx = PreconditionerContext(iteration=iteration, residual_norm=1.0, rhs_norm=1.0)
    z = scheduled.apply(residual_vector, ctx)

    # Primary (Jacobi: z = r / diag = [2/2, 4/2] = [1, 2]); fallback (Identity: z = r).
    expected = (
        torch.tensor([1.0, 2.0], dtype=residual_vector.dtype)
        if expected_preconditioner == "primary"
        else residual_vector
    )
    torch.testing.assert_close(z, expected)


def test_scheduled_preconditioner_requires_context(
    diagonal_matrix: torch.Tensor,
    residual_vector: torch.Tensor,
) -> None:
    """Verify ScheduledPreconditioner raises error when context is None."""
    primary = JacobiPreconditioner().setup(diagonal_matrix)
    scheduled = ScheduledPreconditioner(primary, limit_iters=5)
    scheduled.setup(diagonal_matrix)

    with pytest.raises(ValueError):
        scheduled.apply(residual_vector, context=None)


@pytest.mark.parametrize(
    ("start_iter", "limit_iters"),
    [
        pytest.param(-1, None, id="start_iter"),
        pytest.param(0, -1, id="limit_iters"),
    ],
)
def test_scheduled_preconditioner_rejects_negative_window(
    start_iter: int, limit_iters: int | None
) -> None:
    """Verify delayed schedules reject negative activation iterations and active windows."""
    with pytest.raises(ValueError):
        ScheduledPreconditioner(Identity(), limit_iters=limit_iters, start_iter=start_iter)


def test_to_moves_the_wrapped_preconditioners(diagonal_matrix: torch.Tensor) -> None:
    """``.to()`` (and so ``solve()``'s placement) reaches the wrapped preconditioners."""
    primary = JacobiPreconditioner()
    scheduled = ScheduledPreconditioner(primary=primary).setup(diagonal_matrix)

    moved = scheduled.to(dtype=torch.float32)

    assert moved is scheduled
    assert primary.inv_diag.dtype == torch.float32


def test_failed_setup_leaves_the_first_component_on_the_new_matrix(
    spd_diagonal_matrix: torch.Tensor, indefinite_matrix: torch.Tensor
) -> None:
    """Components are set up one after the other, so a late failure is not rolled back.

    The schedule's own state is its components', and they mutate in place: when
    the fallback's ``setup`` raises, the primary has already been rebound.
    """
    primary = JacobiPreconditioner()
    scheduled = ScheduledPreconditioner(primary, IC0Preconditioner()).setup(spd_diagonal_matrix)

    with pytest.raises(ValueError):
        scheduled.setup(indefinite_matrix)

    torch.testing.assert_close(primary.inv_diag, 1.0 / indefinite_matrix.diagonal())


def test_static_over_static_schedule_is_ready_and_applies_before_setup(
    residual_vector: torch.Tensor,
) -> None:
    """Readiness is the components', so a schedule of ready-by-construction ones needs no setup."""
    scheduled = ScheduledPreconditioner(Identity(), Identity(), limit_iters=1)
    assert scheduled.is_ready

    ctx = PreconditionerContext(iteration=0, residual_norm=1.0, rhs_norm=1.0)

    torch.testing.assert_close(scheduled.apply(residual_vector, ctx), residual_vector)


@pytest.mark.parametrize(
    ("primary", "fallback", "expected"),
    [
        (IC0Preconditioner(), None, Placement.SEQUENTIAL_SWEEP),
        (JacobiPreconditioner(), None, Placement.SPMV_BOUND),
        (JacobiPreconditioner(), IC0Preconditioner(), Placement.SEQUENTIAL_SWEEP),
    ],
    ids=["sequential-primary", "spmv-primary", "sequential-fallback"],
)
def test_placement_follows_the_wrapped_branches(
    primary: Preconditioner, fallback: Preconditioner | None, expected: Placement
) -> None:
    """A sequential branch pins the schedule to the CPU; otherwise the primary decides."""
    scheduled = ScheduledPreconditioner(primary=primary, fallback=fallback, limit_iters=3)
    assert scheduled.placement is expected


def test_placement_problem_sees_a_sequential_primary(
    diagonal_matrix: torch.Tensor,
) -> None:
    """``placement_problem`` reads ``ScheduledPreconditioner.placement``: IC(0) pins the CPU."""
    scheduled = ScheduledPreconditioner(primary=IC0Preconditioner())

    problem = placement_problem(diagonal_matrix, scheduled)

    assert problem.kind is Placement.SEQUENTIAL_SWEEP
