"""Tests for ``torchalg.monitoring.iteration_history``."""

from __future__ import annotations

import math

import torch

from torchalg.monitoring import FromVectors, GivenNorm, IterationHistory, TraceMode


def test_minimal_mode_logs_residual_norms_only(
    minimal_trace_mode: TraceMode | str,
    residual_vector: torch.Tensor,
    solution_vector: torch.Tensor,
) -> None:
    """MINIMAL mode keeps scalar norms and ignores vectors."""
    history = IterationHistory(mode=minimal_trace_mode)

    history.log_iteration(
        residual_norm=2.0,
        error=FromVectors(residual=residual_vector, solution=solution_vector),
    )
    history.log_iteration(residual_norm=1.0)

    assert history.mode == TraceMode.MINIMAL
    assert history.residual_norms.to_list() == [2.0, 1.0]
    assert history.iteration_count() == 2


def test_x_exact_populates_error_norms_in_minimal_mode(
    minimal_trace_mode: TraceMode | str,
    residual_vector: torch.Tensor,
    solution_vector: torch.Tensor,
    x_exact_vector: torch.Tensor,
) -> None:
    """Supplying ``x_exact`` records the exact A-norm error, even under MINIMAL."""
    history = IterationHistory(mode=minimal_trace_mode, x_exact=x_exact_vector)

    history.log_iteration(
        residual_norm=1.0,
        error=FromVectors(residual=residual_vector, solution=solution_vector),
    )

    expected = math.sqrt(
        max(float(torch.dot(x_exact_vector - solution_vector, residual_vector)), 0.0)
    )
    assert history.error_norms.to_list() == [expected]


def test_without_x_exact_error_norms_stays_empty(
    minimal_trace_mode: TraceMode | str,
    residual_vector: torch.Tensor,
    solution_vector: torch.Tensor,
) -> None:
    """No ``x_exact`` means ``error_norms`` never gets populated."""
    history = IterationHistory(mode=minimal_trace_mode)

    history.log_iteration(
        residual_norm=1.0, error=FromVectors(residual=residual_vector, solution=solution_vector)
    )

    assert history.error_norms.to_list() == []


def test_energy_decrement_recorded_regardless_of_mode(minimal_trace_mode: TraceMode | str) -> None:
    """``energy_decrement`` is recorded even under MINIMAL - no vectors involved."""
    history = IterationHistory(mode=minimal_trace_mode)

    history.log_iteration(residual_norm=1.0, energy_decrement=0.25)
    history.log_iteration(residual_norm=0.5, energy_decrement=0.1)

    assert history.energy_decrements.to_list() == [0.25, 0.1]


def test_disabled_mode_does_not_log() -> None:
    """DISABLED mode is a no-op container for callers that still hold a history."""
    history = IterationHistory(mode=TraceMode.DISABLED)

    history.log_iteration(residual_norm=1.0)

    assert history.residual_norms.to_list() == []
    assert history.iteration_count() == 0


def test_snapshots_do_not_change_when_more_iterations_are_logged() -> None:
    """Properties hand out immutable snapshots of the append-only internal lists."""
    history = IterationHistory(mode=TraceMode.MINIMAL)
    history.log_iteration(residual_norm=2.0, energy_decrement=0.5)
    norms = history.residual_norms
    energies = history.energy_decrements

    history.log_iteration(residual_norm=1.0, energy_decrement=0.25)

    assert norms.to_list() == [2.0]
    assert energies.to_list() == [0.5]
    assert history.residual_norms.to_list() == [2.0, 1.0]
    assert history.energy_decrements.to_list() == [0.5, 0.25]
    assert history.iteration_count() == 2


def test_given_norm_is_recorded_in_place_of_vectors(x_exact_vector: torch.Tensor) -> None:
    """``GivenNorm`` records the caller's value even when ``x_exact`` is set."""
    history = IterationHistory(mode=TraceMode.MINIMAL, x_exact=x_exact_vector)

    history.log_iteration(residual_norm=1.0, error=GivenNorm(0.75))

    assert history.error_norms.to_list() == [0.75]
