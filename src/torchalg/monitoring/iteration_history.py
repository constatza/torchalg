"""Continuous monitoring of solver iterations."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from torchalg.monitoring.storage import ScalarHistory, as_scalar_value
from torchalg.monitoring.trace_mode import TraceMode, coerce_trace_mode
from torchalg.utils.numerics import stable_dot_product


def _a_norm_error(
    *, x_exact: torch.Tensor, residual: torch.Tensor, solution: torch.Tensor
) -> torch.Tensor:
    """Compute ``||u_k - x_exact||_A`` via ``(x_exact - u_k)-r_k`` (no matvec).

    Exact for SPD ``A``: since ``A@x_exact = b`` and ``r_k = b - A@u_k``,
    ``A@(u_k - x_exact) = -r_k``, so
    ``||u_k - x_exact||_A^2 = (u_k - x_exact)-A@(u_k - x_exact)
    = (x_exact - u_k)-r_k``.

    Args:
        x_exact: Known exact solution.
        residual: Current residual ``r_k = b - A@u_k``.
        solution: Current iterate ``u_k``.

    Returns:
        torch.Tensor: 0-d tensor ``||u_k - x_exact||_A``, clamped to ``0``
            before the square root to absorb floating-point noise.
    """
    quadratic_form = stable_dot_product(x_exact - solution, residual)
    return torch.sqrt(torch.clamp_min(quadratic_form, 0.0))


@dataclass(frozen=True, slots=True)
class GivenNorm:
    """``||u_k - x_exact||_A`` already computed by the caller (the native PCG loop)."""

    value: torch.Tensor | float


@dataclass(frozen=True, slots=True)
class FromVectors:
    """Residual and iterate vectors from which the A-norm error is computed.

    Used only when the history holds an ``x_exact``; the vectors are not stored.
    """

    residual: torch.Tensor
    solution: torch.Tensor


type ErrorSource = GivenNorm | FromVectors
"""Where one iteration's A-norm error comes from; ``None`` records no error."""


class IterationHistory:
    """Track continuous solver diagnostics at each iteration.

    ``IterationHistory`` is intentionally a mutable container: solver loops
    append telemetry to private lists (amortized ``O(1)`` per iteration; the
    previous rebuild of an immutable tuple per iteration made a ``k``-iteration
    solve ``O(k^2)``). The ``residual_norms``/``error_norms``/
    ``energy_decrements`` properties materialize immutable ``ScalarHistory``
    snapshots on access, so a snapshot never changes when more iterations are
    logged afterwards. Per-iteration vectors are never stored.
    """

    def __init__(
        self,
        mode: TraceMode | str = TraceMode.MINIMAL,
        x_exact: torch.Tensor | None = None,
    ) -> None:
        """Initialize iteration history.

        Args:
            mode: ``DISABLED`` makes ``log_iteration`` a no-op; ``MINIMAL`` records scalars.
            x_exact: Known exact solution, if available (e.g. a synthetic
                benchmark system). When given, ``error_norms`` is populated
                every iteration regardless of ``mode``, via the identity
                ``||u_k - x_exact||_A^2 = (x_exact - u_k)-r_k`` (exact for
                SPD ``A`` since ``A@x_exact = b``) — a single dot product of
                vectors already resident, no extra matvec, no stored
                vectors.
        """
        self.mode = coerce_trace_mode(mode)
        self.x_exact = x_exact
        self._residual_norms: list[torch.Tensor] = []
        self._error_norms: list[torch.Tensor] = []
        self._energy_decrements: list[torch.Tensor] = []

    @property
    def residual_norms(self) -> ScalarHistory:
        """Snapshot of the absolute residual norms logged so far."""
        return ScalarHistory(values=tuple(self._residual_norms))

    @property
    def error_norms(self) -> ScalarHistory:
        """Snapshot of the A-norm errors logged so far (empty without ``x_exact``)."""
        return ScalarHistory(values=tuple(self._error_norms))

    @property
    def energy_decrements(self) -> ScalarHistory:
        """Snapshot of the per-iteration energy decrements logged so far."""
        return ScalarHistory(values=tuple(self._energy_decrements))

    def log_iteration(
        self,
        residual_norm: torch.Tensor | float,
        energy_decrement: torch.Tensor | float | None = None,
        error: ErrorSource | None = None,
    ) -> None:
        """Log data for one iteration.

        Args:
            residual_norm: Absolute residual norm for this iteration. May be
                a 0-d tensor; ``ScalarHistory.add()`` casts to float itself,
                so callers should not pre-convert (that would be a second,
                redundant device sync for the same value).
            energy_decrement: This iteration's ``alpha_k * rho_k`` (the exact
                CG decrement of ``||e_k||_A^2``), recorded regardless of
                ``mode`` — see ``torchalg.monitoring.analysis.golub_meurant_error_bound``.
            error: ``GivenNorm`` records a norm the caller already computed (the
                native PCG loop, which keeps its vectors to itself);
                ``FromVectors`` computes it from the vectors when ``x_exact``
                is set; ``None`` records no error.
        """
        if self.mode == TraceMode.DISABLED:
            return

        self._residual_norms.append(as_scalar_value(residual_norm))

        if energy_decrement is not None:
            self._energy_decrements.append(as_scalar_value(energy_decrement))

        match error:
            case GivenNorm(value=value):
                self._error_norms.append(as_scalar_value(value))
            case FromVectors(residual=residual, solution=solution) if self.x_exact is not None:
                norm = _a_norm_error(x_exact=self.x_exact, residual=residual, solution=solution)
                self._error_norms.append(as_scalar_value(norm))
            case FromVectors() | None:
                pass

    def iteration_count(self) -> int:
        """Return the number of residual norms recorded."""
        return len(self._residual_norms)
