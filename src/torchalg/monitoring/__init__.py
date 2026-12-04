"""Continuous monitoring utilities for iterative solvers.

This package tracks per-iteration telemetry for solver loops:

- ``TraceMode``: tracing granularity control.
- ``ScalarHistory``: immutable storage for scalar iteration data.
- ``ErrorSource`` (``GivenNorm | FromVectors``): where one iteration's A-norm
  error comes from.
- ``IterationHistory``: mutable telemetry container that applies trace-mode
  policy while retaining immutable history values.
- ``golub_meurant_error_bound`` (``analysis.py``): explicit, opt-in post-hoc
  analysis of a completed solve's recorded history - never run automatically
  inside ``solve()``.

Discrete termination facts live in ``torchalg.models.diagnostics``;
the reference implementation's event-log subsystem is intentionally not
ported (see ``torchalg.models.diagnostics`` for why).
"""

from .analysis import golub_meurant_error_bound
from .iteration_history import ErrorSource, FromVectors, GivenNorm, IterationHistory
from .storage import ScalarHistory
from .trace_mode import TraceMode, coerce_trace_mode

__all__ = [
    "ErrorSource",
    "FromVectors",
    "GivenNorm",
    "IterationHistory",
    "ScalarHistory",
    "TraceMode",
    "coerce_trace_mode",
    "golub_meurant_error_bound",
]
