"""Whole-loop native PCG: the capability check and the device registry that runs it.

A CG solve runs its loop in the extension, one call, when ``pcg_plan`` returns a plan:
the Fletcher-Reeves two-term recurrence without reorthogonalization, the
``CombinedToleranceCriterion`` on the Euclidean norm, ``TraceMode`` DISABLED or MINIMAL
without ``x_exact``, a float64 CSR matrix with int32 indices outside autograd on a device
listed in ``NATIVE_PCG_BY_DEVICE`` storing at most ``SEQUENTIAL_NNZ_CAP`` entries, and a
preconditioner that exports a
``native.PcgPreconditioner`` (the identity directly; others through
``ExportsPcgPreconditioner``). Anything else keeps the torch loop.

Why: per iteration the torch loop spends 50-115 us on Python dispatch, launches and its
host read outside the SpMV and the preconditioner (measured CPU, float64, six torch
threads, at the 27-point box n = 2744 and the 2-d Laplacian n = 10 000), more than the
SpMV itself. The extension runs every product on one thread; it wins 1.5-2.4x at those
sizes (identity, Jacobi, IC(0), ILU(0)) and loses on larger systems, hence the cap.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, runtime_checkable

import torch

from torchalg.monitoring import TraceMode
from torchalg.preconditioners.base import Identity, Preconditioner
from torchalg.strategies.convergence import CombinedToleranceCriterion, IConvergenceCriterion
from torchalg.strategies.direction import DirectionStrategy, TwoTermRecurrenceStrategy
from torchalg.strategies.norms import euclidean_norm
from torchalg.utils import native


@runtime_checkable
class ExportsPcgPreconditioner(Protocol):
    """A preconditioner the native PCG loop can apply itself."""

    def native_pcg_preconditioner(self) -> native.PcgPreconditioner | None:
        """The loop's copy of this preconditioner, or ``None`` when it does not qualify."""
        ...


def preconditioner_export(preconditioner: Preconditioner) -> native.PcgPreconditioner | None:
    """The native loop's form of ``preconditioner``, or ``None`` to keep the torch loop.

    Args:
        preconditioner (Preconditioner): The solver's preconditioner.

    Returns:
        native.PcgPreconditioner | None: Its export.
    """
    if type(preconditioner) is Identity:
        return native.PcgIdentity()
    if isinstance(preconditioner, ExportsPcgPreconditioner):
        return preconditioner.native_pcg_preconditioner()
    return None


@dataclass(frozen=True, slots=True)
class PcgPlan:
    """Everything the native loop takes besides ``||b||`` and the iteration limit."""

    matrix: torch.Tensor
    b: torch.Tensor
    x0: torch.Tensor | None
    preconditioner: native.PcgPreconditioner
    rtol: float
    atol: float


type NativePcg = Callable[[PcgPlan, float, int], native.PcgRun]
"""Runs a plan for ``(plan, rhs_norm, maxiter)``."""


def _run_extension(plan: PcgPlan, rhs_norm: float, maxiter: int) -> native.PcgRun:
    return native.pcg(
        plan.matrix,
        plan.b,
        plan.x0,
        plan.preconditioner,
        rhs_norm,
        plan.rtol,
        plan.atol,
        maxiter,
    )


NATIVE_PCG_BY_DEVICE: Mapping[str, NativePcg] = MappingProxyType({"cpu": _run_extension})
"""Device types with a native PCG loop; an unlisted device keeps the torch loop."""

SEQUENTIAL_NNZ_CAP = 100_000
"""Largest stored-entry count the single-threaded loop takes.

The loop's products run on one thread against torch's several, so the per-iteration
dispatch it saves stops paying once they dominate. Measured against six torch threads:
the 2-d Laplacian breaks even with identity and Jacobi near ``nnz = 100 000``
(``n = 19 881``: 1.05x and 0.86x) and loses above (``n = 25 600``: 0.74x; ``n = 40 000``:
0.61-0.69x), the 27-point box at ``n = 27 000`` (``nnz = 729 000``) loses 0.32x and, with
IC(0), 0.85x. shortcut: one cap for every preconditioner; a deterministic row-parallel
loop would lift it.
"""


def _native_operand(tensor: torch.Tensor, device: torch.device) -> bool:
    return tensor.device == device and native.eligible(tensor)


def pcg_plan(
    *,
    direction_strategy: DirectionStrategy,
    criterion: IConvergenceCriterion,
    trace_mode: TraceMode,
    x_exact: torch.Tensor | None,
    preconditioner: Preconditioner,
    matrix: object,
    b: torch.Tensor,
    x0: torch.Tensor | None,
) -> PcgPlan | None:
    """The native loop's plan for this solve, or ``None`` to run the torch loop.

    Args:
        direction_strategy (DirectionStrategy): The solver's direction strategy.
        criterion (IConvergenceCriterion): The solver's stopping test.
        trace_mode (TraceMode): The solver's tracing level.
        x_exact (torch.Tensor | None): The exact solution the history measures errors
            against, if any.
        preconditioner (Preconditioner): The solver's preconditioner.
        matrix (object): The placed system operator.
        b (torch.Tensor): The placed right-hand side.
        x0 (torch.Tensor | None): The placed initial guess.

    Returns:
        PcgPlan | None: The plan when every condition of the module docstring holds.
    """
    if (
        type(direction_strategy) is not TwoTermRecurrenceStrategy
        or not isinstance(criterion, CombinedToleranceCriterion)
        or criterion.norm is not euclidean_norm
        or trace_mode not in (TraceMode.DISABLED, TraceMode.MINIMAL)
        or x_exact is not None
        or not isinstance(matrix, torch.Tensor)
        or matrix.layout != torch.sparse_csr
        or matrix.device.type not in NATIVE_PCG_BY_DEVICE
        or matrix.crow_indices().dtype != torch.int32
        or matrix.values().numel() > SEQUENTIAL_NNZ_CAP
        or not _native_operand(matrix.values(), matrix.device)
        or not _native_operand(b, matrix.device)
        or (x0 is not None and not _native_operand(x0, matrix.device))
    ):
        return None
    export = preconditioner_export(preconditioner)
    if export is None:
        return None
    return PcgPlan(matrix, b, x0, export, criterion.rtol, criterion.atol)


def run_pcg_plan(plan: PcgPlan, rhs_norm: float, maxiter: int) -> native.PcgRun:
    """Run ``plan`` with its device's native loop.

    Args:
        plan (PcgPlan): A plan from ``pcg_plan``.
        rhs_norm (float): ``||b||`` as the stopping test measures it.
        maxiter (int): Iteration limit.

    Returns:
        native.PcgRun: The loop's final state, telemetry and outcome.
    """
    return NATIVE_PCG_BY_DEVICE[plan.matrix.device.type](plan, rhs_norm, maxiter)
