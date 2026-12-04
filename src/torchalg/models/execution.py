"""What ran a solve: the loop, the apply path and the device, as immutable data.

``SolverResult.execution`` carries an :class:`ExecutionReport` so a caller can read which
loop and device ran instead of inferring them from timings. The loop is a sum type: the
native loop names the preconditioner apply it runs, the torch loop names why it ran.
:class:`LoopPolicy` picks the loop. On the native contract (float64 CPU CSR) a refusal of the native loop raises
:class:`NativeLoopUnavailable`; every other operator, and a component with no native loop (FCG), runs torch as its designated path,
reported as :class:`TorchLoop`. The two kinds of reason are two types, so a refusal cannot
be reported as a torch run nor a designated path raised as a refusal: a
:class:`RefusalReason` raises, a :class:`DesignatedReason` runs torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import torch


class NativeApply(StrEnum):
    """The preconditioner apply the native loop runs."""

    NONE = "none"
    """Identity: ``w = r``."""
    JACOBI = "jacobi"
    TRIANGULAR = "triangular"
    """A forward and a backward substitution (IC(0), ILU(0), incomplete Cholesky)."""
    CYCLE = "cycle"
    """One compiled multigrid cycle, or BootCMatch's compiled composite of them."""


class DesignatedReason(StrEnum):
    """Why torch is a solve's designated loop: it never raises under ``LoopPolicy.AUTO``.

    Either the solve is off the native contract (the first five members), or a component
    with no native loop runs, or the caller chose torch.
    """

    CALLABLE_OPERATOR = "callable_operator"
    """``A`` is a matvec callable, not a tensor."""
    DEVICE = "device"
    """The matrix is not on the CPU, the native contract's device."""
    OPERANDS = "operands"
    """``b``, ``x0`` or ``x_exact`` is not float64 on the CPU, or is not shaped as ``b``."""
    CSR_OPERAND = "csr_operand"
    """The matrix is not float64 CSR."""
    DEFLATION = "deflation"
    """The deflation's ``A Z``, ``Z`` or coarse factor is not float64 on the CPU."""
    FORCED = "forced"
    """The caller asked for ``LoopPolicy.TORCH``."""
    NO_NATIVE_LOOP = "no_native_loop"
    """The solver has no native loop at all."""
    DIRECTION_STRATEGY = "direction_strategy"
    """Not the Fletcher-Reeves two-term recurrence (FCG, reorthogonalized PCG): torch is the
    designated loop, with native preconditioner applies. Decided before the stopping test
    and the preconditioner, so any of them runs (a callable or neural apply as a torch
    leaf)."""


class RefusalReason(StrEnum):
    """Why the native loop refused a solve on the native contract: there it raises."""

    CRITERION_NOT_COMBINED = "criterion_not_combined"
    """The stopping test is not ``CombinedToleranceCriterion``."""
    CRITERION_NORM = "criterion_norm"
    """The stopping test does not use the Euclidean norm."""
    INDEX_WIDTH = "index_width"
    """The matrix's dimensions or stored count do not fit 32-bit indices."""
    NO_DEVICE_LOOP = "no_device_loop"
    """No native loop is registered for the CPU; only an emptied registry does this."""
    NO_EXPORT = "no_export"
    """The preconditioner has no native form: another type or subclass, no ``setup`` yet, or an
    operand the extension cannot take (not a CPU tensor, another implementation)."""
    PRECONDITIONER_OFF_CONTRACT = "preconditioner_off_contract"
    """The preconditioner was set up off the native contract (another dtype or device), so a
    solve on the contract finds its multigrid cycle uncompiled. Set it up, or move it, onto
    the solve's float64 CPU operands."""
    TORCH_CYCLE_KEPT = "torch_cycle_kept"
    """The multigrid cycle was built with ``keep_torch_cycle`` (a torch reference or a
    setup-time cycle): an explicit choice of the torch cycle, which the native loop
    does not apply on the contract."""
    NATIVE_NON_FINITE = "native_non_finite"
    """The native loop met a non-finite value."""
    OPERAND_OFF_PREPARED = "operand_off_prepared"
    """A component prepared for native kernels got an operand of another dtype, device or
    shape than it was prepared for. Move the component (``moved_to`` or ``.to()``) or the
    operand first; the component never runs torch in its place."""


type TorchReason = DesignatedReason | RefusalReason
"""Any reason the native loop did not run; ``LoopPolicy.NATIVE`` raises with either kind."""


@dataclass(frozen=True, slots=True)
class NativeDirectionSpec:
    """A direction strategy the native loop implements: the Fletcher-Reeves two-term recurrence."""


@dataclass(frozen=True, slots=True)
class NativeStoppingSpec:
    """A stopping test the native loop implements: Euclidean ``||r|| <= max(rtol * ||b||, atol)``."""

    rtol: float
    atol: float


@dataclass(frozen=True, slots=True)
class NativeLoop:
    """The whole loop ran in the extension, applying ``apply``."""

    apply: NativeApply


@dataclass(frozen=True, slots=True)
class TorchLoop:
    """The loop ran in torch, its designated path for ``reason``."""

    reason: DesignatedReason


type LoopReport = NativeLoop | TorchLoop


class LoopPolicy(StrEnum):
    """Which loop a solve may run."""

    AUTO = "auto"
    """Native on the native contract (float64 CPU CSR), where a refusal
    raises :class:`NativeLoopUnavailable`; torch for every other operator."""
    NATIVE = "native"
    """Native for any operator, or raise :class:`NativeLoopUnavailable`."""
    TORCH = "torch"
    """Torch for any operator, skipping the native plan. The explicit choice for a solve
    the native loop does not serve, such as FCG or a callable preconditioner."""


class NativeLoopUnavailable(RuntimeError):
    """The native loop refused a solve that must run it.

    That is ``LoopPolicy.NATIVE`` for any operator, or ``LoopPolicy.AUTO`` on the native
    contract.
    """

    def __init__(self, reason: TorchReason) -> None:
        """Keep the refusal on the exception.

        Args:
            reason (TorchReason): The plan's refusal.
        """
        message = f"the native loop cannot run this solve: {reason}"
        if reason is RefusalReason.OPERAND_OFF_PREPARED:
            message += (
                "; move the component (moved_to or .to()) or the operand to the dtype and "
                "device the component was prepared for"
            )
        super().__init__(message)
        self.reason = reason


def resolve_attempt[T](
    policy: LoopPolicy, outcome: T | DesignatedReason | RefusalReason
) -> T | DesignatedReason:
    """Apply the loop policy to a native attempt's outcome.

    A refusal always raises. A designated torch path raises under ``LoopPolicy.NATIVE``
    and is handed back otherwise. Callers return before attempting under
    ``LoopPolicy.TORCH``, so the attempt is not computed for nothing.

    Args:
        policy (LoopPolicy): The solve's loop policy.
        outcome (T | DesignatedReason | RefusalReason): A plan or final state, or why none.

    Returns:
        T | DesignatedReason: The plan or final state, or the designated reason torch runs.

    Raises:
        NativeLoopUnavailable: ``outcome`` is a refusal, or a designated reason under
            ``LoopPolicy.NATIVE``.
    """
    match outcome:
        case RefusalReason():
            raise NativeLoopUnavailable(outcome)
        case DesignatedReason() if policy is LoopPolicy.NATIVE:
            raise NativeLoopUnavailable(outcome)
        case _:
            return outcome


class PlacementSource(StrEnum):
    """Who chose the solve's device."""

    CALLER = "caller"
    """``device=`` was passed."""
    RESIDENT = "resident"
    """``A`` already sat off the CPU (or is a callable): the operands stay where they are."""
    POLICY = "policy"
    """``choose_device`` picked it from the problem's size and bound."""


@dataclass(frozen=True, slots=True)
class PlacementDecision:
    """The device a solve was placed on, and who chose it."""

    device: torch.device
    source: PlacementSource


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    """Where and how one solve ran."""

    placement: PlacementDecision
    loop: LoopReport
