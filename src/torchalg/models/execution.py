"""What ran a solve: the loop, the apply path and the device, as immutable data.

``SolverResult.execution`` carries an :class:`ExecutionReport` so a caller can read which
loop and device ran instead of inferring them from timings. The loop is a sum type: the
native loop names the preconditioner apply it runs, the torch loop names why it ran.
:class:`LoopPolicy` picks the loop. On the native contract (float64 CPU CSR outside
autograd) a refusal of the native loop raises :class:`NativeLoopUnavailable`; every other
operator runs torch as its designated path, reported as :class:`TorchLoop`.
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
    """One compiled multigrid cycle."""


class TorchReason(StrEnum):
    """Why a solve ran the torch loop."""

    FORCED = "forced"
    """The caller asked for ``LoopPolicy.TORCH``."""
    NO_NATIVE_LOOP = "no_native_loop"
    """The solver has no native loop at all."""
    CALLABLE_OPERATOR = "callable_operator"
    """``A`` is a matvec callable, not a tensor."""
    CRITERION_NOT_COMBINED = "criterion_not_combined"
    """The stopping test is not ``CombinedToleranceCriterion``."""
    DIRECTION_STRATEGY = "direction_strategy"
    """Not the Fletcher-Reeves two-term recurrence (FCG, reorthogonalized PCG)."""
    CRITERION_NORM = "criterion_norm"
    """The stopping test does not use the Euclidean norm."""
    DEVICE = "device"
    """No native loop is registered for the device type."""
    OPERANDS = "operands"
    """``b``, ``x0`` or ``x_exact`` is not float64 outside autograd on the matrix's device,
    or is not shaped as ``b``."""
    CSR_OPERAND = "csr_operand"
    """The matrix is not float64 CSR with 32-bit-addressable indices outside autograd."""
    DEFLATION = "deflation"
    """The deflation's ``A Z``, ``Z`` or coarse factor is not float64 outside autograd on
    ``b``'s device."""
    NO_EXPORT = "no_export"
    """The preconditioner has no native form."""
    PRECONDITIONER_OFF_CONTRACT = "preconditioner_off_contract"
    """The preconditioner was set up off the native contract (another dtype or device, or
    under autograd), so a solve on the contract finds its multigrid cycle uncompiled. Set it
    up, or move it, onto the solve's float64 CPU operands."""
    NATIVE_NON_FINITE = "native_non_finite"
    """The native loop met a non-finite value. On the native contract this raises."""


@dataclass(frozen=True, slots=True)
class NativeLoop:
    """The whole loop ran in the extension, applying ``apply``."""

    apply: NativeApply


@dataclass(frozen=True, slots=True)
class TorchLoop:
    """The loop ran in torch, for ``reason``."""

    reason: TorchReason


type LoopReport = NativeLoop | TorchLoop


class LoopPolicy(StrEnum):
    """Which loop a solve may run."""

    AUTO = "auto"
    """Native on the native contract (float64 CPU CSR outside autograd), where a refusal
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
        super().__init__(f"the native loop cannot run this solve: {reason}")
        self.reason = reason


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
