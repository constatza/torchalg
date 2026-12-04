"""Whole-loop native PCG: the contract parse, the plan and the device registry that runs it.

``parse_contract`` parses a solve's operands once: on the native contract (a float64 CPU
CSR matrix, float64 CPU vectors shaped as ``b``, a float64 deflation) it returns
``OnContract``, else the ``DesignatedReason`` that keeps torch as the solve's path.
Autograd never reaches here: the public boundaries raise ``AutogradUnsupported``.
``pcg_plan`` then returns a closed outcome, matched once by the solver: a ``PcgPlan`` the
extension runs in one call; a ``DesignatedReason`` (off the contract, or a direction
strategy with no native loop: FCG, reorthogonalized PCG) for the torch loop; or a
``RefusalReason`` that raises ``NativeLoopUnavailable``: a stopping test other than
``CombinedToleranceCriterion`` on the Euclidean norm, no loop registered in
``NATIVE_PCG_BY_DEVICE``, indices that do not fit 32 bits, or a preconditioner that does
not export a ``native.PcgPreconditioner`` (the identity directly; others through
``ExportsPcgPreconditioner``, multigrid through the ``Compiled`` form that
``HasCycleForm`` hands over).

The operator may be a ``DeflatedOperator`` (``deflated_pcg``): ``P A`` for a float64 CSR
``A`` and a ``Deflation`` whose ``A Z``, ``Z`` and Cholesky factor are float64 on the CPU.
The plan then carries the deflation and the loop projects every product (``q = P A d``)
and the initial residual, in the order of ``Deflation.project``. A callable matrix is not
visible as float64 CSR, so it runs the torch loop.

The plan holds int32 indices: ``native.csr_operand`` narrows int64 ones, a no-op when
placement already narrowed them, so the extension never narrows per call. Narrowing at all
costs 16-19 us per solve on the 2-d Laplacian n = 10 000 (0.1-0.2 % of a Jacobi or IC(0)
solve), too little to cache per matrix. ``x_exact`` adds one difference and one dot per
iteration, as in the torch history, and leaves every other output bitwise unchanged.

A ``BatchedPCGSolver`` solve or trace runs in the extension (``native.pcg_block``) when
``batched_pcg_plan`` returns a plan: the same parse with a float64 CPU ``(n, k)`` block, a
loop listed in ``NATIVE_BATCHED_PCG_BY_DEVICE``, and a preconditioner that exports
(identity, Jacobi, an incomplete factorization's triangular pair or a compiled multigrid
cycle). The batched loop reads each matrix once per product or apply for all ``k`` columns
(k-wide CSR rows, substitutions and multigrid cycle), where ``k`` native single-column
solves read it ``k`` times, and its column ``j`` is bitwise the native single-column loop
on ``B[:, j]`` without a stopping test.

Why: per iteration the torch loop spends 50-115 us on Python dispatch, launches and its
host read outside the SpMV and the preconditioner (measured CPU, float64, six torch
threads, at the 27-point box n = 2744 and the 2-d Laplacian n = 10 000), more than the
SpMV itself. The extension runs its products, dots and vector updates on a pool of
``torch.get_num_threads()`` threads, with results bitwise independent of that count. No
size cap: against torch at the same thread count it wins 1.3-3.7x at those sizes and
1.4-1.6x on the 2-d Laplacian n = 40 000 at four to six threads, and is at parity on the
27-point box n = 27 000 (0.92-1.24x across one to six threads; IC(0) 1.07-1.18x).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import assert_never

import torch

from torchalg.deflation import DeflatedOperator, Deflation
from torchalg.models.execution import DesignatedReason, NativeApply, RefusalReason
from torchalg.preconditioners.base import Preconditioner
from torchalg.strategies.convergence import IConvergenceCriterion
from torchalg.strategies.direction import DirectionStrategy
from torchalg.utils import native


def preconditioner_export(preconditioner: Preconditioner) -> native.PcgExport:
    """The native loop's form of ``preconditioner``, or why the loop cannot apply it.

    Args:
        preconditioner (Preconditioner): The solver's preconditioner.

    Returns:
        native.PcgExport: Its export, else ``NO_EXPORT``; for a multigrid cycle set up off
            the contract ``PRECONDITIONER_OFF_CONTRACT``.
    """
    return native.pcg_export(preconditioner)


@dataclass(frozen=True, slots=True)
class PcgPlan:
    """Everything the native loop takes besides ``||b||`` and the iteration limit."""

    matrix: torch.Tensor
    b: torch.Tensor
    x0: torch.Tensor | None
    preconditioner: native.PcgPreconditioner
    rtol: float
    atol: float
    x_exact: torch.Tensor | None
    deflation: Deflation | None = None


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
        plan.x_exact,
        None
        if plan.deflation is None
        else (
            plan.deflation.operator_basis,
            plan.deflation.basis,
            plan.deflation.coarse_factor,
        ),
    )


NATIVE_PCG_BY_DEVICE: Mapping[str, NativePcg] = MappingProxyType({"cpu": _run_extension})
"""Device types with a native PCG loop; an unlisted device keeps the torch loop."""


BatchedScratch = native.PcgScratch
"""A ``BatchedPCGSolver``'s native working blocks, owned by that solver."""


@dataclass(frozen=True, slots=True)
class BatchedPcgPlan:
    """Everything the native batched loop takes besides the block and iteration count."""

    matrix: torch.Tensor
    preconditioner: native.PcgPreconditioner


@dataclass(frozen=True, slots=True)
class NativeBatchedPcg:
    """A device's native batched loop: the final iterate, or every step's residual and iterate."""

    solve: Callable[
        [torch.Tensor, torch.Tensor, native.PcgPreconditioner, int, BatchedScratch], torch.Tensor
    ]
    trace: Callable[
        [torch.Tensor, torch.Tensor, native.PcgPreconditioner, int],
        tuple[torch.Tensor, torch.Tensor],
    ]


NATIVE_BATCHED_PCG_BY_DEVICE: Mapping[str, NativeBatchedPcg] = MappingProxyType(
    {"cpu": NativeBatchedPcg(solve=native.pcg_block, trace=native.pcg_block_trace)}
)
"""Device types with a native batched PCG loop; an unlisted device keeps the torch loop."""


def _native_vector(tensor: torch.Tensor | None, b: torch.Tensor) -> bool:
    """``tensor`` absent, or shaped as ``b`` and native on its device."""
    if tensor is None:
        return True
    return tensor.shape == b.shape and native.host_operand(tensor)


@dataclass(frozen=True, slots=True)
class OnContract:
    """A solve's operands parsed onto the native contract: float64 CPU CSR.

    ``b`` and the other vectors are float64 CPU tensors shaped as ``b``,
    so a plan built from this checks only what the native loop itself needs.
    """

    matrix: torch.Tensor
    deflation: Deflation | None


def parse_contract(
    operator: object, b: torch.Tensor, *vectors: torch.Tensor | None
) -> OnContract | DesignatedReason:
    """Parse a solve's operands once: on the native contract, or why torch is its path.

    A ``DeflatedOperator`` counts with its matrix and its deflation's tensors, so a float32
    deflation keeps the torch loop. A matvec callable is never on the contract: its matrix is
    not visible here.

    Args:
        operator (object): The system operator, a matvec callable or a deflated operator.
        b (torch.Tensor): The right-hand side (or block).
        *vectors (torch.Tensor | None): The solve's other vectors (``x0``, ``x_exact``),
            each shaped as ``b``.

    Returns:
        OnContract | DesignatedReason: The parsed operands, or the first contract condition
            that fails.
    """
    deflation = None
    if isinstance(operator, DeflatedOperator):
        deflation, operator = operator.deflation, operator.matrix
    if not isinstance(operator, torch.Tensor):
        return DesignatedReason.CALLABLE_OPERATOR
    if operator.device.type != "cpu":
        return DesignatedReason.DEVICE
    if not (native.host_operand(b) and all(_native_vector(v, b) for v in vectors)):
        return DesignatedReason.OPERANDS
    if deflation is not None and not all(
        native.host_operand(t)
        for t in (deflation.operator_basis, deflation.basis, deflation.coarse_factor)
    ):
        return DesignatedReason.DEFLATION
    if not native.native_contract(operator):
        return DesignatedReason.CSR_OPERAND
    return OnContract(operator, deflation)


def native_apply(export: native.PcgPreconditioner) -> NativeApply:
    """The apply the native loop runs for ``export``."""
    match export:
        case native.PcgIdentity():
            return NativeApply.NONE
        case native.PcgJacobi():
            return NativeApply.JACOBI
        case native.PcgTriangularPair():
            return NativeApply.TRIANGULAR
        case native.PcgMultigrid():
            return NativeApply.CYCLE
        case unreachable:
            assert_never(unreachable)


def _native_operands(
    contract: OnContract,
    registry: Mapping[str, object],
    preconditioner: Preconditioner,
) -> tuple[torch.Tensor, native.PcgPreconditioner] | RefusalReason:
    """The matrix with 32-bit indices and the preconditioner's export, or the refusal.

    Args:
        contract (OnContract): The solve's parsed operands.
        registry (Mapping[str, object]): The native loops by device type; the matrix's
            device must be a key.
        preconditioner (Preconditioner): The solver's preconditioner.

    Returns:
        tuple[torch.Tensor, native.PcgPreconditioner] | RefusalReason: The operands the
            plan carries, else ``NO_DEVICE_LOOP``, ``INDEX_WIDTH`` or the export's refusal.
    """
    if contract.matrix.device.type not in registry:
        return RefusalReason.NO_DEVICE_LOOP
    narrowed = native.csr_operand(contract.matrix)
    if narrowed is None:
        return RefusalReason.INDEX_WIDTH
    export = preconditioner_export(preconditioner)
    if isinstance(export, RefusalReason):
        return export
    return narrowed, export


def pcg_plan(
    *,
    direction_strategy: DirectionStrategy,
    criterion: IConvergenceCriterion,
    x_exact: torch.Tensor | None,
    preconditioner: Preconditioner,
    matrix: object,
    b: torch.Tensor,
    x0: torch.Tensor | None,
) -> PcgPlan | DesignatedReason | RefusalReason:
    """The native loop's plan for this solve, or why torch runs or the loop refuses.

    The operands are parsed once (``parse_contract``); off the contract torch is the path.
    On it, a direction strategy with no native loop is designated to torch before anything
    else is asked, so its stopping test and preconditioner never refuse (a callable or
    neural apply runs as a torch leaf, a ``Refused`` cycle raises in its own apply); then
    every remaining condition of the module docstring refuses.

    Args:
        direction_strategy (DirectionStrategy): The solver's direction strategy.
        criterion (IConvergenceCriterion): The solver's stopping test.
        x_exact (torch.Tensor | None): The exact solution the history measures errors
            against, if any.
        preconditioner (Preconditioner): The solver's preconditioner.
        matrix (object): The placed system operator; a ``DeflatedOperator`` plans its
            matrix and deflation.
        b (torch.Tensor): The placed right-hand side.
        x0 (torch.Tensor | None): The placed initial guess.

    Returns:
        PcgPlan | DesignatedReason | RefusalReason: The plan; a ``DesignatedReason`` for
            the torch loop; a ``RefusalReason`` that raises.
    """
    contract = parse_contract(matrix, b, x0, x_exact)
    if isinstance(contract, DesignatedReason):
        return contract
    direction = direction_strategy.native_loop()
    if isinstance(direction, DesignatedReason):
        return direction
    stopping = criterion.native_loop()
    if isinstance(stopping, RefusalReason):
        return stopping
    match _native_operands(contract, NATIVE_PCG_BY_DEVICE, preconditioner):
        case RefusalReason() as refusal:
            return refusal
        case (narrowed, export):
            return PcgPlan(
                narrowed,
                b,
                x0,
                export,
                stopping.rtol,
                stopping.atol,
                x_exact,
                contract.deflation,
            )


def batched_pcg_plan(
    *, matrix: object, b: torch.Tensor, preconditioner: Preconditioner
) -> BatchedPcgPlan | DesignatedReason | RefusalReason:
    """The native batched loop's plan, or why torch runs or the loop refuses.

    Args:
        matrix (object): The system operator.
        b (torch.Tensor): The ``(n, k)`` right-hand-side block.
        preconditioner (Preconditioner): The solver's preconditioner.

    Returns:
        BatchedPcgPlan | DesignatedReason | RefusalReason: The plan; a ``DesignatedReason``
            for the torch column loop; a ``RefusalReason`` that raises.
    """
    contract = parse_contract(matrix, b)
    if isinstance(contract, DesignatedReason):
        return contract
    match _native_operands(contract, NATIVE_BATCHED_PCG_BY_DEVICE, preconditioner):
        case RefusalReason() as refusal:
            return refusal
        case (narrowed, export):
            return BatchedPcgPlan(narrowed, export)


def solve_batched_plan(
    plan: BatchedPcgPlan, b: torch.Tensor, iterations: int, scratch: BatchedScratch
) -> torch.Tensor:
    """The iterate after ``iterations`` steps of ``plan``'s device loop.

    Args:
        plan (BatchedPcgPlan): A plan from ``batched_pcg_plan``.
        b (torch.Tensor): The ``(n, k)`` block the plan was made for.
        iterations (int): Exact number of iterations.
        scratch (BatchedScratch): The calling solver's working blocks.

    Returns:
        torch.Tensor: The ``(n, k)`` iterate.
    """
    loop = NATIVE_BATCHED_PCG_BY_DEVICE[plan.matrix.device.type]
    return loop.solve(plan.matrix, b, plan.preconditioner, iterations, scratch)


def trace_batched_plan(
    plan: BatchedPcgPlan, b: torch.Tensor, iterations: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every step's residual and iterate of ``plan``'s device loop.

    Args:
        plan (BatchedPcgPlan): A plan from ``batched_pcg_plan``.
        b (torch.Tensor): The ``(n, k)`` block the plan was made for.
        iterations (int): Exact number of iterations.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Residuals and iterates, ``(iterations + 1, n, k)``.
    """
    loop = NATIVE_BATCHED_PCG_BY_DEVICE[plan.matrix.device.type]
    return loop.trace(plan.matrix, b, plan.preconditioner, iterations)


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
