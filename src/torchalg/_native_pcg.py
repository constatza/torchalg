"""Whole-loop native PCG: the capability check and the device registry that runs it.

A CG solve runs its loop in the extension, one call, when ``pcg_plan`` returns a plan:
the Fletcher-Reeves two-term recurrence without reorthogonalization, the
``CombinedToleranceCriterion`` on the Euclidean norm,
an ``x_exact`` (if any) of ``b``'s shape on its device in float64, a float64 CSR matrix
outside autograd on a device listed in ``NATIVE_PCG_BY_DEVICE`` whose indices fit 32
bits, and a preconditioner that exports a ``native.PcgPreconditioner`` (the identity
directly; others through ``ExportsPcgPreconditioner``, multigrid through the
``Compiled`` form that ``HasCycleForm`` hands over). Anything else runs the torch
loop; on the native contract (``native_operator``) a refusal raises ``NativeLoopUnavailable``.

The operator may be a ``DeflatedOperator`` (``deflated_pcg``): ``P A`` for a float64 CSR
``A`` and a ``Deflation`` whose ``A Z``, ``Z`` and Cholesky factor are float64 outside
autograd on the matrix's device. The plan then carries the deflation and the loop projects
every product (``q = P A d``) and the initial residual, in the order of
``Deflation.project``. A callable matrix is not visible as float64 CSR, so it runs the
torch loop.

The plan holds int32 indices: ``native.csr_operand`` narrows int64 ones, a no-op when
placement already narrowed them (every matrix that does not require grad), so the
extension never narrows per call. Narrowing at all costs 16-19 us per solve on the 2-d Laplacian
n = 10 000 (0.1-0.2 % of a Jacobi or IC(0) solve), too little to cache per matrix.
``x_exact`` adds one difference and one dot per iteration, as in the torch history, and
leaves every other output bitwise unchanged.

A ``BatchedPCGSolver`` solve or trace runs in the extension (``native.pcg_block``) when
``batched_pcg_plan`` returns a plan: a float64 CSR matrix outside autograd on a device
listed in ``NATIVE_BATCHED_PCG_BY_DEVICE`` whose indices fit 32 bits, a float64 ``(n, k)``
block on that device, and a preconditioner that exports (identity, Jacobi, an incomplete
factorization's triangular pair or a compiled multigrid cycle). The batched loop reads
each matrix once per product or apply for all ``k`` columns (k-wide CSR rows,
substitutions and multigrid cycle), where ``k`` native single-column solves read it ``k``
times, and its column ``j`` is bitwise the native single-column loop on ``B[:, j]`` without a
stopping test.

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
from typing import TYPE_CHECKING, Protocol, assert_never, runtime_checkable

import torch

from torchalg.deflation import DeflatedOperator, Deflation
from torchalg.models.execution import NativeApply, TorchReason
from torchalg.multigrid.hierarchy import Compiled, Refused, TorchCycle
from torchalg.preconditioners.base import Identity, Preconditioner
from torchalg.strategies.convergence import CombinedToleranceCriterion, IConvergenceCriterion
from torchalg.strategies.direction import DirectionStrategy, TwoTermRecurrenceStrategy
from torchalg.strategies.norms import euclidean_norm
from torchalg.utils import native

if TYPE_CHECKING:
    from torchalg.multigrid.hierarchy import CycleForm


@runtime_checkable
class ExportsPcgPreconditioner(Protocol):
    """A preconditioner the native PCG loop can apply itself."""

    def native_pcg_preconditioner(self) -> native.PcgPreconditioner | None:
        """The loop's copy of this preconditioner, or ``None`` when it does not qualify."""
        ...


@runtime_checkable
class HasCycleForm(Protocol):
    """A preconditioner whose apply is one multigrid cycle (``AMGPreconditioner``)."""

    def cycle_form(self) -> CycleForm:
        """How its cycle runs: ``Compiled``, ``TorchCycle`` or ``Refused``."""
        ...


def _cycle_export(form: CycleForm) -> native.PcgPreconditioner | TorchReason:
    """The native loop's form of a cycle, or why it has none.

    The shared cycle decides the contract on the hierarchy's own finest matrix and
    re-decides it after every move and load, so a ``TorchCycle`` meets an on-contract solve
    only when the preconditioner was set up off the contract (another dtype or device,
    autograd): ``PRECONDITIONER_OFF_CONTRACT``. ``Refused`` is ``NO_EXPORT``.
    """
    match form:
        case Compiled(cycle=compiled):
            export = (
                compiled.native_pcg_preconditioner()
                if isinstance(compiled, ExportsPcgPreconditioner)
                else None
            )
            return TorchReason.NO_EXPORT if export is None else export
        case TorchCycle():
            return TorchReason.PRECONDITIONER_OFF_CONTRACT
        case Refused():
            return TorchReason.NO_EXPORT
        case unreachable:
            assert_never(unreachable)


def preconditioner_export(
    preconditioner: Preconditioner,
) -> native.PcgPreconditioner | TorchReason:
    """The native loop's form of ``preconditioner``, or why the loop cannot apply it.

    Args:
        preconditioner (Preconditioner): The solver's preconditioner.

    Returns:
        native.PcgPreconditioner | TorchReason: Its export, else ``NO_EXPORT`` or, for a
            multigrid cycle set up off the contract, ``PRECONDITIONER_OFF_CONTRACT``.
    """
    if type(preconditioner) is Identity:
        return native.PcgIdentity()
    if isinstance(preconditioner, ExportsPcgPreconditioner):
        export = preconditioner.native_pcg_preconditioner()
        return TorchReason.NO_EXPORT if export is None else export
    if isinstance(preconditioner, HasCycleForm):
        return _cycle_export(preconditioner.cycle_form())
    return TorchReason.NO_EXPORT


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


@dataclass(frozen=True, slots=True)
class BatchedPcgPlan:
    """Everything the native batched loop takes besides the block and iteration count."""

    matrix: torch.Tensor
    preconditioner: native.PcgPreconditioner


@dataclass(frozen=True, slots=True)
class NativeBatchedPcg:
    """A device's native batched loop: the final iterate, or every step's residual and iterate."""

    solve: Callable[[torch.Tensor, torch.Tensor, native.PcgPreconditioner, int], torch.Tensor]
    trace: Callable[
        [torch.Tensor, torch.Tensor, native.PcgPreconditioner, int],
        tuple[torch.Tensor, torch.Tensor],
    ]


NATIVE_BATCHED_PCG_BY_DEVICE: Mapping[str, NativeBatchedPcg] = MappingProxyType(
    {"cpu": NativeBatchedPcg(solve=native.pcg_block, trace=native.pcg_block_trace)}
)
"""Device types with a native batched PCG loop; an unlisted device keeps the torch loop."""


def _native_operand(tensor: torch.Tensor, device: torch.device) -> bool:
    return tensor.device == device and native.eligible(tensor)


def _native_vector(tensor: torch.Tensor | None, b: torch.Tensor) -> bool:
    """``tensor`` absent, or shaped as ``b`` and native on its device."""
    if tensor is None:
        return True
    if tensor.shape != b.shape:
        return False
    return _native_operand(tensor, b.device)


def _loop_refusal(
    direction_strategy: DirectionStrategy,
    criterion: CombinedToleranceCriterion,
) -> TorchReason | None:
    """Why the native loop cannot run this iteration and stopping test, or ``None``."""
    if type(direction_strategy) is not TwoTermRecurrenceStrategy:
        return TorchReason.DIRECTION_STRATEGY
    if criterion.norm is not euclidean_norm:
        return TorchReason.CRITERION_NORM
    return None


def _operands_refusal(
    matrix: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor | None,
    x_exact: torch.Tensor | None,
) -> TorchReason | None:
    """Why the native loop cannot take these operands, or ``None``."""
    if matrix.device.type not in NATIVE_PCG_BY_DEVICE:
        return TorchReason.DEVICE
    if not (
        _native_operand(b, matrix.device) and _native_vector(x0, b) and _native_vector(x_exact, b)
    ):
        return TorchReason.OPERANDS
    return None


def _deflation_refusal(deflation: Deflation, b: torch.Tensor) -> TorchReason | None:
    """Why the native loop cannot project with ``deflation``, or ``None``."""
    operands = (deflation.operator_basis, deflation.basis, deflation.coarse_factor)
    if not all(_native_operand(t, b.device) for t in operands):
        return TorchReason.DEFLATION
    return None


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


def on_native_contract(operator: object, *vectors: torch.Tensor | None) -> bool:
    """Whether a solve with ``operator`` and ``vectors`` is on the native contract.

    A ``DeflatedOperator`` counts with its matrix and its deflation's tensors, so a float32
    deflation keeps the torch loop. A matvec callable is never on the contract: its matrix is
    not visible here.

    Args:
        operator (object): The system operator, a matvec callable or a deflated operator.
        *vectors (torch.Tensor | None): The solve's other tensor operands (``b``, ``x0``,
            ``x_exact``, a block).

    Returns:
        bool: ``True`` when the operator and every vector are float64 CPU operands outside
            autograd.
    """
    if isinstance(operator, DeflatedOperator):
        deflation = operator.deflation
        vectors = (*vectors, deflation.operator_basis, deflation.basis, deflation.coarse_factor)
        operator = operator.matrix
    return isinstance(operator, torch.Tensor) and native.native_contract(operator, *vectors)


def pcg_plan(
    *,
    direction_strategy: DirectionStrategy,
    criterion: IConvergenceCriterion,
    x_exact: torch.Tensor | None,
    preconditioner: Preconditioner,
    matrix: object,
    b: torch.Tensor,
    x0: torch.Tensor | None,
) -> PcgPlan | TorchReason:
    """The native loop's plan for this solve, or the reason to run the torch loop.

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
        PcgPlan | TorchReason: The plan when every condition of the module docstring holds,
            else the first condition that fails.
    """
    deflation = None
    if isinstance(matrix, DeflatedOperator):
        deflation, matrix = matrix.deflation, matrix.matrix
    if not isinstance(criterion, CombinedToleranceCriterion):
        return TorchReason.CRITERION_NOT_COMBINED
    if not isinstance(matrix, torch.Tensor):
        return TorchReason.CALLABLE_OPERATOR
    refusal = _loop_refusal(direction_strategy, criterion) or _operands_refusal(
        matrix, b, x0, x_exact
    )
    if refusal is not None:
        return refusal
    if deflation is not None and (refusal := _deflation_refusal(deflation, b)) is not None:
        return refusal
    narrowed = native.csr_operand(matrix)
    if narrowed is None:
        return TorchReason.CSR_OPERAND
    export = preconditioner_export(preconditioner)
    if isinstance(export, TorchReason):
        return export
    return PcgPlan(narrowed, b, x0, export, criterion.rtol, criterion.atol, x_exact, deflation)


def _block_unsupported(matrix: torch.Tensor, b: torch.Tensor) -> TorchReason | None:
    """Why the native batched loop cannot take this matrix and block, or ``None``."""
    if matrix.device.type not in NATIVE_BATCHED_PCG_BY_DEVICE:
        return TorchReason.DEVICE
    if b.ndim != 2 or not _native_operand(b, matrix.device):
        return TorchReason.OPERANDS
    return None


def batched_pcg_plan(
    *, matrix: object, b: torch.Tensor, preconditioner: Preconditioner
) -> BatchedPcgPlan | TorchReason:
    """The native batched loop's plan, or the reason to run the torch loop.

    Args:
        matrix (object): The system operator.
        b (torch.Tensor): The ``(n, k)`` right-hand-side block.
        preconditioner (Preconditioner): The solver's preconditioner.

    Returns:
        BatchedPcgPlan | TorchReason: The plan when every condition of the module docstring
            holds, else the first condition that fails.
    """
    if not isinstance(matrix, torch.Tensor):
        return TorchReason.CALLABLE_OPERATOR
    if (refusal := _block_unsupported(matrix, b)) is not None:
        return refusal
    narrowed = native.csr_operand(matrix)
    if narrowed is None:
        return TorchReason.CSR_OPERAND
    export = preconditioner_export(preconditioner)
    if isinstance(export, TorchReason):
        return export
    return BatchedPcgPlan(narrowed, export)


def solve_batched_plan(plan: BatchedPcgPlan, b: torch.Tensor, iterations: int) -> torch.Tensor:
    """The iterate after ``iterations`` steps of ``plan``'s device loop.

    Args:
        plan (BatchedPcgPlan): A plan from ``batched_pcg_plan``.
        b (torch.Tensor): The ``(n, k)`` block the plan was made for.
        iterations (int): Exact number of iterations.

    Returns:
        torch.Tensor: The ``(n, k)`` iterate.
    """
    loop = NATIVE_BATCHED_PCG_BY_DEVICE[plan.matrix.device.type]
    return loop.solve(plan.matrix, b, plan.preconditioner, iterations)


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
