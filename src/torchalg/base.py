"""Template-method base for torch-native iterative solvers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch

from torchalg.models.execution import (
    ExecutionReport,
    LoopPolicy,
    LoopReport,
    NativeApply,
    NativeLoop,
    NativeLoopUnavailable,
    PlacementDecision,
    PlacementSource,
    TorchLoop,
    TorchReason,
)
from torchalg.models.protocols import HasEnergyDecrement, HasVectors
from torchalg.models.result import SolverResult
from torchalg.models.state import SolverState
from torchalg.monitoring import IterationHistory, TraceMode
from torchalg.placement import choose_device, placement_problem
from torchalg.preconditioners.base import Preconditioner, PreconditionerContext
from torchalg.strategies.convergence import IConvergenceCriterion
from torchalg.strategies.norms import euclidean_norm
from torchalg.utils.csr_index import compact_csr_indices
from torchalg.utils.grad_mode import inference_unless_differentiable
from torchalg.utils.validation import validate_matrix, validate_rhs_vector

DEFAULT_RTOL = 1e-6
DEFAULT_ATOL = 1e-14

type LinearSystemOperator = Callable[[torch.Tensor], torch.Tensor] | torch.Tensor


@dataclass(frozen=True, slots=True)
class NativeFinal[S]:
    """A loop that ran whole in the extension: its final state and the apply it ran."""

    state: S
    apply: NativeApply


@dataclass(frozen=True, slots=True)
class NativeRefusal:
    """The native loop refused a solve on the native contract: an error, not a torch run."""

    reason: TorchReason


type NativeAttempt[S] = NativeFinal[S] | NativeRefusal | TorchLoop
"""What ``_native_final_state`` returns: the finished native run, a refusal that raises, or
the torch loop's reason for a solve off the native contract."""


class IterativeSolverBase[S: SolverState](ABC):
    """Abstract base class for iterative solvers using template method."""

    def __init__(
        self,
        *,
        iteration_history: IterationHistory | None = None,
        trace_mode: TraceMode = TraceMode.MINIMAL,
        loop: LoopPolicy = LoopPolicy.AUTO,
    ) -> None:
        """Initialize common solver monitoring configuration.

        ``self.iteration_history`` is always a real ``IterationHistory`` object,
        never ``None``. When ``None`` is passed (e.g., direct solver construction),
        a new instance is created with ``mode=TraceMode.DISABLED`` to preserve
        the no-op behavior that ``.log_iteration()`` enforces for disabled mode.
        This invariant eliminates the need for None checks elsewhere.
        """
        self.iteration_history = (
            iteration_history
            if iteration_history is not None
            else IterationHistory(mode=TraceMode.DISABLED)
        )
        self.trace_mode = trace_mode
        self.loop = loop

    def solve(
        self,
        A: LinearSystemOperator,
        b: torch.Tensor,
        x0: torch.Tensor | None = None,
        *,
        rtol: float | None = None,
        atol: float | None = None,
        maxiter: int | None = None,
        differentiable: bool = False,
        device: torch.device | None = None,
        loop: LoopPolicy | None = None,
    ) -> tuple[torch.Tensor, SolverResult]:
        """Solve ``A x = b`` using the concrete iterative method.

        ``A``/``b``/``x0`` (and any ``nn.Module``-based preconditioner) are
        moved to one device. A system matrix already on an accelerator keeps
        its device; a CPU-resident one goes where
        :func:`torchalg.placement.choose_device` expects it to pay (CUDA only
        for large enough, non-sequential problems). A caller solving many
        times on the GPU should therefore move ``A`` there once: a CPU ``A``
        that the policy sends to CUDA is copied host-to-device on every
        solve. The returned solution
        and ``SolverResult`` stay on that same device rather than being
        forced back to CPU — callers needing NumPy interop already convert
        explicitly (``.detach().cpu().numpy()``), and forcing a transfer
        here would be a wasted round-trip for callers chaining further GPU
        work.

        Args:
            A: System matrix, or a callable computing ``A @ v``.
            b: Right-hand side, shape ``(n,)``.
            x0: Initial guess; defaults to the zero vector.
            rtol: Relative residual tolerance; defaults to
                :data:`DEFAULT_RTOL`.
            atol: Absolute residual tolerance; defaults to
                :data:`DEFAULT_ATOL`.
            maxiter: Maximum iterations; defaults to ``10 * n``.
            differentiable: When ``False`` (default), the whole solve runs
                under ``torch.inference_mode()`` — most callers use a
                frozen preconditioner and never need gradients through the
                solve, so tracking autograd by default only builds graphs
                nobody uses. Set ``True`` to keep normal autograd tracking,
                e.g. to backpropagate through an unrolled solve.
            device: Overrides the automatic choice when given. The
                convergence check pulls a Python flag off the residual every
                iteration, which forces a blocking device sync, so a GPU only
                pays for large enough systems; the cost policy already keeps
                small and sweep-bound CPU-resident solves on the CPU.
            loop: Which loop may run; ``None`` uses the solver's own policy
                (``AUTO`` unless constructed otherwise). ``NATIVE`` raises
                :class:`~torchalg.models.execution.NativeLoopUnavailable` when the native
                loop cannot take the solve, ``TORCH`` skips the native plan.
                ``SolverResult.execution`` reports what ran.

        Raises:
            NativeLoopUnavailable: ``loop`` is ``NATIVE`` and the native plan refused.
        """
        policy = self.loop if loop is None else loop
        with inference_unless_differentiable(differentiable):
            self._validate_system(A, b, x0)
            placement = self._decide_placement(A, b, device)
            A, b, x0 = self._place_on_device(A, b, x0, device=placement.device)

            rtol_eff = DEFAULT_RTOL if rtol is None else rtol
            atol_eff = DEFAULT_ATOL if atol is None else atol
            maxiter_eff = 10 * b.numel() if maxiter is None else maxiter
            linear_op = self._prepare_operator(A)

            attempt = self._attempt_native(A, b, x0, maxiter_eff, policy)
            loop_report: LoopReport
            if isinstance(attempt, NativeFinal):
                state = attempt.state
                loop_report = NativeLoop(attempt.apply)
            else:
                state = self._torch_final_state(linear_op, b, x0, rtol_eff, atol_eff, maxiter_eff)
                loop_report = attempt

            if not isinstance(state, HasVectors):
                # Internal invariant check, not caller input validation - the loop
                # above must always leave state satisfying HasVectors; RuntimeError
                # is correct here, not TypeError (TRY004 doesn't distinguish the two).
                raise RuntimeError("Final solution not found in state")  # noqa: TRY004

            execution = ExecutionReport(placement=placement, loop=loop_report)
            result = self._build_result(
                state, rtol_eff, atol_eff, maxiter=maxiter_eff, execution=execution
            )
            return state.u, result

    def check_convergence(
        self,
        residual: torch.Tensor,
        rhs_norm: torch.Tensor | float,
        criterion: IConvergenceCriterion,
    ) -> bool:
        """Delegate convergence checking to the injected criterion.

        Args:
            residual (torch.Tensor): Current residual vector.
            rhs_norm (torch.Tensor | float): Norm of the RHS vector (0-d tensor or float).
            criterion (IConvergenceCriterion): Convergence criterion.

        Returns:
            bool: True if converged, False otherwise.
        """
        return criterion.has_converged(residual, rhs_norm)

    def _check_convergence_with_criterion(
        self,
        state: S,
        criterion: IConvergenceCriterion,
    ) -> bool:
        """Check convergence for states that expose residual vectors.

        ``state.residual_norm`` is always the Euclidean norm of ``state.r``
        (``_iterate_step`` computes it that way unconditionally). When the
        criterion's own norm is that same default, its convergence check is
        answered directly from the already-known value instead of calling
        ``criterion.has_converged(state.r, ...)``, which would recompute
        ``||state.r||`` from the tensor. While both paths now cost one device
        sync (since norms return tensors natively), the fast path still avoids
        computing ``torch.linalg.norm`` on the same residual vector twice
        (once in ``_iterate_step`` to populate ``state.residual_norm``, and
        again via ``criterion.norm(state.r)`` in the slow path), saving real
        compute even though the sync cost is identical. A criterion using any
        other norm (e.g. the A-norm) still takes the tensor path, since only
        the Euclidean case matches what ``state.residual_norm`` holds.
        """
        if not isinstance(state, HasVectors):
            return False
        if criterion.norm is euclidean_norm:
            return criterion.has_converged_from_norm(state.residual_norm, state.rhs_norm)
        return self.check_convergence(state.r, state.rhs_norm, criterion)

    def _validate_system(
        self,
        A: LinearSystemOperator,
        b: torch.Tensor,
        x0: torch.Tensor | None,
    ) -> None:
        """Validate system dimensions and finiteness."""
        if b.ndim != 1:
            raise ValueError(f"b must be 1D vector, got shape {tuple(b.shape)}")
        validate_rhs_vector(b)

        if isinstance(A, torch.Tensor):
            validate_matrix(A)
            if A.shape[0] != b.shape[0]:
                raise ValueError(f"A shape {tuple(A.shape)} incompatible with b {tuple(b.shape)}")

        if x0 is not None:
            validate_rhs_vector(x0)
            if x0.shape != b.shape:
                raise ValueError(f"x0 shape {tuple(x0.shape)} != b shape {tuple(b.shape)}")

    def _place_on_device(
        self,
        A: LinearSystemOperator,
        b: torch.Tensor,
        x0: torch.Tensor | None,
        *,
        device: torch.device | None = None,
    ) -> tuple[LinearSystemOperator, torch.Tensor, torch.Tensor | None]:
        """Move the system and preconditioner onto the given or autodetected device.

        Callers who pass no ``device`` keep a system matrix that already lives
        on an accelerator where it is; a CPU-resident one gets the cost-based
        choice of :func:`torchalg.placement.choose_device`: CUDA only where
        the GPU is expected to beat the CPU for this matrix size and
        preconditioner (a sequential-sweep preconditioner such as IC(0) stays
        on the CPU, small sparse systems stay on the CPU). Passing an explicit
        ``device`` opts out of both rules. With a matvec callable for ``A`` the
        operands stay on ``b``'s device, since the callable's own device is
        not visible here. A CSR matrix that does not require grad gets int32
        indices (``compact_csr_indices``) before the move, which halves the
        index bytes of a host-to-device copy; ``_prepare_operator``'s own
        narrowing is then a no-op. ``A``/``b``/``x0`` are moved first since a failed
        ``.to()`` on a local variable leaves nothing mutated;
        ``self.preconditioner`` is moved last since ``nn.Module.to()``
        mutates its buffers in place and could otherwise be left half-moved
        by a failure moving the (usually larger) system tensors. A matvec
        callable for ``A`` is left untouched — its device is the caller's
        responsibility, since torchalg cannot reach inside an opaque
        closure.

        Args:
            A (LinearSystemOperator): System matrix or matvec callable.
            b (torch.Tensor): RHS vector.
            x0 (torch.Tensor | None): Optional initial guess.
            device (torch.device | None): Explicit target device; ``None``
                keeps an accelerator-resident matrix in place and otherwise
                chooses by cost via :func:`torchalg.placement.choose_device`.

        Returns:
            tuple[LinearSystemOperator, torch.Tensor, torch.Tensor | None]:
                ``A``, ``b``, ``x0`` moved onto the resolved device.
        """
        preconditioner = getattr(self, "preconditioner", None)
        device = self._decide_placement(A, b, device).device
        if isinstance(A, torch.Tensor):
            # Narrowed before the move, so a host-to-device copy carries half the index bytes.
            A = (A if A.requires_grad else compact_csr_indices(A)).to(device)
        b = b.to(device)
        if x0 is not None:
            x0 = x0.to(device)
        if isinstance(preconditioner, torch.nn.Module):
            preconditioner.to(device)
        return A, b, x0

    def _decide_placement(
        self, A: LinearSystemOperator, b: torch.Tensor, device: torch.device | None
    ) -> PlacementDecision:
        """The device of a solve and who chose it: the caller's ``device`` or the policy."""
        if device is not None:
            return PlacementDecision(device, PlacementSource.CALLER)
        return self._resolve_device(A, b, getattr(self, "preconditioner", None))

    @staticmethod
    def _resolve_device(
        A: LinearSystemOperator, b: torch.Tensor, preconditioner: object
    ) -> PlacementDecision:
        """Placement of a solve called without an explicit ``device``.

        A matvec callable keeps ``b``'s device. A system matrix already on an
        accelerator keeps its device: moving it to the CPU would copy it back
        on every solve. Only a CPU-resident matrix goes to the cost policy.
        """
        if not isinstance(A, torch.Tensor):
            return PlacementDecision(b.device, PlacementSource.RESIDENT)
        if A.device.type != "cpu":
            return PlacementDecision(A.device, PlacementSource.RESIDENT)
        device = choose_device(placement_problem(A, preconditioner))
        return PlacementDecision(device, PlacementSource.POLICY)

    def _prepare_operator(self, A: LinearSystemOperator) -> Callable[[torch.Tensor], torch.Tensor]:
        """Wrap dense tensors and callables behind a matvec callable.

        Cost:
            A CSR system matrix is applied through int32 indices when they
            address it (``compact_csr_indices``): the CPU sparse BLAS works on
            32-bit indices, so with int64 ones every ``A @ v`` first copies and
            narrows both index arrays, about 8% of one iteration at lap2d
            ``n = 10 000``. The narrowing costs ``O(n + nnz)`` once per solve and
            reuses the values tensor; the caller's matrix is not modified. A
            matrix that requires grad keeps its own tensor, so the autograd
            graph is not rebuilt. Dense, COO and callable operators are
            untouched.
        """
        if callable(A):
            return cast(Callable[[torch.Tensor], torch.Tensor], A)

        matrix = A if A.requires_grad else compact_csr_indices(A)

        def _matvec(vector: torch.Tensor) -> torch.Tensor:
            return matrix @ vector

        return _matvec

    def _torch_final_state(
        self,
        linear_op: Callable[[torch.Tensor], torch.Tensor],
        b: torch.Tensor,
        x0: torch.Tensor | None,
        rtol: float,
        atol: float,
        maxiter: int,
    ) -> S:
        """Run the iteration loop in torch, logging every state, and return the last."""
        state = self._initialize_state(linear_op, b, x0, maxiter=maxiter)
        self._log_state(state)
        while not self._check_stopping(state, rtol, atol, maxiter):
            state = self._iterate_step(linear_op, state)
            self._log_state(state)
        return state

    def _attempt_native(
        self,
        A: LinearSystemOperator,
        b: torch.Tensor,
        x0: torch.Tensor | None,
        maxiter: int,
        policy: LoopPolicy,
    ) -> NativeFinal[S] | TorchLoop:
        """Apply the loop policy around ``_native_final_state``.

        Raises:
            NativeLoopUnavailable: The native loop refused a solve on the native contract,
                or ``NATIVE`` was requested and the solve runs torch.
        """
        if policy is LoopPolicy.TORCH:
            return TorchLoop(TorchReason.FORCED)
        attempt = self._native_final_state(A, b, x0, maxiter)
        if isinstance(attempt, NativeRefusal):
            raise NativeLoopUnavailable(attempt.reason)
        if policy is LoopPolicy.NATIVE and isinstance(attempt, TorchLoop):
            raise NativeLoopUnavailable(attempt.reason)
        return attempt

    def _native_final_state(
        self,
        A: LinearSystemOperator,
        b: torch.Tensor,
        x0: torch.Tensor | None,
        maxiter: int,
    ) -> NativeAttempt[S]:
        """The final state of a loop run whole in the extension, or why torch must run.

        Called after placement with the placed operands. An override that returns a
        ``NativeFinal`` has logged every iteration itself.
        """
        del A, b, x0, maxiter
        return TorchLoop(TorchReason.NO_NATIVE_LOOP)

    @abstractmethod
    def _initialize_state(
        self,
        linear_op: Callable[[torch.Tensor], torch.Tensor],
        b: torch.Tensor,
        x0: torch.Tensor | None,
        maxiter: int | None = None,
    ) -> S:
        """Initialize solver state before the iteration loop."""

    @abstractmethod
    def _iterate_step(
        self,
        linear_op: Callable[[torch.Tensor], torch.Tensor],
        state: S,
    ) -> S:
        """Execute one solver iteration."""

    @abstractmethod
    def _check_stopping(
        self,
        state: S,
        rtol: float,
        atol: float,
        maxiter: int,
    ) -> bool:
        """Return whether the solver should stop."""

    @abstractmethod
    def _build_result(
        self,
        state: S,
        rtol: float,
        atol: float,
        maxiter: int | None = None,
        *,
        execution: ExecutionReport,
    ) -> SolverResult:
        """Build the final solver result."""

    def _log_state(self, state: S) -> None:
        """Log continuous iteration telemetry if enabled.

        ``self.iteration_history`` is always a real object (never None);
        its own ``log_iteration()`` method has the guard that makes
        ``TraceMode.DISABLED`` a no-op.
        """
        residual = None
        solution = None
        direction = None
        needs_error_norm = self.iteration_history.x_exact is not None
        if isinstance(state, HasVectors) and (
            self.trace_mode == TraceMode.FULL or needs_error_norm
        ):
            residual = state.r
            solution = state.u
        if self.trace_mode == TraceMode.FULL and isinstance(state, HasVectors):
            direction = state.d

        energy_decrement = None
        if isinstance(state, HasEnergyDecrement):
            energy_decrement = state.energy_decrement

        # residual_norm/energy_decrement may be 0-d tensors here; passed through
        # unconverted since ScalarHistory.add() already casts to float internally
        # (monitoring/storage.py) — converting here too would be a second,
        # redundant device sync for the same value.
        self.iteration_history.log_iteration(
            residual_norm=state.residual_norm,
            residual=residual,
            solution=solution,
            direction=direction,
            energy_decrement=energy_decrement,
        )

    def _apply_preconditioner(
        self,
        preconditioner: Preconditioner,
        residual: torch.Tensor,
        state: SolverState,
    ) -> torch.Tensor:
        """Apply preconditioner with a uniform context object."""
        context = PreconditionerContext(
            iteration=state.iteration,
            residual_norm=state.residual_norm,
            rhs_norm=state.rhs_norm,
        )
        result = preconditioner.apply(residual, context)
        if result.shape != residual.shape:
            raise ValueError(
                f"Preconditioner output shape {tuple(result.shape)} != input "
                f"{tuple(residual.shape)}"
            )
        return result.to(dtype=residual.dtype, device=residual.device)

    def _extract_histories_from_iteration_history(
        self,
        rhs_norm: float,
    ) -> tuple[
        tuple[float, ...] | None,
        tuple[float, ...] | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        tuple[float, ...] | None,
        tuple[float, ...] | None,
    ]:
        """Extract result histories from the configured iteration history.

        ``self.iteration_history`` is always a real object; when disabled,
        ``log_iteration()`` ensures these histories stay empty.
        """
        empty_result = (None, None, None, None, None, None, None)

        residual_history_abs = tuple(self.iteration_history.residual_norms.to_list())
        if not residual_history_abs:
            return empty_result

        if rhs_norm > 0:
            residual_history_rel = tuple(value / rhs_norm for value in residual_history_abs)
        else:
            residual_history_rel = residual_history_abs

        residual_vectors = None
        if self.iteration_history.residuals is not None:
            residual_vectors = self.iteration_history.residuals.to_tensor()

        solution_vectors = None
        if self.iteration_history.solutions is not None:
            solution_vectors = self.iteration_history.solutions.to_tensor()

        direction_vectors = None
        if self.iteration_history.directions is not None:
            direction_vectors = self.iteration_history.directions.to_tensor()

        error_history_a_norm = tuple(self.iteration_history.error_norms.to_list()) or None
        energy_decrements = tuple(self.iteration_history.energy_decrements.to_list()) or None

        return (
            residual_history_abs,
            residual_history_rel,
            residual_vectors,
            solution_vectors,
            direction_vectors,
            error_history_a_norm,
            energy_decrements,
        )
