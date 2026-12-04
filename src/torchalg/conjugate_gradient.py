"""Conjugate Gradient solver family.

``ConjugateGradientSolver`` is a single template-method CG loop
(``IterativeSolverBase``, see ``base.py``) parameterized by a
``DirectionStrategy``: ``PCGSolver`` plugs in the standard two-term
recurrence, ``FCGSolver`` plugs in explicit A-conjugacy orthogonalization.
Both share the same per-iteration update (``_iterate_step``) -
``w = M^{-1}r``, ``d = strategy(w)``, ``q = A d``,
``alpha = (r, w) / (d, q)``, then the standard CG state update - only the
direction computation differs. See ``factories.py``'s ``pcg()``/
``flexible_cg()`` for the public entry points and full algorithm writeups.

References:
    - Hestenes, M.R. & Stiefel, E. (1952). Methods of Conjugate Gradients
      for Solving Linear Systems. J. Res. Natl. Bur. Stand. 49(6), 409-436.
    - Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed.
      SIAM. Ch. 6, Ch. 9.
    - Notay, Y. (2000). Flexible Conjugate Gradients. SIAM J. Sci. Comput.
      22(4), 1444-1460.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import IntEnum, StrEnum
from typing import assert_never

import torch

from torchalg._native_pcg import PcgPlan, native_apply, pcg_plan, run_pcg_plan
from torchalg.base import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    IterativeSolverBase,
    LinearSystemOperator,
    NativeAttempt,
    NativeFinal,
    NativeRefusal,
)
from torchalg.models.diagnostics import TerminationDiagnostics
from torchalg.models.execution import (
    DesignatedReason,
    ExecutionReport,
    LoopPolicy,
    RefusalReason,
    TorchLoop,
)
from torchalg.models.history import DirectionHistory
from torchalg.models.result import SolverResult
from torchalg.models.state import CGState, SolverState
from torchalg.monitoring import GivenNorm, IterationHistory
from torchalg.preconditioners.base import (
    Identity,
    Preconditioner,
    require_fixed_preconditioner,
)
from torchalg.strategies.convergence import (
    CombinedToleranceCriterion,
    IConvergenceCriterion,
)
from torchalg.strategies.direction import (
    CompositeDirectionStrategy,
    DirectionStrategy,
    OrthogonalizationDirectionStrategy,
    TwoTermRecurrenceStrategy,
)
from torchalg.strategies.norms import euclidean_norm
from torchalg.strategies.orthogonalization import (
    OrthogonalizationReport,
    OrthogonalizationStrategy,
)
from torchalg.utils import native
from torchalg.utils.cg_kernels import cg_update, inner
from torchalg.utils.numerics import is_finite, pair_is_finite, read_flags, stable_dot_product
from torchalg.utils.validation import check_solution_validity, describe_breakdown_reason

ZERO_RHS_NORM = 1e-14
"""A right-hand-side norm at or below this counts as zero: the residual is then not normalised."""


class StoppingCriterion(StrEnum):
    """Why a CG solve stopped; the string value is what ``SolverResult.stopping_criterion`` holds."""

    CONVERGED = "converged"
    BREAKDOWN = "breakdown"
    MAX_ITER = "max_iter"
    STOPPED = "stopped"


class InfoCode(IntEnum):
    """SciPy-style status codes of a solve that did not hit the iteration limit.

    Hitting the limit reports ``maxiter`` itself, so it has no member.
    """

    BREAKDOWN = -1
    CONVERGED = 0
    NOT_CONVERGED = 1


def _record_first_breakdown(
    recorded: torch.Tensor | None,
    flag: torch.Tensor | None,
    iteration: int,
) -> torch.Tensor | None:
    """Fold this iteration's breakdown ``flag`` into the running first-breakdown record.

    Pure device-side ``where`` so the solve loop never synchronizes on it and
    never accumulates a per-iteration list. ``recorded`` holds ``0`` until a
    flag fires, then stays at that first 1-based iteration.
    """
    if flag is None:
        return recorded
    if recorded is None:
        recorded = torch.zeros((), dtype=torch.int64, device=flag.device)
    return torch.where(flag & (recorded == 0), iteration, recorded)


def _resolve_first_breakdown(recorded: torch.Tensor | None) -> int | None:
    """Read the first-breakdown record once, at the end of the solve."""
    if recorded is None:
        return None
    iteration = int(recorded)
    return iteration if iteration > 0 else None


def _read_norms(
    residual_norm: torch.Tensor | float, rhs_norm: torch.Tensor | float
) -> tuple[float, float]:
    """Read the final residual and right-hand-side norms as floats, once.

    Two tensors come back stacked in one host transfer instead of one
    synchronization each. Both are detached first, so ``tolist()`` reads
    plain values.
    """
    if isinstance(residual_norm, torch.Tensor) and isinstance(rhs_norm, torch.Tensor):
        residual, rhs = torch.stack([residual_norm.detach(), rhs_norm.detach()]).tolist()
        return residual, rhs
    return _as_float(residual_norm), _as_float(rhs_norm)


def _as_float(value: torch.Tensor | float) -> float:
    """``value`` as a Python float, detached first if it is a tensor."""
    return float(value.detach()) if isinstance(value, torch.Tensor) else value


@dataclass(frozen=True, slots=True)
class _StateUpdate:
    """The vectors and scalars one CG step derives from ``(r, w)``, ``d``, ``q`` and ``(d, q)``."""

    energy_decrement: torch.Tensor
    u: torch.Tensor
    r: torch.Tensor
    residual_norm: torch.Tensor


@dataclass(frozen=True, slots=True)
class _SafeStep:
    """One CG step recomputed with overflow-safe dot products."""

    rw: torch.Tensor
    d: torch.Tensor
    ortho_report: OrthogonalizationReport | None
    q: torch.Tensor
    curvature: torch.Tensor
    update: _StateUpdate
    converged: bool


class ConjugateGradientSolver(IterativeSolverBase[CGState]):
    """Common CG iteration engine parameterized by a direction strategy."""

    def __init__(
        self,
        direction_strategy: DirectionStrategy,
        preconditioner: Preconditioner | None = None,
        convergence_criterion: IConvergenceCriterion | None = None,
        iteration_history: IterationHistory | None = None,
        loop: LoopPolicy = LoopPolicy.AUTO,
    ) -> None:
        """Initialize CG solver."""
        self.direction_strategy = direction_strategy
        self._preconditioner = preconditioner or Identity()
        self.convergence_criterion = convergence_criterion or CombinedToleranceCriterion(
            rtol=DEFAULT_RTOL,
            atol=DEFAULT_ATOL,
        )
        super().__init__(iteration_history=iteration_history, loop=loop)

    @property
    def preconditioner(self) -> Preconditioner:
        """The ``M^{-1}`` applied to every residual (``Identity`` when none was given)."""
        return self._preconditioner

    def _initialize_state(
        self,
        linear_op: Callable[[torch.Tensor], torch.Tensor],
        b: torch.Tensor,
        x0: torch.Tensor | None,
        maxiter: int | None = None,
    ) -> CGState:
        """Create iteration-zero CG state.

        Holds the first preconditioned residual ``w_0 = M^{-1} r_0``, the first
        direction ``d_0 = w_0`` and ``q_0 = A d_0``; the first iteration
        consumes them instead of recomputing, so a ``k``-iteration solve costs
        ``k`` preconditioner applies and ``k`` matvecs (``k + 1`` with a
        nonzero ``x0``, whose residual needs ``A x0``).
        """
        if x0 is None:
            # b - A @ 0 == b exactly, so the zero-guess matvec is skipped.
            u = torch.zeros_like(b)
            r = b.clone()
        else:
            u = x0.clone()
            r = b - linear_op(u)
        residual_norm = torch.linalg.norm(r)
        rhs_norm = self.convergence_criterion.norm(b)
        initial_state = SolverState(
            iteration=0,
            converged=False,
            breakdown=False,
            divergence=False,
            residual_norm=residual_norm,
            rhs_norm=rhs_norm,
        )
        w = self._apply_preconditioner(self.preconditioner, r, initial_state)
        d = w.clone()
        q = linear_op(d)
        max_history = self._resolve_history_size(maxiter=maxiter, dimension=b.numel())
        return CGState.create_initial(
            u=u,
            r=r,
            w=w,
            d=d,
            q=q,
            residual_norm=residual_norm,
            rhs_norm=rhs_norm,
            max_history=max_history,
        )

    def _native_final_state(
        self,
        A: LinearSystemOperator,
        b: torch.Tensor,
        x0: torch.Tensor | None,
        maxiter: int,
    ) -> NativeAttempt[CGState]:
        """Run the whole loop in the extension when ``pcg_plan`` accepts the solve.

        The plan's outcome is matched once, here: a ``DesignatedReason`` runs the torch
        loop, a ``RefusalReason`` raises (through ``NativeRefusal``), a plan runs.
        """
        plan = pcg_plan(
            direction_strategy=self.direction_strategy,
            criterion=self.convergence_criterion,
            x_exact=self.iteration_history.x_exact,
            preconditioner=self.preconditioner,
            matrix=A,
            b=b,
            x0=x0,
        )
        match plan:
            case DesignatedReason():
                return TorchLoop(plan)
            case RefusalReason():
                return NativeRefusal(plan)
            case PcgPlan():
                return self._run_plan(plan, b, maxiter)
            case unreachable:
                assert_never(unreachable)

    def _run_plan(self, plan: PcgPlan, b: torch.Tensor, maxiter: int) -> NativeAttempt[CGState]:
        """Run ``plan`` in the extension and log it as the torch loop logs its iterations.

        The extension returns the final vectors and every iteration's residual norm,
        energy decrement and, given ``x_exact``, A-norm error; the state they form goes
        through the same ``_build_result``. A loop that met a non-finite ``(r, w)`` or
        ``(d, q)``, or a non-finite error, refuses (``NATIVE_NON_FINITE``) before logging
        anything.
        """
        rhs_norm = self.convergence_criterion.norm(b)
        run = run_pcg_plan(plan, float(rhs_norm), maxiter)
        if run.is_non_finite:
            return NativeRefusal(RefusalReason.NATIVE_NON_FINITE)
        norms = run.residual_norms.tolist()
        energies: list[float | None] = [None, *run.energy_decrements.tolist()]
        errors: list[GivenNorm | None] = [GivenNorm(e) for e in run.error_norms.tolist()] or [
            None
        ] * len(norms)
        for residual_norm, energy_decrement, error in zip(norms, energies, errors, strict=True):
            self.iteration_history.log_iteration(
                residual_norm=residual_norm,
                energy_decrement=energy_decrement,
                error=error,
            )
        state = CGState(
            iteration=run.iterations,
            converged=run.status is native.PcgStatus.CONVERGED,
            breakdown=False,
            divergence=False,
            residual_norm=run.residual_norms[-1],
            rhs_norm=rhs_norm,
            u=run.x,
            r=run.r,
            w=run.w,
            d=run.d,
            q=run.q,
            direction_history=DirectionHistory.empty(
                max_size=self._resolve_history_size(maxiter=maxiter, dimension=b.numel())
            ),
            rw_prev=torch.tensor(run.rw, dtype=b.dtype),
            energy_decrement=run.energy_decrements[-1] if run.iterations else None,
        )
        return NativeFinal(state, native_apply(plan.preconditioner))

    def _iterate_step(
        self,
        linear_op: Callable[[torch.Tensor], torch.Tensor],
        state: CGState,
    ) -> CGState:
        """Execute one unified CG iteration.

        The first iteration (``state.iteration == 0``) reuses the
        preconditioned residual and ``q = A d`` that ``_initialize_state``
        already computed from the same ``r``; the direction strategy is still
        invoked so its per-iteration bookkeeping (e.g. the periodic-restart
        window counter) advances identically, and by contract returns a copy
        of ``w`` at iteration 0.

        Cost:
            Symbols: ``z = nnz`` (``n^2`` dense), ``m`` the largest row count, ``V = 8`` bytes
            per ``float64``, ``w`` the index width; beyond the preconditioner apply, the
            direction strategy and the matvec ``A d``, one step runs two plain dots, two fused
            ``addcmul`` updates (one launch and one temporary fewer each than
            multiply-then-add), one residual norm and one packed host read of the finiteness
            flag of the dot pair, ANDed with the orthogonalization's projection flag
            (``OrthogonalizationReport.projections_finite``), together with the stopping test
            (one synchronization where a read per flag took three for FCG). The ``(r, w)``
            and ``(d, q)`` values and the projections are consumed unchecked until that read,
            so a non-finite one sends the iteration through ``_recompute_overflow_safe`` (the
            ``stable_dot_product`` rescaled path) and a second stopping read; the results of
            both paths agree to rounding. The stopping test is folded into
            ``state.converged`` only for the Euclidean norm, whose value is already in hand.

            No setup of its own (``W = 0``, ``Q = 0``, ``D = 0``, ``L = 0``, ``S = 0``); the
            caller initialises the state once.

            Iteration:
                ``W = 2 z + 12 n`` (SpMV, two dots, three vector updates, one norm), ``Q = z (V + w)
                + (n + 1) w + 16 V n``, the SpMV bytes ``z (V + w) + (n + 1) w + 2 V n`` plus ``14 V
                n`` of vector passes (two dots at ``2 V n``, three fused updates at ``3 V n`` and
                one norm at ``V n``), ``D = 3 (ceil(log2 n) + 1) + ceil(log2 m) + 1 + O(1)`` (two
                dots and the norm are reductions, the SpMV a row reduction, the scalar algebra a
                constant chain), ``S = 1`` (the packed read; 2 with a non-Euclidean stopping
                norm) and ``L = 22`` dispatches for PCG (7 do vector work, 15 are the 0-d scalar algebra
                and flag packing; ``52`` to ``55`` for FCG, with a callable Jacobi preconditioner;
                independent of ``n``).

                Breakdown: ``T = T_setup + N_it T_iter`` over ``N_it`` steps, the preconditioner
                apply in ``T_iter``.

                Complexity: O(z + n) time per step, O(n) workspace; ``N_it = O(sqrt(κ) log(1/ε))``
                steps in the classical bound.

                Roofline: W/Q is about 0.1 flop per byte at ``nnz/n`` near 37 (memory-bound).

                Work-depth: W/D is about ``10^3`` to ``10^4`` at ``n = 3000``, so the iteration
                parallelizes well and its limit is bandwidth.

        """
        first_iteration = state.iteration == 0
        w = (
            state.w
            if first_iteration
            else self._apply_preconditioner(self.preconditioner, state.r, state)
        )
        rw_curr = inner(state.r, w)
        d, ortho_report = self.direction_strategy.compute_direction(w, rw_curr, state)
        q = state.q if first_iteration else linear_op(d)
        curvature = inner(d, q)
        # Speculative: assumes the dots and the orthogonalization projections are finite,
        # so that their finiteness flag and the stopping test are read together below
        # instead of one synchronization each.
        finite = pair_is_finite(rw_curr, curvature)
        if ortho_report is not None:
            finite = finite & ortho_report.projections_finite
        update = self._advance(state, rw_curr, d, q, curvature)
        dots_finite, converged_now = self._speculative_flags(state, update, finite)
        if not dots_finite:
            safe = self._retry_if_nonfinite(linear_op, state, w, rw_curr, d, ortho_report, q)
            rw_curr, d, ortho_report, q = safe.rw, safe.d, safe.ortho_report, safe.q
            curvature, update, converged_now = safe.curvature, safe.update, safe.converged
        direction_history = self._updated_direction_history(state, d, q, curvature)
        new_iteration = state.iteration + 1

        return replace(
            state,
            iteration=new_iteration,
            converged=converged_now,
            residual_norm=update.residual_norm,
            u=update.u,
            r=update.r,
            w=w,
            d=d,
            q=q,
            direction_history=direction_history,
            rw_prev=rw_curr,
            ortho_breakdown_at=_record_first_breakdown(
                state.ortho_breakdown_at,
                None if ortho_report is None else ortho_report.breakdown,
                new_iteration,
            ),
            energy_decrement=update.energy_decrement,
        )

    def _speculative_flags(
        self, state: CGState, update: _StateUpdate, finite: torch.Tensor
    ) -> tuple[bool, bool]:
        """``(dots_finite, converged)`` of the speculative step, in one host read.

        The stopping flag exists only for the Euclidean norm; with another norm
        only the finiteness flag is read and ``converged`` is ``False`` here
        (``_check_stopping`` evaluates it).
        """
        converged = self._converged_flag(update.residual_norm, state)
        if converged is None:
            return bool(finite), False
        return read_flags(finite, converged)

    def _retry_if_nonfinite(
        self,
        linear_op: Callable[[torch.Tensor], torch.Tensor],
        state: CGState,
        w: torch.Tensor,
        rw_curr: torch.Tensor,
        d: torch.Tensor,
        ortho_report: OrthogonalizationReport | None,
        q: torch.Tensor,
    ) -> _SafeStep:
        """Redo the step through ``_recompute_overflow_safe`` and its own stopping read."""
        rw_curr, d, ortho_report, q, curvature = self._recompute_overflow_safe(
            linear_op, state, w, rw_curr, d, ortho_report, q
        )
        update = self._advance(state, rw_curr, d, q, curvature)
        converged = self._converged_flag(update.residual_norm, state)
        return _SafeStep(
            rw=rw_curr,
            d=d,
            ortho_report=ortho_report,
            q=q,
            curvature=curvature,
            update=update,
            converged=converged is not None and bool(converged),
        )

    def _advance(
        self,
        state: CGState,
        rw: torch.Tensor,
        d: torch.Tensor,
        q: torch.Tensor,
        curvature: torch.Tensor,
    ) -> _StateUpdate:
        """Apply ``alpha = (r, w) / (d, q)`` to the solution and residual (two fused updates)."""
        step = cg_update(state.u, state.r, d, q, rw, curvature)
        return _StateUpdate(
            energy_decrement=step.alpha * rw,
            u=step.u,
            r=step.r,
            residual_norm=torch.linalg.norm(step.r),
        )

    def _converged_flag(self, residual_norm: torch.Tensor, state: CGState) -> torch.Tensor | None:
        """Device-side stopping test for the residual just computed, or ``None``.

        Only the Euclidean norm is already in hand (``residual_norm``); another
        norm needs the residual vector and is evaluated by ``_check_stopping``.
        """
        criterion = self.convergence_criterion
        if criterion.norm is not euclidean_norm:
            return None
        return criterion.converged_flag_from_norm(residual_norm, state.rhs_norm)

    def _recompute_overflow_safe(
        self,
        linear_op: Callable[[torch.Tensor], torch.Tensor],
        state: CGState,
        w: torch.Tensor,
        rw_plain: torch.Tensor,
        d: torch.Tensor,
        ortho_report: OrthogonalizationReport | None,
        q: torch.Tensor,
    ) -> tuple[
        torch.Tensor, torch.Tensor, OrthogonalizationReport | None, torch.Tensor, torch.Tensor
    ]:
        """Redo an iteration's dot products with ``stable_dot_product`` after a non-finite one.

        Called only when a plain ``(r, w)``, ``(d, q)`` or orthogonalization
        projection was non-finite (overflow or NaN). A non-finite ``(r, w)``
        fed ``d`` and ``q``, so the direction is recomputed from the safe
        value; a stateful orthogonalization (window counter) therefore
        advances twice on such an iteration, which only happens once a dot
        product has already overflowed. Non-finite projections, from the
        first direction or from that recomputed one, make the direction
        strategy retry with per-pair ``stable_dot_product`` projections
        (``overflow_safe_retry``), which replaces the call without advancing
        it. ``q`` is recomputed whenever ``d`` was.

        Returns:
            tuple: ``(rw, d, ortho_report, q, curvature)`` as the fast path
                would have produced them.
        """
        rw = stable_dot_product(state.r, w)
        recomputed = False
        if not is_finite(rw_plain):
            d, ortho_report = self.direction_strategy.compute_direction(w, rw, state)
            recomputed = True
        if ortho_report is not None and not bool(ortho_report.projections_finite):
            d, ortho_report = self.direction_strategy.compute_direction(
                w, rw, state, overflow_safe_retry=True
            )
            recomputed = True
        if recomputed:
            q = state.q if state.iteration == 0 else linear_op(d)
        return rw, d, ortho_report, q, stable_dot_product(d, q)

    def _check_stopping(
        self,
        state: CGState,
        rtol: float,
        atol: float,
        maxiter: int,
    ) -> bool:
        """Stop on convergence, breakdown, divergence, or iteration limit."""
        if state.converged or state.breakdown or state.divergence:
            return True
        if state.iteration >= maxiter:
            return True
        if state.iteration > 0 and self.convergence_criterion.norm is euclidean_norm:
            return False  # ``_iterate_step`` already folded the test into ``state.converged``
        return self._check_convergence_with_criterion(state, self.convergence_criterion)

    def _build_result(
        self,
        state: CGState,
        rtol: float,
        atol: float,
        maxiter: int | None = None,
        *,
        execution: ExecutionReport,
    ) -> SolverResult:
        """Build immutable solver result from final state and telemetry."""
        solution_valid = check_solution_validity(state.u)
        converged = solution_valid and self._check_convergence_with_criterion(
            state,
            self.convergence_criterion,
        )
        residual_norm_float, rhs_norm_float = _read_norms(state.residual_norm, state.rhs_norm)
        (
            residual_abs_hist,
            residual_rel_hist,
            error_history_a_norm,
            energy_decrements,
        ) = self._extract_histories_from_iteration_history(rhs_norm_float)

        ortho_breakdown_at = _resolve_first_breakdown(state.ortho_breakdown_at)

        breakdown = state.breakdown or not solution_valid
        diagnostics = self._diagnostics(state, converged, breakdown, ortho_breakdown_at)
        stopping_criterion = self._stopping_criterion(state, converged, breakdown, maxiter)

        return SolverResult(
            converged=converged,
            iterations=state.iteration,
            residual=self._compute_relative_residual(residual_norm_float, rhs_norm_float),
            residual_abs=residual_norm_float,
            rhs_norm=rhs_norm_float,
            breakdown=breakdown,
            execution=execution,
            info=self._info_code(converged, breakdown, state, maxiter),
            residual_history_rel=residual_rel_hist,
            residual_history_abs=residual_abs_hist,
            tol=rtol,
            atol=atol,
            maxiter=maxiter,
            diagnostics=diagnostics,
            stopping_criterion=stopping_criterion,
            error_history_a_norm=error_history_a_norm,
            energy_decrements=energy_decrements,
        )

    def _resolve_history_size(self, *, maxiter: int | None, dimension: int) -> int:
        """Resolve direction-history capacity requested by the strategy."""
        required = self.direction_strategy.required_history_size
        if required is None:
            return maxiter if maxiter is not None else dimension
        return required

    def _updated_direction_history(
        self,
        state: CGState,
        direction: torch.Tensor,
        matrix_product: torch.Tensor,
        curvature: torch.Tensor,
    ) -> DirectionHistory:
        """Append ``(d, q, (d, q))`` unless the strategy needs no direction history."""
        required = self.direction_strategy.required_history_size
        if required is not None and required <= 0:
            return state.direction_history
        state.direction_history.append(direction, matrix_product, curvature)
        return state.direction_history

    def _compute_relative_residual(self, abs_residual: float, rhs_norm: float) -> float:
        """Relative residual, or the absolute one when the right-hand side is zero."""
        return abs_residual / rhs_norm if rhs_norm > ZERO_RHS_NORM else abs_residual

    def _diagnostics(
        self,
        state: CGState,
        converged: bool,
        breakdown: bool,
        ortho_breakdown_at: int | None,
    ) -> TerminationDiagnostics:
        """Build one-shot termination diagnostics."""
        reason = None
        if breakdown:
            reason = describe_breakdown_reason(state.u) or "curvature_breakdown"
        return TerminationDiagnostics(
            converged_at=state.iteration if converged else None,
            breakdown_at=state.iteration if breakdown else None,
            breakdown_reason=reason,
            ortho_breakdown_at=ortho_breakdown_at,
        )

    def _stopping_criterion(
        self,
        state: CGState,
        converged: bool,
        breakdown: bool,
        maxiter: int | None,
    ) -> StoppingCriterion:
        """Classify the stopping condition."""
        if converged:
            return StoppingCriterion.CONVERGED
        if breakdown:
            return StoppingCriterion.BREAKDOWN
        if maxiter is not None and state.iteration >= maxiter:
            return StoppingCriterion.MAX_ITER
        return StoppingCriterion.STOPPED

    def _info_code(
        self,
        converged: bool,
        breakdown: bool,
        state: CGState,
        maxiter: int | None,
    ) -> int:
        """Return SciPy-style status code: an ``InfoCode``, or ``maxiter`` at the limit."""
        if converged:
            return InfoCode.CONVERGED
        if breakdown:
            return InfoCode.BREAKDOWN
        if maxiter is not None and state.iteration >= maxiter:
            return maxiter
        return InfoCode.NOT_CONVERGED


class PCGSolver(ConjugateGradientSolver):
    """Preconditioned Conjugate Gradient with optional reorthogonalization.

    Standard preconditioned Hestenes & Stiefel (1952)/Saad (2003, Algorithm
    9.1) two-term recurrence: ``beta_k = (r_k, w_k) / (r_{k-1}, w_{k-1})``,
    ``d_k = w_k + beta_k d_{k-1}``. Valid for a single, fixed SPD
    preconditioner ``M`` (see ``factories.pcg()`` for the full writeup and
    parameter docs). ``reorthogonalization`` optionally layers Notay
    (2000)'s periodic-restart reorthogonalization on top, to counter loss of
    A-conjugacy from accumulated rounding error.

    Cost:
        Symbols: ``N_it`` iterations to convergence, ``z = nnz`` (``n^2`` dense), ``m`` the
        largest row count, ``V = 8`` bytes per ``float64``, ``w`` the index width, ``κ`` the
        condition number of ``M^-1 A``, ``ε`` the relative-residual tolerance.

        Setup:
            None in the solver (``W = 0``, ``Q = 0``, ``D = 0``, ``L = 0``, ``S = 0``): the
            preconditioner is set up by the caller, ``T_setup`` its cost. The loop starts with one
            ``preconditioner.apply`` and, for a nonzero ``x0``, one residual product, each once.

            Complexity: O(1) time and memory in the solver.

            Roofline: integer-bound (W = 0, I = 0); not a flop roofline.

            Work-depth: W/D is undefined (no work).
        Iteration, per step beyond ``preconditioner.apply``:
            ``W = 2 z + 12 n`` (one SpMV ``2z``, two dots ``4n``, three axpys ``6n``, one residual
            norm ``2n``), ``Q = z (V + w) + (n + 1) w + 16 V n`` (the SpMV bytes plus the vector
            passes of ``_iterate_step``), ``D = 3 (ceil(log2 n) + 1) + ceil(log2 m) + 1 + O(1)`` and
            ``S = 1`` host synchronization (a non-Euclidean stopping norm adds one); ``L = 22`` as
            on ``_iterate_step`` (7 that do vector work, 15 for the 0-d scalar algebra and flag
            packing).

            Breakdown: the total is ``T = T_setup + N_it T_iter`` with ``T_iter`` the sum of the
            SpMV, the preconditioner apply and the vector work: work ``N_it (W_M + 2 z + 12 n)``
            (``N_it + 1`` applies and products with a nonzero ``x0``), depth
            ``N_it (D_M + D_iter)``.

            Complexity: O(N_it (z + n + T_M)) time, O(n) workspace (five vectors) plus the
            preconditioner's; the classical bound is ``N_it = O(sqrt(κ) log(1/ε))``, so the
            preconditioner's job is to shrink ``κ``, not to speed up one iteration.

            Roofline: W/Q is about 0.1 flop per byte, so the iteration is memory-bound and
            the iteration count is the lever, not the flop rate.

            Work-depth: W/D is large (SpMV and vector updates), so the solver adds no depth
            limit of its own per step; the ``N_it`` steps are a dependent chain and the limit
            is the preconditioner apply.
    """

    def __init__(
        self,
        preconditioner: Preconditioner | None = None,
        convergence_criterion: IConvergenceCriterion | None = None,
        reorthogonalization: OrthogonalizationStrategy | None = None,
        beta_formula: str = "fletcher_reeves",
        iteration_history: IterationHistory | None = None,
        loop: LoopPolicy = LoopPolicy.AUTO,
    ) -> None:
        """Initialize PCG solver.

        Raises:
            ValueError: If ``preconditioner`` requires flexible CG (use ``FCGSolver``).
        """
        if preconditioner is not None:
            require_fixed_preconditioner(preconditioner, "PCG")
        self.reorthogonalization = reorthogonalization
        self.beta_formula = beta_formula
        base_strategy = TwoTermRecurrenceStrategy(beta_formula=beta_formula)
        if reorthogonalization is None:
            direction_strategy = base_strategy
        else:
            direction_strategy = CompositeDirectionStrategy(base_strategy, reorthogonalization)
        super().__init__(
            direction_strategy=direction_strategy,
            preconditioner=preconditioner,
            convergence_criterion=convergence_criterion,
            iteration_history=iteration_history,
            loop=loop,
        )


class FCGSolver(ConjugateGradientSolver):
    """Flexible Conjugate Gradient with explicit orthogonalization.

    Notay (2000) FCG: each new search direction is built by explicitly
    A-conjugating the preconditioned residual against stored ``(d_j, q_j)``
    pairs (``OrthogonalizationDirectionStrategy`` / ``orthogonalization``
    strategy), rather than relying on PCG's short two-term recurrence -
    necessary whenever the preconditioner varies between iterations or is
    not exactly SPD, since the two-term recurrence's optimality proof
    assumes a fixed SPD ``M``. See ``factories.flexible_cg()`` for the full
    writeup and parameter docs.
    """

    def __init__(
        self,
        orthogonalization: OrthogonalizationStrategy,
        preconditioner: Preconditioner | None = None,
        convergence_criterion: IConvergenceCriterion | None = None,
        iteration_history: IterationHistory | None = None,
        loop: LoopPolicy = LoopPolicy.AUTO,
    ) -> None:
        """Initialize FCG solver."""
        self.orthogonalization = orthogonalization
        super().__init__(
            direction_strategy=OrthogonalizationDirectionStrategy(orthogonalization),
            preconditioner=preconditioner,
            convergence_criterion=convergence_criterion,
            iteration_history=iteration_history,
            loop=loop,
        )
