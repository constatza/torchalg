"""Batched PCG: many independent systems on one matrix, solved together.

``BatchedPCGSolver`` runs the PCG recurrence of ``ConjugateGradientSolver`` with
``TwoTermRecurrenceStrategy`` (Fletcher-Reeves, Saad 2003 Algorithm 9.1) on every column
of a right-hand-side block ``B`` of shape ``(n, k)`` at once: each column keeps its own
step lengths, so column ``j`` follows the single-RHS iterates for ``B[:, j]`` up to
rounding (column dots and the sparse-dense product may sum in another order). This is
batched CG, not block CG (O'Leary 1980), whose columns share one block Krylov space.

It is a separate solver, not a mode of ``IterativeSolverBase``: that engine is built
around one host-synchronised scalar stopping test, overflow-safe recomputation and scalar
telemetry, none of which a fixed-length batched run needs. The two share the
shape-neutral kernels of ``torchalg.utils.cg_kernels``.

References:
    - Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed.
      SIAM. Sec. 9.2.1, Algorithm 9.1 (preconditioned conjugate gradient).
    - O'Leary, D. P. (1980). The block conjugate gradient algorithm and
      related methods. Linear Algebra Appl. 29, 293-322 (the block method
      this solver is not).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch

from torchalg._native_pcg import (
    BatchedPcgPlan,
    BatchedScratch,
    batched_pcg_plan,
    solve_batched_plan,
    trace_batched_plan,
)
from torchalg.base import LinearSystemOperator, matvec_operator
from torchalg.models.execution import (
    DesignatedReason,
    LoopPolicy,
    resolve_attempt,
)
from torchalg.preconditioners.base import (
    Identity,
    Preconditioner,
    require_fixed_preconditioner,
)
from torchalg.utils.cg_kernels import cg_update, inner, two_term_direction
from torchalg.utils.grad_mode import reject_autograd
from torchalg.utils.numerics import is_finite
from torchalg.utils.validation import validate_matrix

type _Operator = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True, slots=True)
class BatchedTrace:
    """Every step of a batched solve, row ``i`` after ``i`` iterations.

    Attributes:
        residuals: ``r_i = b - A x_i`` per column, shape ``(iterations + 1, n, k)``;
            row 0 is ``B``.
        iterates: ``x_i`` per column, same shape; row 0 is zero.
    """

    residuals: torch.Tensor
    iterates: torch.Tensor


class BatchedPCGSolver:
    """PCG on the columns of ``B`` for a fixed number of iterations, from ``x_0 = 0``.

    No tolerance and no stopping test: every column runs exactly ``iterations`` steps.
    A column that breaks down (a zero column of ``B``, or a residual that reaches exactly
    zero before ``iterations``) turns non-finite in that column only, as single-RHS PCG
    computes its step length unconditionally too. Runs under ``torch.inference_mode()``
    on the device of its operands; it does not place them (``torchalg.placement``).
    When ``_native_pcg.batched_pcg_plan`` accepts the call (CPU float64 CSR, an
    IC(0)/ILU(0)/incomplete-Cholesky pair or a compiled AMG cycle), the whole run is one
    extension call (``native.pcg_block``, working blocks owned by the solver, so one solver
    must not solve from two threads at once: the second raises ``RuntimeError``) whose column ``j`` is bitwise the native
    single-column loop on ``B[:, j]``; it lets a breakdown go non-finite in its column the
    same way. On float64 CPU CSR a refusal raises ``NativeLoopUnavailable``; ``loop=
    LoopPolicy.TORCH`` runs the column loop instead.

    Cost:
        Symbols: ``N`` = ``iterations`` (fixed, no stopping test), ``k`` columns, ``z = nnz``,
        ``m`` the largest row count, ``V = 8`` bytes per ``float64``, ``w`` the index width,
        ``κ`` the condition number of ``M^-1 A``, ``ε`` the target reduction.

        Setup:
            None in the solver: ``W = 0``, ``Q = 0``, ``D = 0``, ``L = 0``, ``S = 0`` (the
            preconditioner is set up by the caller; validation reads two flags once per call).
            ``T_setup`` is the preconditioner's own setup.

            Complexity: O(1) time and memory in the solver.

            Roofline: integer-bound (W = 0, I = 0); not a flop roofline.

            Work-depth: W/D is undefined (no work).
        Iteration, per step on the ``(n, k)`` block, beyond one preconditioner apply:
            ``W = k (2 z + 10 n)`` (one sparse-dense product ``2zk``, two column dots ``4nk``, three
            fused updates ``6nk``), ``Q = z (V + w) + (n + 1) w + 15 V n k``, the product's ``z (V +
            w) + (n + 1) w + 2 V n k`` (the matrix read once for all ``k`` columns) plus ``13 V n
            k`` of block passes (two dots at ``2 V n k``, three updates at ``3 V n k``; ``V n k``
            less with the identity, whose ``(r, w)`` reads ``r`` once), and ``4 V n k`` more for
            ``trace``'s two row copies, ``D = 2 (ceil(log2 n) + 1) + ceil(log2 m) + 1 + O(1)``, ``S
            = 0`` (no host synchronisation inside the loop) and ``L = 8`` (two dots, two scalar
            divisions, three updates, one product; ``10`` with ``trace``'s copies), independent of
            ``n`` and ``k``. The preconditioner apply adds its own ``W_M``, ``Q_M``, ``D_M``.

            Complexity: per iteration O(z k + n k) time plus the apply, O(n k) workspace.
            Total ``T = T_setup + N (T_iter + T_M)``, so O(N (z + n) k) time plus the
            preconditioner's; for a tolerance-driven run the classical bound is
            ``N = O(sqrt(κ) log(1/ε))`` (here ``N`` is the caller's fixed count).

            Roofline: the matrix bytes are shared by the ``k`` columns, so W/Q rises from
            about 0.15 flop per byte at ``k = 1`` towards ``(2 nnz/n + 10) / (15 V)`` (about
            0.7 at ``nnz/n`` near 37) as ``k`` grows: still memory-bound, with the matrix
            read amortised over the block.

            Work-depth: W/D = k (2 z + 10 n) / D is large per iteration (SpMV, dots and
            updates are parallel), but the ``N`` iterations are a dependent chain, so
            ``D_total = N (D_iter + D_M)``.
    """

    def __init__(self, preconditioner: Preconditioner | None = None) -> None:
        """Bind the preconditioner.

        Args:
            preconditioner: ``M^{-1}``, already set up, whose ``apply`` accepts an
                ``(n, k)`` block and returns the same shape (``Identity``,
                ``JacobiPreconditioner`` and the triangular IC(0)/ILU solves do);
                ``None`` is the identity.
        """
        self.preconditioner = preconditioner or Identity()
        self._scratch: BatchedScratch | None = None

    def solve(
        self,
        A: LinearSystemOperator,
        B: torch.Tensor,
        *,
        iterations: int,
        loop: LoopPolicy = LoopPolicy.AUTO,
    ) -> torch.Tensor:
        """Return the iterates after ``iterations`` steps.

        Args:
            A: SPD system matrix (dense or CSR), or a callable computing ``A @ V`` for an
                ``(n, k)`` block.
            B: Right-hand sides, one per column, shape ``(n, k)``.
            iterations: Exact number of iterations, ``>= 0``.
            loop: Which loop runs; see ``LoopPolicy``.

        Raises:
            NativeLoopUnavailable: The native batched loop refused a solve that must run it.
            AutogradUnsupported: Grad mode is on and ``A`` or ``B`` requires grad.
            ValueError: If the preconditioner requires flexible CG (use ``flexible_cg``),
                ``iterations < 0``, ``B`` is not 2-D or not finite, or a
                tensor ``A`` is not square, not finite, or has another row count.

        Returns:
            ``x_iterations``, shape ``(n, k)``.
        """
        plan = self._prepare(A, B, iterations, loop)
        with torch.inference_mode():
            if plan is not None:
                return solve_batched_plan(plan, B, iterations, self._native_scratch())
            last = deque(self._steps(matvec_operator(A), B, iterations), maxlen=1)
            return last[0][1]

    def trace(
        self,
        A: LinearSystemOperator,
        B: torch.Tensor,
        *,
        iterations: int,
        loop: LoopPolicy = LoopPolicy.AUTO,
    ) -> BatchedTrace:
        """Return the residual and iterate of every column at every step.

        Args:
            A: SPD system matrix (dense or CSR), or a callable computing ``A @ V`` for an
                ``(n, k)`` block.
            B: Right-hand sides, one per column, shape ``(n, k)``.
            iterations: Exact number of iterations, ``>= 0``.
            loop: Which loop runs; see ``LoopPolicy``.

        Raises:
            NativeLoopUnavailable: The native batched loop refused a solve that must run it.
            AutogradUnsupported: Grad mode is on and ``A`` or ``B`` requires grad.
            ValueError: If the preconditioner requires flexible CG (use ``flexible_cg``),
                ``iterations < 0``, ``B`` is not 2-D or not finite, or a
                tensor ``A`` is not square, not finite, or has another row count.

        Returns:
            Both histories, shape ``(iterations + 1, n, k)`` each.
        """
        plan = self._prepare(A, B, iterations, loop)
        with torch.inference_mode():
            if plan is not None:
                residuals, iterates = trace_batched_plan(plan, B, iterations)
                return BatchedTrace(residuals=residuals, iterates=iterates)
            steps = self._steps(matvec_operator(A), B, iterations)
            residuals = B.new_empty((iterations + 1, *B.shape))
            iterates = B.new_empty((iterations + 1, *B.shape))
            for step, (r, x) in enumerate(steps):
                residuals[step] = r
                iterates[step] = x
            return BatchedTrace(residuals=residuals, iterates=iterates)

    def _prepare(
        self, A: LinearSystemOperator, B: torch.Tensor, iterations: int, loop: LoopPolicy
    ) -> BatchedPcgPlan | None:
        """Guard and validate the call, then the native plan, or ``None`` for the torch loop.

        Raises:
            AutogradUnsupported: Grad mode is on and ``A`` or ``B`` requires grad.
            ValueError: As ``solve``; for the torch loop ``B`` must also be finite.
            NativeLoopUnavailable: As ``_plan``.
        """
        reject_autograd(A if isinstance(A, torch.Tensor) else None, B)
        require_fixed_preconditioner(self.preconditioner, "Batched PCG")
        # Guards run before inference_mode, which switches grad mode off.
        with torch.inference_mode():
            _validate(A, B, iterations)
            plan = self._plan(A, B, loop)
            if plan is None:
                _require_finite(B)
            return plan

    def _native_scratch(self) -> BatchedScratch:
        """The solver's native working blocks, created on the first native solve.

        They are reused while ``(n, k)`` fits and freed with the solver. A second thread
        solving on this solver during a native solve raises ``RuntimeError``.
        """
        if self._scratch is None:
            self._scratch = BatchedScratch()
        return self._scratch

    def _plan(
        self, A: LinearSystemOperator, B: torch.Tensor, loop: LoopPolicy
    ) -> BatchedPcgPlan | None:
        """The native batched plan for this call, or ``None`` for the torch column loop.

        Raises:
            NativeLoopUnavailable: The plan refused (``RefusalReason``), or ``loop`` is
                ``NATIVE`` and torch is the designated path.
        """
        if loop is LoopPolicy.TORCH:
            return None
        plan = resolve_attempt(
            loop, batched_pcg_plan(matrix=A, b=B, preconditioner=self.preconditioner)
        )
        return None if isinstance(plan, DesignatedReason) else plan

    def _steps(
        self, op: _Operator, B: torch.Tensor, iterations: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield ``(r_i, x_i)`` for ``i = 0..iterations``.

        Same operation order as ``ConjugateGradientSolver._iterate_step``: the first
        direction is ``w_0`` itself, later ones the two-term recurrence.
        """
        x = torch.zeros_like(B)
        r = B.clone()
        yield r, x
        w = self._precondition(r)
        rw = inner(r, w)
        d = w
        for step in range(iterations):
            if step > 0:
                w = self._precondition(r)
                rw_next = inner(r, w)
                d = two_term_direction(w, d, rw_next, rw)
                rw = rw_next
            q = op(d)
            update = cg_update(x, r, d, q, rw, inner(d, q))
            x, r = update.u, update.r
            yield r, x

    def _precondition(self, r: torch.Tensor) -> torch.Tensor:
        """``M^{-1} r`` for the whole block, which must keep its shape."""
        w = self.preconditioner.apply(r)
        if w.shape != r.shape:
            raise ValueError(
                f"Preconditioner output shape {tuple(w.shape)} != input {tuple(r.shape)}"
            )
        return w


def _validate(A: LinearSystemOperator, B: torch.Tensor, iterations: int) -> None:
    """Reject a call the batched recurrence cannot run, once, before any iteration.

    ``B``'s finiteness is left to the loop that runs: ``_require_finite`` for the torch
    loop, the extension for the native one.
    """
    if iterations < 0:
        raise ValueError(f"iterations must be >= 0, got {iterations}")
    if B.ndim != 2:
        raise ValueError(f"B must be a 2-D block (n, k), got shape {tuple(B.shape)}")
    if isinstance(A, torch.Tensor):
        validate_matrix(A)
        if A.shape[0] != B.shape[0]:
            raise ValueError(f"B has {B.shape[0]} rows, A has {A.shape[0]}")


def _require_finite(B: torch.Tensor) -> None:
    """Reject a non-finite ``B`` before the torch loop.

    The native loop checks ``B`` itself while copying it: a torch reduction here would
    leave torch's OpenMP workers spinning on the cores the native pool runs on next (lap2d
    n = 50 176, k = 4, 4 threads: 8.0 ms against 3.7 ms without it).
    """
    if not is_finite(B):
        raise ValueError("B must be finite")
