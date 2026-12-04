"""Public factory functions for CG-family solvers.

``pcg()`` and ``flexible_cg()`` are the two public entry points into this
package: thin, keyword-driven wrappers that assemble a
``PCGSolver``/``FCGSolver`` (``conjugate_gradient.py``) from a
``Preconditioner``, a ``ConvergenceCriterion``, and (for ``flexible_cg``)
an orthogonalization strategy, then call ``.solve()``.

References:
    - Hestenes, M.R. & Stiefel, E. (1952). Methods of Conjugate Gradients
      for Solving Linear Systems. J. Res. Natl. Bur. Stand. 49(6), 409-436.
    - Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed.
      SIAM. Ch. 6 (CG), Ch. 9 (preconditioned CG).
    - Notay, Y. (2000). Flexible Conjugate Gradients. SIAM J. Sci. Comput.
      22(4), 1444-1460.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

import torch

from torchalg.base import DEFAULT_ATOL, DEFAULT_RTOL, LinearSystemOperator
from torchalg.conjugate_gradient import FCGSolver, PCGSolver
from torchalg.deflation import DeflatedOperator, Deflation
from torchalg.models.execution import LoopPolicy
from torchalg.models.result import SolverResult
from torchalg.monitoring import IterationHistory, TraceMode, coerce_trace_mode
from torchalg.preconditioners.base import BindableInputs, Linearity, Preconditioner
from torchalg.preconditioners.implementations import (
    CallablePreconditioner,
    Identity,
)
from torchalg.strategies.convergence import CombinedToleranceCriterion
from torchalg.strategies.norms import Norm, euclidean_norm
from torchalg.strategies.orthogonalization import (
    DEFAULT_M_MAX,
    create_fcg_orthogonalization,
)
from torchalg.utils.csr_index import compact_csr_indices
from torchalg.utils.grad_mode import reject_autograd


def flexible_cg(
    A: LinearSystemOperator,
    b: torch.Tensor,
    x0: torch.Tensor | None = None,
    *,
    preconditioner: Preconditioner | Callable[[torch.Tensor], torch.Tensor] | None = None,
    extra_inputs: Mapping[str, torch.Tensor] | None = None,
    m_max: int = DEFAULT_M_MAX,
    norm: Norm = euclidean_norm,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    maxiter: int | None = None,
    trace_mode: TraceMode | str = TraceMode.MINIMAL,
    x_exact: torch.Tensor | None = None,
    device: torch.device | None = None,
    loop: LoopPolicy = LoopPolicy.AUTO,
) -> tuple[torch.Tensor, SolverResult]:
    """Solve ``A x = b`` with Flexible Conjugate Gradient (Notay 2000).

    Flexible CG generalizes PCG for preconditioners that vary between
    iterations or are not exactly SPD (e.g. a neural or adaptively-scheduled
    preconditioner): instead of the two-term recurrence
    ``d_k = w_k + beta_k d_{k-1}``, the new search direction is built by
    explicitly orthogonalizing the preconditioned residual ``w_k`` against
    up to ``m_max`` previous ``(d_j, q_j)`` pairs in the A-inner-product
    (Notay 2000, Algorithm 2.1), since PCG's short two-term recurrence is
    only exact when ``M`` is fixed and SPD.

    Mathematical method (per iteration):
        1. ``w_k = M_k^{-1} r_k`` (apply the possibly iteration-varying
           preconditioner).
        2. ``d_k = orthogonalize(w_k, {(d_j, q_j)})`` - A-conjugacy
           Gram-Schmidt over the last ``m_max`` stored directions
           (``m_max=-1``/``inf`` recovers full, untruncated orthogonalization).
        3. ``q_k = A d_k``, ``alpha_k = (r_k, w_k) / (d_k, q_k)``.
        4. ``x_{k+1} = x_k + alpha_k d_k``, ``r_{k+1} = r_k - alpha_k q_k``.

    Args:
        A (LinearSystemOperator): SPD system matrix, or a callable computing
            ``A @ v``.
        b (torch.Tensor): Right-hand side, shape ``(n,)``.
        x0 (torch.Tensor | None): Initial guess; defaults to the zero vector.
        preconditioner (Preconditioner | Callable | None): ``M_k^{-1}``
            applied each iteration; ``None`` uses the identity (unpreconditioned
            CG). A plain callable is wrapped in ``CallablePreconditioner``.
            Every ``Preconditioner`` follows an explicit two-phase contract
            (see ``torchalg.preconditioners.base.Preconditioner``): the
            caller must call its ``setup()`` (passing ``A`` for a
            ``MatrixSetupPreconditioner``; no argument for a
            ``StaticSetupPreconditioner``) before passing it in here -
            ``flexible_cg()`` only ever calls ``.apply()``, never
            ``.setup()``. This is what lets one ``setup()`` call be reused
            across multiple solves against the same ``A`` (e.g. several
            right-hand sides): build once, pass the same bound
            preconditioner into several ``flexible_cg()``/``pcg()`` calls.
            ``None`` and a plain callable are exempt - the ``Identity``/
            ``CallablePreconditioner`` wrappers this function constructs for
            them are already ready, with nothing to set up.
        extra_inputs (Mapping[str, torch.Tensor] | None): Named tensors bound
            onto preconditioners that declare ``BindableInputs``.
        m_max (int): Orthogonalization window - number of previous
            directions each new one is conjugated against. ``-1`` means
            unlimited (full FCG). Larger values cost more per iteration but
            more closely restore CG's optimality property under a varying
            preconditioner.
        norm (Norm): Norm used for the convergence criterion's ``||b||``.
        rtol (float): Relative residual tolerance.
        atol (float): Absolute residual tolerance.
        maxiter (int | None): Maximum iterations; defaults to ``10 * n``.
        trace_mode (TraceMode | str): Iteration-history verbosity.
        x_exact (torch.Tensor | None): Known exact solution, if available
            (e.g. a synthetic benchmark system). When given, the returned
            ``SolverResult.error_history_a_norm`` is populated with the
            exact ``||u_k - x_exact||_A`` per iteration, regardless of
            ``trace_mode`` - this is a single cheap dot product per
            iteration, not a stored vector history.
        device (torch.device | None): Overrides automatic CUDA/CPU
            resolution when given. See ``IterativeSolverBase.solve``.
        loop (LoopPolicy): ``AUTO`` runs the native loop when it can take the solve,
            ``NATIVE`` raises ``NativeLoopUnavailable`` when it cannot, ``TORCH`` forces
            the torch loop. ``SolverResult.execution`` reports what ran.

    Returns:
        tuple[torch.Tensor, SolverResult]: Final solution and diagnostics.
    """
    trace_mode_enum = coerce_trace_mode(trace_mode)
    precond_strategy = _coerce_preconditioner(preconditioner, Linearity.NONLINEAR)
    _bind_extra_inputs(precond_strategy, extra_inputs)
    solver = FCGSolver(
        orthogonalization=create_fcg_orthogonalization(m_max=m_max),
        preconditioner=precond_strategy,
        convergence_criterion=CombinedToleranceCriterion(rtol=rtol, atol=atol, norm=norm),
        iteration_history=_iteration_history(trace_mode_enum, x_exact=x_exact),
    )
    return solver.solve(
        A,
        b,
        x0,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        device=device,
        loop=loop,
    )


def pcg(
    A: LinearSystemOperator,
    b: torch.Tensor,
    x0: torch.Tensor | None = None,
    *,
    preconditioner: Preconditioner | Callable[[torch.Tensor], torch.Tensor] | None = None,
    extra_inputs: Mapping[str, torch.Tensor] | None = None,
    m_max: int | None = None,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    tol: float | None = None,
    maxiter: int | None = None,
    beta_formula: str = "fletcher_reeves",
    trace_mode: TraceMode | str = TraceMode.MINIMAL,
    x_exact: torch.Tensor | None = None,
    device: torch.device | None = None,
    loop: LoopPolicy = LoopPolicy.AUTO,
) -> tuple[torch.Tensor, SolverResult]:
    """Solve ``A x = b`` with Preconditioned Conjugate Gradient.

    Standard Hestenes & Stiefel (1952) CG two-term recurrence, preconditioned
    per Saad (2003) Ch. 9 (Algorithm 9.1): assumes a single, fixed SPD
    preconditioner ``M`` for the whole solve. For a preconditioner that
    varies per iteration or is not exactly SPD, use ``flexible_cg()``
    instead - PCG's short recurrence is not valid in that case.

    Mathematical method (per iteration):
        1. ``w_k = M^{-1} r_k``.
        2. ``beta_k = (r_k, w_k) / (r_{k-1}, w_{k-1})`` (0 at ``k=0``),
           ``d_k = w_k + beta_k d_{k-1}``.
        3. ``q_k = A d_k``, ``alpha_k = (r_k, w_k) / (d_k, q_k)``.
        4. ``x_{k+1} = x_k + alpha_k d_k``, ``r_{k+1} = r_k - alpha_k q_k``.

    ``alpha_k`` is computed unconditionally every iteration, with no
    curvature/breakdown gate before the division - this matches Notay
    (2000)'s and Saad's published algorithm exactly. An earlier draft's breakdown gate was reverted
    because the reference never gates either: breakdown surfaces later, in
    ``check_solution_validity``.

    Args:
        A (LinearSystemOperator): SPD system matrix, or a callable computing
            ``A @ v``.
        b (torch.Tensor): Right-hand side, shape ``(n,)``.
        x0 (torch.Tensor | None): Initial guess; defaults to the zero vector.
        preconditioner (Preconditioner | Callable | None): ``M^{-1}``
            applied each iteration; ``None`` uses the identity (unpreconditioned
            CG). A plain callable is wrapped in ``CallablePreconditioner``.
            Every ``Preconditioner`` follows an explicit two-phase contract
            (see ``torchalg.preconditioners.base.Preconditioner``): the
            caller must call its ``setup()`` (passing ``A`` for a
            ``MatrixSetupPreconditioner``; no argument for a
            ``StaticSetupPreconditioner``) before passing it in here -
            ``pcg()`` only ever calls ``.apply()``, never ``.setup()``. This
            is what lets one ``setup()`` call be reused across multiple
            solves against the same ``A`` (e.g. several right-hand sides):
            build once, pass the same bound preconditioner into several
            ``pcg()``/``flexible_cg()`` calls. ``None`` and a plain callable
            are exempt - the ``Identity``/``CallablePreconditioner``
            wrappers this function constructs for them are already ready,
            with nothing to set up.
        extra_inputs (Mapping[str, torch.Tensor] | None): Named tensors bound
            onto preconditioners that declare ``BindableInputs``.
        m_max (int | None): If given, enables periodic reorthogonalization
            (Notay 2000 restart truncation) on top of the two-term
            recurrence, mitigating loss of A-conjugacy from rounding error
            over many iterations; ``None`` disables it (plain PCG).
        rtol (float): Relative residual tolerance.
        atol (float): Absolute residual tolerance.
        tol (float | None): Deprecated alias for ``rtol``; takes precedence
            over ``rtol`` when given.
        maxiter (int | None): Maximum iterations; defaults to ``10 * n``.
        beta_formula (str): Beta recurrence formula. Only
            ``"fletcher_reeves"`` is supported; any other value raises
            ``ValueError``.
        trace_mode (TraceMode | str): Iteration-history verbosity.
        x_exact (torch.Tensor | None): Known exact solution, if available
            (e.g. a synthetic benchmark system). When given, the returned
            ``SolverResult.error_history_a_norm`` is populated with the
            exact ``||u_k - x_exact||_A`` per iteration, regardless of
            ``trace_mode`` - this is a single cheap dot product per
            iteration, not a stored vector history.
        device (torch.device | None): Overrides automatic CUDA/CPU
            resolution when given. See ``IterativeSolverBase.solve``.
        loop (LoopPolicy): ``AUTO`` runs the native loop when it can take the solve,
            ``NATIVE`` raises ``NativeLoopUnavailable`` when it cannot, ``TORCH`` forces
            the torch loop. ``SolverResult.execution`` reports what ran.

    Returns:
        tuple[torch.Tensor, SolverResult]: Final solution and diagnostics.

    Raises:
        ValueError: If the preconditioner requires flexible CG (a K-cycle AMG, a neural
            preconditioner, a ``CallablePreconditioner`` of ``Linearity.NONLINEAR``): use ``flexible_cg()``.
    """
    trace_mode_enum = coerce_trace_mode(trace_mode)
    rtol_value = rtol if tol is None else tol
    precond_strategy = _coerce_preconditioner(preconditioner, Linearity.LINEAR)
    _bind_extra_inputs(precond_strategy, extra_inputs)
    reorthogonalization = None
    if m_max is not None:
        reorthogonalization = create_fcg_orthogonalization(m_max=m_max)

    solver = PCGSolver(
        preconditioner=precond_strategy,
        convergence_criterion=CombinedToleranceCriterion(rtol=rtol_value, atol=atol),
        reorthogonalization=reorthogonalization,
        beta_formula=beta_formula,
        iteration_history=_iteration_history(trace_mode_enum, x_exact=x_exact),
    )
    return solver.solve(
        A,
        b,
        x0,
        rtol=rtol_value,
        atol=atol,
        maxiter=maxiter,
        device=device,
        loop=loop,
    )


def deflated_pcg(
    A: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor | None = None,
    *,
    deflation: Deflation,
    preconditioner: Preconditioner | Callable[[torch.Tensor], torch.Tensor] | None = None,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    maxiter: int | None = None,
    trace_mode: TraceMode | str = TraceMode.MINIMAL,
    loop: LoopPolicy = LoopPolicy.AUTO,
) -> tuple[torch.Tensor, SolverResult]:
    """Solve ``A x = b`` with deflated PCG (DEF1 of Tang, Nabben, Vuik & Erlangga 2009).

    PCG with preconditioner ``M`` runs on the deflated system ``P A x_hat = P b``
    (``P = I - A Z E^-1 Z^T`` from ``deflation``), then the final correction
    ``x = Q b + P^T x_hat`` (``Q = Z E^-1 Z^T``) restores the deflated components. Since
    ``b - A x = P (b - A x_hat)``, the recursive residual PCG tracks equals the true
    residual of ``x`` in exact arithmetic, with no component along ``Z`` (``Z^T P = 0``).
    The stopping test is that residual against ``max(rtol * ||b||, atol)``, the same test
    ``pcg`` applies, so the two are comparable at one tolerance. ``M = RelaxationPreconditioner(JacobiSmoother(),
    1)`` is DPCG-1; ``2 nu`` sweeps give DPCG-2nu, the cost-matched comparator of a pod2g
    ``V(nu, nu)`` cycle (Tang, MacLachlan, Nabben & Vuik 2010, Thm 6.1 and Cor 6.2).

    Cost:
        Symbols: ``k`` basis columns, ``z = nnz`` (``n^2`` dense), ``m`` the largest row count,
        ``V = 8`` bytes per ``float64``, ``w`` the index width, ``N_it`` iterations.

        Setup:
            None in the solver (``W = 0``, ``Q = 0``, ``D = 0``, ``L = 0``, ``S = 0``):
            ``Deflation.build`` (its Cost) and the preconditioner's setup are paid by the caller
            once per matrix and basis.

            Complexity: O(1) time and memory in the solver.

            Roofline: integer-bound (W = 0, I = 0); not a flop roofline.

            Work-depth: W/D is undefined (no work).
        Iteration, per step beyond ``preconditioner.apply``:
            ``pcg``'s iteration with ``A`` replaced by ``P A``, so one ``Deflation.project`` more:
            ``W = 2 z + 12 n + 4nk + 2k^2 + n``, ``Q = z (V + w) + (n + 1) w + 16 V n + V (2nk +
            k^2)`` (``pcg``'s plus the projection's thin reads of the ``n x k`` bases), ``D = 3
            (ceil(log2 n) + 1) + ceil(log2 m) + 1 + 2 ceil(log2 n) + 2k + O(1)``, ``L = 22 + 5`` and
            ``S = 1`` as ``pcg``'s. Once per solve ``P b``, ``Q b`` and ``P^T x_hat`` add three more
            projections. A float64 CSR ``A`` on the CPU runs the whole loop, projection included, in
            the native PCG loop (one extension call per solve, ``O(1)`` launches per solve, not per
            iteration); a dense or float32 ``A`` keeps the torch loop.

            Complexity: O(N_it (z + n k + k^2 + T_M)) time, O(n k + k^2) memory beyond ``pcg``'s.

            Roofline: W/Q about 0.1 flop per byte, as ``pcg``: memory-bound, the projection
            adds two thin ``n x k`` reads.

            Work-depth: as ``pcg``, plus the ``k``-step coarse solve chain per iteration; the
            ``N_it`` steps are a dependent chain.

    Args:
        A (torch.Tensor): SPD system matrix, strided or sparse CSR, the one
            ``deflation`` was built for.
        b (torch.Tensor): Right-hand side, shape ``(n,)``.
        x0 (torch.Tensor | None): Initial ``x_hat``; defaults to zero.
        deflation (Deflation): ``A Z`` and the factor of ``E`` for ``A`` and ``Z``.
        preconditioner (Preconditioner | Callable | None): ``M``, set up by the caller;
            ``None`` is the identity.
        rtol (float): Relative tolerance on ``||b - A x|| / ||b||``.
        atol (float): Absolute tolerance on ``||b - A x||``.
        maxiter (int | None): Maximum iterations; defaults to ``10 * n``.
        trace_mode (TraceMode | str): Iteration-history verbosity.
        loop (LoopPolicy): As in ``pcg``. ``SolverResult.execution`` reports the native
            loop, or the ``DesignatedReason`` a dense, float32 or callable operand (or a
            deflation that is not float64) kept the torch loop.

    Returns:
        tuple[torch.Tensor, SolverResult]: ``x`` and the diagnostics of the deflated
            PCG run (its recursive residuals equal the true residuals of the corrected
            iterates in exact arithmetic), reported against the caller's system:
            ``tol``/``atol`` are ``rtol``/``atol`` and relative residuals are over ``||b||``.

    References:
        - Tang, J. M., Nabben, R., Vuik, C., & Erlangga, Y. A. (2009). Comparison of
          two-level preconditioners derived from deflation, domain decomposition and
          multigrid methods. J. Sci. Comput. 39(3), 340-370.
    """
    # b and x0 reach pcg's solve boundary (through P b and x0), which rejects them; A is
    # wrapped in DeflatedOperator there, so the deflation operands are checked only here.
    reject_autograd(A, deflation.operator_basis, deflation.basis, deflation.coarse_factor)
    deflated_operator = DeflatedOperator(compact_csr_indices(A), deflation)
    # PCG's test is relative to its own right-hand side P b, whose norm differs from
    # ||b||: the absolute bound carries the caller's ||b||-relative tolerance instead.
    rhs_norm = float(torch.linalg.vector_norm(b))
    x_hat, result = pcg(
        deflated_operator,
        deflation.project(b),
        x0,
        preconditioner=preconditioner,
        rtol=0.0,
        atol=max(rtol * rhs_norm, atol),
        maxiter=maxiter,
        trace_mode=trace_mode,
        loop=loop,
    )
    # Report against the caller's system: its tolerances, residuals relative to its ||b||
    # (absolute for b = 0, as pcg reports them).
    scale = rhs_norm if rhs_norm > 0.0 else 1.0
    history = result.residual_history_abs
    reported = replace(
        result,
        tol=rtol,
        atol=atol,
        rhs_norm=rhs_norm,
        residual=result.residual_abs / scale,
        residual_history_rel=None if history is None else tuple(v / scale for v in history),
    )
    return deflation.coarse_correction(b) + deflation.project_transpose(x_hat), reported


def _coerce_preconditioner(
    preconditioner: Preconditioner | Callable[[torch.Tensor], torch.Tensor] | None,
    linearity: Linearity,
) -> Preconditioner:
    """Normalize public preconditioner inputs to the ``Preconditioner`` interface.

    A raw callable takes the ``linearity`` of the solver that received it: choosing PCG
    asserts it is a fixed linear ``M``, flexible CG assumes it is not.
    """
    if preconditioner is None:
        return Identity()
    if isinstance(preconditioner, Preconditioner):
        return preconditioner
    return CallablePreconditioner(preconditioner, linearity)


def _bind_extra_inputs(
    preconditioner: Preconditioner,
    extra_inputs: Mapping[str, torch.Tensor] | None,
) -> None:
    """Bind declared extra tensors on preconditioners that support them."""
    if extra_inputs is None or not isinstance(preconditioner, BindableInputs):
        return
    declared = preconditioner.extra_input_names
    filtered = {name: extra_inputs[name] for name in declared if name in extra_inputs}
    preconditioner.bind_inputs(**filtered)


def _iteration_history(
    trace_mode: TraceMode, *, x_exact: torch.Tensor | None = None
) -> IterationHistory:
    """Create iteration history for the requested trace mode.

    Always returns a real ``IterationHistory`` object; for ``TraceMode.DISABLED``,
    the object is configured to be a no-op (its ``log_iteration()`` method returns
    early). This eliminates the need for None checks elsewhere.
    """
    return IterationHistory(mode=trace_mode, x_exact=x_exact)
