"""Multigrid cycle implementations.

Ported from ``neuralls.domain.solver.preconditioners.implementations.amg.cycle``
with ``NDArray`` translated to ``torch.Tensor`` and
``numpy.linalg.solve`` replaced by a prepared (factor-once) coarsest direct solve. Both cycles are format-agnostic: every op is delegated to
the injected ``MultigridSmoother``/``TransferOperator``/coarse-solver factory,
so a sparse ``CoarseningStrategy`` keeps every non-coarsest level sparse CSR
throughout the cycle - only the coarsest-level solve is format-committing
(``lu_coarse_solver`` by default; see
``torchalg.sparse.preconditioners.amg.coarse_solve`` for the sparse-aware
adapters). Smoothers and the coarse solve are prepared once per hierarchy by
``cycle.prepare``; ``apply`` does no matrix-dependent one-off work.

Every ``VCycle``, ``WCycle`` and ``KCycle`` decides its ``CycleForm`` once, at ``prepare``, through
its ``export`` (``CycleExport``): by default ``export_registered``, which decides the
native contract here, in the shared cycle, with the predicate the native PCG loops use
(``native.native_contract`` on the finest matrix). Off the contract the form is
``TorchCycle``; on it, the compiler ``CYCLE_EXPORT_BY_DEVICE`` lists for the device
compiles the cycle or refuses it, and a device with no compiler is ``Refused``, so the
form never depends on which packages happen to be imported. The registry lives here so
that every construction path (presets, ``vcycle_amg``, a hand-built
``AMGPreconditioner``/``VCycle``, a custom ``CoarseningStrategy``) exports the same way;
the backend that compiles a cycle registers itself (``sparse.preconditioners.amg._native_cycle``
registers ``"cpu"`` when the sparse AMG package is imported, which every exportable
smoother's import does). ``apply`` runs a ``Compiled`` form for every right-hand side it
``takes``, raises ``NativeLoopUnavailable`` for a ``Refused`` one on a float64 CPU
right-hand side (no silent torch cycle on the contract), rejects an ``Undecided`` one (a move or a
load since ``prepare``) and recurses through the torch levels otherwise. Setup-time cycles
and torch references pass ``keep_torch_cycle``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, assert_never

import torch

from torchalg.execution import dispatch
from torchalg.models.execution import NativeLoopUnavailable, RefusalReason
from torchalg.utils import native
from torchalg.utils.grad_mode import reject_autograd_outside_inference

from .coarse_solve import CoarseSolverFactory, HierarchyNotPreparedError, lu_coarse_solver
from .hierarchy import (
    Compiled,
    CycleShape,
    DecidedForm,
    KCycleGamma,
    MultigridHierarchy,
    PreparedHierarchy,
    PreparedLevels,
    Refused,
    TorchCycle,
    TorchCycleCause,
    Undecided,
    VGamma,
    WGamma,
    prepare_hierarchy,
)

if TYPE_CHECKING:
    from torchalg.preconditioners.base import Placement

    from .protocols import CompiledCycle, MultigridSmoother

type CycleExport = Callable[[PreparedLevels, CycleShape], DecidedForm]
"""Decides the form of one cycle shape over prepared levels, compiling it when it can."""

type CycleCompiler = Callable[[PreparedLevels, CycleShape], Compiled | Refused]
"""Compiles one cycle shape over levels already on the native contract, or refuses it."""

_NOT_PREPARED = "Call cycle.prepare(hierarchy) after building a hierarchy and apply the result."


def _require_prepared(hierarchy: object) -> PreparedHierarchy:
    """Boundary check: an unprepared hierarchy can still arrive from a caller.

    Everything below ``apply`` works on ``PreparedHierarchy`` by type, so this is the
    one place that turns a forgotten ``prepare`` into a clear error.
    """
    if not isinstance(hierarchy, PreparedHierarchy):
        raise HierarchyNotPreparedError(_NOT_PREPARED)
    return hierarchy


def keep_torch_cycle(levels: PreparedLevels, shape: CycleShape) -> TorchCycle:
    """The export of a cycle built to run torch: every apply runs the torch cycle.

    For setup-time cycles, whose results must stay those of the torch cycle, and for a
    torch reference.
    """
    del levels, shape
    return TorchCycle(TorchCycleCause.KEPT)


CYCLE_EXPORT_BY_DEVICE: dict[str, CycleCompiler] = {}
"""The one place that maps a device type to its whole-cycle compiler.

Filled by ``register_cycle_export``; on the native contract an unlisted device type is
``Refused``."""


def register_cycle_export(device_type: str, compiler: CycleCompiler) -> None:
    """Make ``compiler`` compile every on-contract cycle prepared on ``device_type``.

    Args:
        device_type (str): ``torch.device.type`` the compiler serves, e.g. ``"cpu"``.
        compiler (CycleCompiler): Compiles a cycle over levels on that device, or refuses.
    """
    CYCLE_EXPORT_BY_DEVICE[device_type] = compiler


def _no_compiler(levels: PreparedLevels, shape: CycleShape) -> Refused:
    """The ``CycleCompiler`` of a device nothing registered: on the contract, no native form."""
    del levels, shape
    return Refused()


def export_registered(levels: PreparedLevels, shape: CycleShape) -> DecidedForm:
    """The default ``CycleExport``: decide the contract, then the device's compiler.

    Args:
        levels (PreparedLevels): Freshly prepared levels.
        shape (CycleShape): Gamma and smoothing steps of the cycle to compile.

    Returns:
        DecidedForm: ``TorchCycle`` when the finest matrix is off the native contract, else
            the registered compiler's ``Compiled`` or ``Refused`` (``Refused`` for a device
            with none).
    """
    finest = levels.levels[0].matrix
    if not native.native_contract(finest):
        return TorchCycle()
    return dispatch(CYCLE_EXPORT_BY_DEVICE, finest.device, _no_compiler)(levels, shape)


def _exported(
    hierarchy: MultigridHierarchy | PreparedHierarchy,
    smoother: MultigridSmoother,
    coarse_solver_factory: CoarseSolverFactory,
    shape: CycleShape,
    export: CycleExport,
) -> PreparedHierarchy:
    """``hierarchy`` prepared, with the form of ``shape``; unchanged when its form already is.

    A ``Refused`` hierarchy stays refused: the refusal belongs to its levels, so exporting
    them again would only repeat it.
    """
    match hierarchy:
        case PreparedHierarchy(form=Compiled(cycle=compiled)) if compiled.shape == shape:
            return hierarchy
        case PreparedHierarchy(form=Refused()):
            return hierarchy
    levels = prepare_hierarchy(hierarchy, smoother, coarse_solver_factory)
    form = export(levels, shape)
    if isinstance(hierarchy, PreparedHierarchy) and form == hierarchy.form:
        return hierarchy
    return levels.exported(form)


_UNDECIDED = (
    "A move or a load dropped the hierarchy's cycle form: call cycle.prepare(hierarchy) "
    "again before applying it."
)


def _form_of(hierarchy: PreparedHierarchy, shape: CycleShape) -> DecidedForm:
    """The hierarchy's form for a cycle of ``shape``.

    A cycle compiled for another shape is ``Refused`` here: this cycle recurses in torch,
    and on the native contract its solve refuses the native loop.

    Raises:
        HierarchyNotPreparedError: For an ``Undecided`` form.
    """
    match hierarchy.form:
        case Compiled(cycle=compiled) if compiled.shape != shape:
            return Refused()
        case Undecided():
            raise HierarchyNotPreparedError(_UNDECIDED)
        case Compiled() | TorchCycle() | Refused() as form:
            return form
        case unreachable:
            assert_never(unreachable)


def compiled_for(form: DecidedForm, rhs: torch.Tensor) -> CompiledCycle | None:
    """The compiled cycle that runs ``rhs``, or ``None`` for the torch recursion.

    ``CompiledCycle.takes`` is the one test of whether this use runs native.

    Raises:
        NativeLoopUnavailable: ``OPERAND_OFF_PREPARED`` for a ``Compiled`` form and an
            ``rhs`` off the contract it was compiled for: move the hierarchy or the ``rhs``.
        NativeLoopUnavailable: ``NO_EXPORT`` for a ``Refused`` form and a float64 CPU
            ``rhs``: on the native contract the torch cycle is no fallback.
    """
    match form:
        case Compiled(cycle=compiled):
            if not compiled.takes(rhs):
                raise NativeLoopUnavailable(RefusalReason.OPERAND_OFF_PREPARED)
            return compiled
        case Refused() if native.host_operand(rhs):
            raise NativeLoopUnavailable(RefusalReason.NO_EXPORT)
        case TorchCycle() | Refused():
            return None
        case unreachable:
            assert_never(unreachable)


class VCycle:
    """Standard V-cycle multigrid preconditioner (gamma = 1).

    Descends the hierarchy pre-smoothing, computes a coarse-grid correction,
    then ascends post-smoothing. One recursive call per level.

    Cost:
        Notation: ``N`` levels, ``l = 0 .. N - 2`` the non-coarsest ones with
        ``n_l`` rows, ``z_l`` stored entries (``z_l = n_l^2`` for a dense level) and
        ``p_l`` stored entries of the prolongator (``n_l n_{l+1}`` dense), ``m_l``
        the largest row count, ``c`` the coarsest dimension, ``a = n_pre``,
        ``b = n_post``, ``k`` right-hand-side columns, ``V = 8`` bytes per
        ``float64``. The ``sm`` terms are the smoother's own Cost.
        Setup (``prepare``, once per hierarchy): one ``smoother.prepare`` per
        non-coarsest level and one ``coarse_solver_factory`` call,
        ``W = sum_l W_sm_prep,l + W_c_prep`` (``2c^3 / 3`` for the default LU),
        ``D = max(max_l D_sm_prep,l, D_c_prep)`` (the levels are independent,
        though they are prepared one after another; ``D_c_prep = c`` for LU),
        ``L = sum_l L_sm_prep,l + L_c_prep`` (``L_c_prep = 2`` for LU: the
        factorization and its singularity read) and ``S = sum_l S_sm_prep,l + 1``
        (the LU singularity read). A Jacobi smoother adds an Arnoldi estimate per level
        unless the coarsening already paid it on the same matrix.
        Apply (one cycle from the zero guess): per level ``a`` sweeps from zero, one
        residual, one restriction, one prolongation, one correction and ``b``
        sweeps, then one coarse solve:
        ``W = sum_l [W_sm,l(a, b) + W_res,l + 4 p_l k + n_l k] + 2c^2 k``. With
        weighted Jacobi (``PreparedJacobi``) the first sweep from zero is one
        scaling, so ``W = sum_l [2(a + b) z_l + 3(a + b) n_l + 4 p_l] k + 2c^2 k``,
        ``Q`` the SpMV bytes ``(a + b) z_l(V + w)`` and transfer bytes
        ``2 p_l(V + w)`` per level plus ``O((a + b) V n_l k)`` vector passes,
        ``D = sum_l (a + b + 3)(ceil(log2 m_l) + 4) + D_c`` (the cycle is one
        dependent chain through every level; ``D_c = 2c`` for the LU solve,
        ``ceil(log2 c) + 1`` for the pseudo-inverse), ``L = sum_l [4(a + b) + 2] + 1``
        and ``S = 0``. Gauss-Seidel sweeps replace ``ceil(log2 m_l)`` per sweep by
        the triangular depth ``lv_f,l + lv_b,l``.
        Roofline: about 0.15 flop per byte on sparse levels (memory-bound); a dense
        level is a GEMV, also memory-bound at ``k = 1``.
        Work-depth: ``W`` is dominated by the finest level (operator complexity
        ``sum_l z_l / z_0`` near 1 to 2); ``D`` grows with ``N`` and the coarse
        solve, so a cycle has far less parallel slack than a single SpMV.

    Args:
        smoother (MultigridSmoother): Smoother applied before and after the
            coarse-grid correction.
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        coarse_solver_factory (CoarseSolverFactory): Builds the coarsest-level
            solve once per hierarchy (``prepare``); ``lu_coarse_solver`` by default.
        export (CycleExport): Decides the cycle's form at ``prepare``;
            ``export_registered`` by default.

    References:
        - Briggs, W. L., Henson, V. E., & McCormick, S. F. (2000).
          A Multigrid Tutorial (2nd ed.). SIAM. Algorithm 3.7, Section 3.2.
        - Trottenberg, U., Oosterlee, C. W., & Schuller, A. (2001).
          Multigrid. Academic Press. Section 2.2.1.
    """

    def __init__(
        self,
        smoother: MultigridSmoother,
        n_pre: int = 2,
        n_post: int = 2,
        coarse_solver_factory: CoarseSolverFactory = lu_coarse_solver,
        export: CycleExport = export_registered,
    ) -> None:
        """Store the smoother, pre/post-smoothing step counts and coarse solver.

        Args:
            smoother (MultigridSmoother): Smoother applied before and after
                the coarse-grid correction.
            n_pre (int): Pre-smoothing steps.
            n_post (int): Post-smoothing steps.
            coarse_solver_factory (CoarseSolverFactory): Builds the coarsest-level
                solve once per hierarchy.
            export (CycleExport): Decides the cycle's form at ``prepare``.
        """
        self._smoother = smoother
        self.placement: Placement = smoother.placement
        self._n_pre = n_pre
        self._n_post = n_post
        self._coarse_solver_factory = coarse_solver_factory
        self._export = export
        self._shape = CycleShape(gamma=VGamma(), n_pre=n_pre, n_post=n_post)

    def prepare(self, hierarchy: MultigridHierarchy | PreparedHierarchy) -> PreparedHierarchy:
        """Prepare every level once and return the prepared hierarchy.

        Binds the smoother to each non-coarsest level (diagonal inverse, spectral-radius
        damping, triangular factors, ...) and factorizes the coarsest level. Idempotent.
        The prepared state lives on the returned hierarchy, not on this cycle, so one cycle
        instance can serve many matrices.

        Args:
            hierarchy (MultigridHierarchy | PreparedHierarchy): Hierarchy from
                ``build_hierarchy``; an already prepared one is returned as is.

        Returns:
            PreparedHierarchy: Hierarchy that ``apply`` accepts.
        """
        return _exported(
            hierarchy, self._smoother, self._coarse_solver_factory, self._shape, self._export
        )

    def form(self, hierarchy: PreparedHierarchy) -> DecidedForm:
        """How ``apply`` runs over ``hierarchy``.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.

        Returns:
            DecidedForm: The hierarchy's form; ``Refused`` when compiled for another shape.

        Raises:
            HierarchyNotPreparedError: When a move or a load left the form ``Undecided``.
        """
        return _form_of(hierarchy, self._shape)

    def apply(self, hierarchy: PreparedHierarchy, rhs: torch.Tensor) -> torch.Tensor:
        """Compute one V-cycle starting from the finest level.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.
            rhs (torch.Tensor): Right-hand side vector on the finest grid.

        Returns:
            torch.Tensor: Approximate solution after one V-cycle (zero
                initial guess).

        Raises:
            NativeLoopUnavailable: ``NO_EXPORT`` when the hierarchy's form is ``Refused``
                and ``rhs`` is float64 on the CPU.
        """
        prepared = _require_prepared(hierarchy)
        reject_autograd_outside_inference(rhs)
        compiled = compiled_for(_form_of(prepared, self._shape), rhs)
        if compiled is not None:
            return compiled(rhs)
        return self._vcycle(prepared, rhs, level_idx=0)

    def _vcycle(
        self,
        hierarchy: PreparedHierarchy,
        rhs: torch.Tensor,
        level_idx: int,
    ) -> torch.Tensor:
        if level_idx == len(hierarchy.fine):
            return hierarchy.coarsest.coarse_solve(rhs)
        level = hierarchy.fine[level_idx]
        transfer, smoother = level.transfer, level.smoother

        # Pre-smooth from the zero initial guess (skips the A @ 0 matvec).
        x = smoother.smooth_from_zero(rhs, self._n_pre)

        # Restrict residual to coarse grid.
        r_fine = smoother.residual(rhs, x)
        r_coarse = transfer.restrict(r_fine)

        # Recursive coarse-grid correction.
        e_coarse = self._vcycle(hierarchy, r_coarse, level_idx + 1)

        # Prolongate and correct.
        x = x + transfer.prolongate(e_coarse)

        # Post-smooth.
        return smoother.smooth(rhs, x, self._n_post)


class WCycle:
    """W-cycle multigrid preconditioner (gamma = 2).

    Applies two sequential coarse-grid corrections per level. After the first
    correction the fine-grid residual is recomputed and restricted again before
    the second coarse solve. This doubles the coarse-grid work relative to
    V-cycle and yields a more robust convergence factor, especially for
    anisotropic or indefinite-leaning problems.

    Cost:
        Notation as in ``VCycle``. Level ``l`` is visited ``2^l`` times and the
        coarsest level ``2^(N-1)`` times per cycle.
        Setup (``prepare``) is the same as ``VCycle``'s: one ``smoother.prepare``
        per non-coarsest level and one coarse factorization,
        ``W = sum_l W_sm_prep,l + W_c_prep``,
        ``D = max(max_l D_sm_prep,l, D_c_prep)``, ``L = sum_l L_sm_prep,l + L_c_prep``,
        ``S = sum_l S_sm_prep,l + 1``.
        Apply (one cycle from the zero guess): each visit runs ``a`` sweeps from
        zero, two (residual, restriction, recursion, prolongation, correction)
        rounds and ``b`` sweeps. With weighted Jacobi a visit costs
        ``W_l = [(2(a + b) + 2) z_l + (3(a + b) + 2) n_l + 8 p_l] k`` and
        ``L_l = 4(a + b) + 7``, so
        ``W = sum_l 2^l W_l + 2^(N-1) 2c^2 k``,
        ``D = sum_l 2^l (a + b + 5)(ceil(log2 m_l) + 4) + 2^(N-1) D_c`` (the two
        corrections are sequential: the second restricts the residual after the
        first), ``L = sum_l 2^l L_l + 2^(N-1)`` and ``S = 0``.
        Work-depth: with a coarsening ratio ``n_{l+1} / n_l`` below ``1/2`` the work
        stays dominated by the finest level, but the depth and the launch count
        double per level, so on a launch-bound device a W-cycle costs about
        ``2^(N-1)`` V-cycles of latency.

    Args:
        smoother (MultigridSmoother): Smoother applied before and after the
            coarse-grid corrections.
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        coarse_solver_factory (CoarseSolverFactory): Builds the coarsest-level
            solve once per hierarchy (``prepare``); ``lu_coarse_solver`` by
            default (matches ``VCycle``'s equivalent parameter).
        export (CycleExport): Decides the cycle's form at ``prepare``;
            ``export_registered`` by default.

    References:
        - Briggs, W. L., Henson, V. E., & McCormick, S. F. (2000).
          A Multigrid Tutorial (2nd ed.). SIAM. Section 3.3, gamma-cycle
          definition.
        - Trottenberg, U., Oosterlee, C. W., & Schuller, A. (2001).
          Multigrid. Academic Press. Section 2.2.2, Algorithm 2.2 (mu = 2).
        - Stuben, K. (2001). A review of algebraic multigrid.
          J. Comput. Appl. Math., 128(1-2), 281-309.
    """

    def __init__(
        self,
        smoother: MultigridSmoother,
        n_pre: int = 2,
        n_post: int = 2,
        coarse_solver_factory: CoarseSolverFactory = lu_coarse_solver,
        export: CycleExport = export_registered,
    ) -> None:
        """Store the smoother, pre/post-smoothing step counts and coarse solver.

        Args:
            smoother (MultigridSmoother): Smoother applied before and after
                the coarse-grid corrections.
            n_pre (int): Pre-smoothing steps.
            n_post (int): Post-smoothing steps.
            coarse_solver_factory (CoarseSolverFactory): Builds the coarsest-level
                solve once per hierarchy.
            export (CycleExport): Decides the cycle's form at ``prepare``.
        """
        self._smoother = smoother
        self.placement: Placement = smoother.placement
        self._n_pre = n_pre
        self._n_post = n_post
        self._coarse_solver_factory = coarse_solver_factory
        self._export = export
        self._shape = CycleShape(gamma=WGamma(), n_pre=n_pre, n_post=n_post)

    def prepare(self, hierarchy: MultigridHierarchy | PreparedHierarchy) -> PreparedHierarchy:
        """Prepare every level once and return the prepared hierarchy.

        Binds the smoother to each non-coarsest level (diagonal inverse, spectral-radius
        damping, triangular factors, ...) and factorizes the coarsest level. Idempotent.
        The prepared state lives on the returned hierarchy, not on this cycle, so one cycle
        instance can serve many matrices.

        Args:
            hierarchy (MultigridHierarchy | PreparedHierarchy): Hierarchy from
                ``build_hierarchy``; an already prepared one is returned as is.

        Returns:
            PreparedHierarchy: Hierarchy that ``apply`` accepts.
        """
        return _exported(
            hierarchy, self._smoother, self._coarse_solver_factory, self._shape, self._export
        )

    def form(self, hierarchy: PreparedHierarchy) -> DecidedForm:
        """How ``apply`` runs over ``hierarchy``.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.

        Returns:
            DecidedForm: The hierarchy's form; ``Refused`` when compiled for another shape.

        Raises:
            HierarchyNotPreparedError: When a move or a load left the form ``Undecided``.
        """
        return _form_of(hierarchy, self._shape)

    def apply(self, hierarchy: PreparedHierarchy, rhs: torch.Tensor) -> torch.Tensor:
        """Compute one W-cycle starting from the finest level.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.
            rhs (torch.Tensor): Right-hand side vector on the finest grid.

        Returns:
            torch.Tensor: Approximate solution after one W-cycle (zero
                initial guess).

        Raises:
            NativeLoopUnavailable: ``NO_EXPORT`` when the hierarchy's form is ``Refused``
                and ``rhs`` is float64 on the CPU.
        """
        prepared = _require_prepared(hierarchy)
        reject_autograd_outside_inference(rhs)
        compiled = compiled_for(_form_of(prepared, self._shape), rhs)
        if compiled is not None:
            return compiled(rhs)
        return self._wcycle(prepared, rhs, level_idx=0)

    def _wcycle(
        self,
        hierarchy: PreparedHierarchy,
        rhs: torch.Tensor,
        level_idx: int,
    ) -> torch.Tensor:
        if level_idx == len(hierarchy.fine):
            return hierarchy.coarsest.coarse_solve(rhs)
        level = hierarchy.fine[level_idx]
        transfer, smoother = level.transfer, level.smoother

        # Pre-smooth from the zero initial guess (skips the A @ 0 matvec).
        x = smoother.smooth_from_zero(rhs, self._n_pre)

        # gamma = 2: two coarse-grid corrections, recomputing residual each time.
        for _ in range(2):
            r_fine = smoother.residual(rhs, x)
            r_coarse = transfer.restrict(r_fine)
            e_coarse = self._wcycle(hierarchy, r_coarse, level_idx + 1)
            x = x + transfer.prolongate(e_coarse)

        # Post-smooth.
        return smoother.smooth(rhs, x, self._n_post)


K_CYCLE_THRESHOLD = 0.25
"""Notay's ``t``: the inner Krylov stops after one step once the residual fell below this
fraction (Notay 2010 Algorithm 3.2; the BootCMatch reference's ``rtol = 0.25``)."""


def _column_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Inner product of two vectors ``(n,)`` (0-d) or of each column of two blocks ``(n, k)``."""
    return torch.dot(a, b) if a.ndim == 1 else (a * b).sum(0)


class KCycle:
    """Notay's K-cycle: two inner flexible-CG steps around each intermediate coarse solve.

    At every level a K-cycle pre-smooths, restricts the residual, approximately solves
    the coarse system and post-smooths, like a V-cycle; the coarse solve below an
    intermediate level is at most two flexible-CG steps preconditioned by the K-cycle of
    the next level (Notay 2010, Algorithm 3.2), stopping after one step once the
    residual drops below ``threshold`` times its start. The level just above the coarsest
    calls the direct solve. A two-level hierarchy is therefore a V-cycle. The cycle
    depends on its input nonlinearly, so the outer Krylov method must be flexible CG.

    BootCMatch TOMS 2018 Section 7 runs its single-component AMG this way (reference
    ``bcm_GAMGCycle`` with ``cycle_type = 3``, ``bcm_inneritkcycle``).

    Cost:
        Notation as ``VCycle``.
        Setup (``prepare``, once per hierarchy): ``prepare_hierarchy``, as ``VCycle``
        (``W = sum_l W_sm_prep,l + W_c_prep``, ``D = max(max_l D_sm_prep,l, D_c_prep)``,
        ``L = sum_l L_sm_prep,l + L_c_prep``, ``S`` likewise), and the compiled export of
        ``VCycle`` on the native contract (a ``NativeCycle`` of ``KCycleGamma`` shape).
        Apply: level ``l`` runs ``a + b`` sweeps, a residual and the two transfers, and
        below it up to two recursive cycles of level ``l + 1`` plus one product with
        ``A_{l+1}`` each and five inner products, so the cycles of level ``l`` multiply
        by at most 2 per intermediate level, so at most ``W = sum_l 2^l W_V,l + 2^{N-2} 2c^2 k``
        (``W_V,l`` the V-cycle's per-level work). With coarsening ratio ``r >= 4`` the
        sum stays within ``r / (r - 2)`` of the finest level's term.
        ``D = sum_l 2^l D_V,l + 2^{N-2} D_c`` and ``L = sum_l 2^l (L_V,l + 12)`` at most (the
        inner step's product, five inner products and updates), and ``S`` one host
        read per inner step (the early-stop test), up to ``2^{N-2} - 1`` per apply; the
        compiled cycle runs the whole apply in one call (``L = 1``, ``S = 0``), a
        ``k``-column block as ``k`` one-column applies (each column stops on its own).
        Roofline and work-depth: memory-bound like the V-cycle; the host reads make it
        latency-bound on an accelerator.

    Args:
        smoother (MultigridSmoother): Smoother applied before and after each coarse
            correction.
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        coarse_solver_factory (CoarseSolverFactory): Builds the coarsest-level solve once
            per hierarchy.
        threshold (float): Residual-reduction fraction that ends an inner solve after
            one step.
        export (CycleExport): Decides the form at ``prepare``; ``export_registered`` by
            default, ``keep_torch_cycle`` for a torch reference on the contract.

    References:
        - Notay, Y. (2010). An aggregation-based algebraic multigrid method. ETNA 37,
          123-146. Algorithm 3.2.
        - D'Ambra, Filippone, Vassilevski (2018). BootCMatch. ACM TOMS 44(4), Section 7.
    """

    def __init__(
        self,
        smoother: MultigridSmoother,
        n_pre: int = 1,
        n_post: int = 1,
        coarse_solver_factory: CoarseSolverFactory = lu_coarse_solver,
        threshold: float = K_CYCLE_THRESHOLD,
        export: CycleExport = export_registered,
    ) -> None:
        """Store the smoother, the smoothing steps, the coarse solver and the threshold.

        Args:
            smoother (MultigridSmoother): Smoother applied around each coarse correction.
            n_pre (int): Pre-smoothing steps.
            n_post (int): Post-smoothing steps.
            coarse_solver_factory (CoarseSolverFactory): Builds the coarsest-level solve.
            threshold (float): Residual-reduction fraction that ends an inner solve early.
            export (CycleExport): Decides the form at ``prepare``.
        """
        self._smoother = smoother
        self.placement: Placement = smoother.placement
        self._n_pre = n_pre
        self._n_post = n_post
        self._coarse_solver_factory = coarse_solver_factory
        self._threshold = threshold
        self._export = export
        self._shape = CycleShape(gamma=KCycleGamma(threshold), n_pre=n_pre, n_post=n_post)

    def prepare(self, hierarchy: MultigridHierarchy | PreparedHierarchy) -> PreparedHierarchy:
        """Prepare every level once (smoothers, coarsest factorization). Idempotent.

        Args:
            hierarchy (MultigridHierarchy | PreparedHierarchy): Hierarchy to prepare; an
                already prepared one is returned as is.

        Returns:
            PreparedHierarchy: Hierarchy that ``apply`` accepts.
        """
        return _exported(
            hierarchy, self._smoother, self._coarse_solver_factory, self._shape, self._export
        )

    def form(self, hierarchy: PreparedHierarchy) -> DecidedForm:
        """How ``apply`` runs over ``hierarchy``.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.

        Returns:
            DecidedForm: The hierarchy's form; ``Refused`` when compiled for another shape.

        Raises:
            HierarchyNotPreparedError: When a move or a load left the form ``Undecided``.
        """
        return _form_of(hierarchy, self._shape)

    def apply(self, hierarchy: PreparedHierarchy, rhs: torch.Tensor) -> torch.Tensor:
        """Compute one K-cycle from the zero guess on the finest level.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.
            rhs (torch.Tensor): Right-hand side on the finest grid, a vector ``(n,)`` or a block
                ``(n, k)`` whose columns each take their own inner steps.

        Returns:
            torch.Tensor: Approximate solution after one K-cycle.

        Raises:
            NativeLoopUnavailable: ``NO_EXPORT`` when the hierarchy's form is ``Refused``
                and ``rhs`` is float64 on the CPU.
        """
        prepared = _require_prepared(hierarchy)
        reject_autograd_outside_inference(rhs)
        compiled = compiled_for(self.form(prepared), rhs)
        if compiled is not None:
            return compiled(rhs)
        return self._cycle(prepared, rhs, 0)

    def _cycle(
        self, hierarchy: PreparedHierarchy, rhs: torch.Tensor, level_idx: int
    ) -> torch.Tensor:
        if level_idx == len(hierarchy.fine):
            return hierarchy.coarsest.coarse_solve(rhs)
        level = hierarchy.fine[level_idx]
        transfer, smoother = level.transfer, level.smoother
        x = smoother.smooth_from_zero(rhs, self._n_pre)
        r_coarse = transfer.restrict(smoother.residual(rhs, x))
        if level_idx + 1 == len(hierarchy.fine):
            e_coarse = hierarchy.coarsest.coarse_solve(r_coarse)
        else:
            e_coarse = self._inner_krylov(hierarchy, r_coarse, level_idx + 1)
        return smoother.smooth(rhs, x + transfer.prolongate(e_coarse), self._n_post)

    def _inner_krylov(
        self, hierarchy: PreparedHierarchy, rhs: torch.Tensor, level_idx: int
    ) -> torch.Tensor:
        """At most two flexible-CG steps on level ``level_idx`` from zero (Notay Alg. 3.2)."""
        matrix = hierarchy.fine[level_idx].matrix
        c = self._cycle(hierarchy, rhs, level_idx)
        v = matrix @ c
        rho1 = _column_dot(c, v)
        alpha1 = _column_dot(c, rhs)
        rhs_tilde = rhs - (alpha1 / rho1) * v
        one_step = (alpha1 / rho1) * c
        stop = torch.linalg.vector_norm(
            rhs_tilde, dim=0
        ) <= self._threshold * torch.linalg.vector_norm(rhs, dim=0)
        if stop.all():
            return one_step
        d = self._cycle(hierarchy, rhs_tilde, level_idx)
        w = matrix @ d
        gamma = _column_dot(d, v)
        beta = _column_dot(d, w)
        alpha2 = _column_dot(d, rhs_tilde)
        rho2 = beta - gamma * gamma / rho1
        two_step = (alpha1 / rho1 - gamma * alpha2 / (rho1 * rho2)) * c + (alpha2 / rho2) * d
        # Each column of a block stops on its own; a vector has the single column.
        return torch.where(stop, one_step, two_step)
