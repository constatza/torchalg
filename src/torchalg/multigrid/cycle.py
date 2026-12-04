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
registers ``"cpu"`` in the package ``__init__``, which every exportable
smoother's import does). ``apply`` runs a ``Compiled`` form for every right-hand side it
``takes``, raises ``NativeLoopUnavailable`` for a ``Refused`` one on a float64 CPU
right-hand side (no silent torch cycle on the contract), rejects an ``Undecided`` one (a move or a
load since ``prepare``) and recurses through the torch levels otherwise. Setup-time cycles
and torch references pass ``keep_torch_cycle``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, assert_never

import torch

from torchalg.execution import dispatch
from torchalg.models.execution import NativeLoopUnavailable, RefusalReason
from torchalg.utils import native
from torchalg.utils.grad_mode import reject_autograd_outside_inference

from .coarse_solve import CoarseSolverFactory, HierarchyNotPreparedError, lu_coarse_solver
from .hierarchy import (
    Compiled,
    CycleGamma,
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


_COMPILERS: dict[str, CycleCompiler] = {}

CYCLE_EXPORT_BY_DEVICE: Mapping[str, CycleCompiler] = MappingProxyType(_COMPILERS)
"""The one place that maps a device type to its whole-cycle compiler, read-only.

Filled by ``register_cycle_export`` (the sparse AMG package registers ``"cpu"``); on the
native contract an unlisted device type is ``Refused``."""


def register_cycle_export(device_type: str, compiler: CycleCompiler) -> None:
    """Make ``compiler`` compile every on-contract cycle prepared on ``device_type``.

    Args:
        device_type (str): ``torch.device.type`` the compiler serves, e.g. ``"cpu"``.
        compiler (CycleCompiler): Compiles a cycle over levels on that device, or refuses.
    """
    _COMPILERS[device_type] = compiler


def _no_compiler(levels: PreparedLevels, shape: CycleShape) -> Refused:
    """The ``CycleCompiler`` of a device nothing registered: on the contract, no native form."""
    del levels, shape
    return Refused()


def cycle_export(form: DecidedForm) -> native.PcgExport:
    """The native PCG loop's form of a cycle, or why it has none.

    The shared cycle decides the contract on the hierarchy's own finest matrix and again
    after every move and load, so a ``TorchCycle`` meets an on-contract solve only when the
    preconditioner was set up off the contract (another dtype or device):
    ``PRECONDITIONER_OFF_CONTRACT``. ``Refused`` is ``NO_EXPORT``.

    Args:
        form (DecidedForm): The cycle's decided form.

    Returns:
        native.PcgExport: The compiled cycle's export, else the refusal.
    """
    match form:
        case Compiled(cycle=compiled):
            return native.pcg_export(compiled)
        case TorchCycle(cause=cause):
            match cause:
                case TorchCycleCause.OFF_CONTRACT:
                    return RefusalReason.PRECONDITIONER_OFF_CONTRACT
                case TorchCycleCause.KEPT:
                    return RefusalReason.TORCH_CYCLE_KEPT
                case unreachable:
                    assert_never(unreachable)
        case Refused():
            return RefusalReason.NO_EXPORT
        case unreachable:
            assert_never(unreachable)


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


class _RecursiveCycle(ABC):
    """The shared shell of the V, W and K cycles: prepare, form, apply and the level recursion.

    A level pre-smooths from the zero guess, lets ``_coarse_correction`` fold in the coarse
    grid, and post-smooths; the coarsest level is the prepared direct solve. A subclass
    defines only its coarse correction.

    Args:
        smoother (MultigridSmoother): Smoother applied before and after the coarse correction.
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        coarse_solver_factory (CoarseSolverFactory): Builds the coarsest-level solve once
            per hierarchy (``prepare``).
        export (CycleExport): Decides the cycle's form at ``prepare``.
        gamma (CycleGamma): The coarse correction the compiled form of this cycle must match.
    """

    def __init__(
        self,
        smoother: MultigridSmoother,
        n_pre: int,
        n_post: int,
        coarse_solver_factory: CoarseSolverFactory,
        export: CycleExport,
        gamma: CycleGamma,
    ) -> None:
        self._smoother = smoother
        self.placement: Placement = smoother.placement
        self._n_pre = n_pre
        self._n_post = n_post
        self._coarse_solver_factory = coarse_solver_factory
        self._export = export
        self._shape = CycleShape(gamma=gamma, n_pre=n_pre, n_post=n_post)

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
        """Compute one cycle from the zero guess, starting from the finest level.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.
            rhs (torch.Tensor): Right-hand side on the finest grid.

        Returns:
            torch.Tensor: Approximate solution after one cycle.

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
        smoother = level.smoother
        # Pre-smooth from the zero initial guess (skips the A @ 0 matvec).
        x = smoother.smooth_from_zero(rhs, self._n_pre)
        x = self._coarse_correction(hierarchy, level_idx, rhs, x)
        return smoother.smooth(rhs, x, self._n_post)

    @abstractmethod
    def _coarse_correction(
        self, hierarchy: PreparedHierarchy, level_idx: int, rhs: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        """``x`` (the pre-smoothed iterate of level ``level_idx``) with the coarse grid folded in."""


class _GammaCycle(_RecursiveCycle):
    """A cycle whose coarse correction runs ``_GAMMA.corrections`` rounds of restrict, recurse, prolongate.

    Subclasses set ``_GAMMA``: ``VGamma`` for the V-cycle, ``WGamma`` for the W-cycle. The
    residual is recomputed before each round.
    """

    _GAMMA: ClassVar[VGamma | WGamma]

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
            smoother (MultigridSmoother): Smoother applied before and after the
                coarse-grid correction.
            n_pre (int): Pre-smoothing steps.
            n_post (int): Post-smoothing steps.
            coarse_solver_factory (CoarseSolverFactory): Builds the coarsest-level
                solve once per hierarchy.
            export (CycleExport): Decides the cycle's form at ``prepare``.
        """
        super().__init__(smoother, n_pre, n_post, coarse_solver_factory, export, self._GAMMA)
        self._corrections = self._GAMMA.corrections

    def _coarse_correction(
        self, hierarchy: PreparedHierarchy, level_idx: int, rhs: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        level = hierarchy.fine[level_idx]
        transfer, smoother = level.transfer, level.smoother
        for _ in range(self._corrections):
            r_coarse = transfer.restrict(smoother.residual(rhs, x))
            e_coarse = self._cycle(hierarchy, r_coarse, level_idx + 1)
            x = x + transfer.prolongate(e_coarse)
        return x


class VCycle(_GammaCycle):
    """Standard V-cycle multigrid preconditioner (gamma = 1).

    Descends the hierarchy pre-smoothing, computes a coarse-grid correction,
    then ascends post-smoothing. One recursive call per level.

    Cost:
        Notation: ``N`` levels, ``l = 0 .. N - 2`` the non-coarsest ones with ``n_l`` rows,
        ``z_l`` stored entries (``z_l = n_l^2`` for a dense level) and ``p_l`` stored entries
        of the prolongator (``n_l n_{l+1}`` dense), ``m_l`` the largest row count, ``c`` the
        coarsest dimension, ``a = n_pre``, ``b = n_post``, ``k`` right-hand-side columns,
        ``V = 8`` bytes per ``float64``, ``w`` the index width. Operator complexity
        ``C_op = sum_l z_l / z_0``, grid complexity ``C_g = sum_l n_l / n_0``. One work unit
        ``1 WU = 2 z_0 k`` is one fine SpMV. The ``sm`` terms are the smoother's own Cost.

        Setup:
            One ``smoother.prepare`` per non-coarsest level and one ``coarse_solver_factory`` call:
            ``W = sum_l W_sm_prep,l + W_c_prep`` (``W_c_prep = 2c^3 / 3`` for the default LU), ``Q =
            sum_l Q_sm_prep,l + Q_c_prep`` (``Q_c_prep = 2 V c^2`` for LU), ``D = max(max_l
            D_sm_prep,l, D_c_prep)`` (the levels are independent, though they are prepared one after
            another; ``D_c_prep = c`` for LU), ``L = sum_l L_sm_prep,l + L_c_prep`` (``L_c_prep =
            2`` for LU: the factorization and its singularity read), ``S = sum_l S_sm_prep,l + 1``
            (the LU singularity read). A Jacobi smoother adds an Arnoldi estimate per level unless
            the coarsening already paid it on the same matrix.

            Complexity: O(sum_l z_l + c^3) time, O(sum_l z_l + c^2) memory.

            Roofline: ``sum W / sum Q`` over the smoother setups is below 1 flop per byte
            (memory-bound); the dense coarsest factorization has W/Q = c / 24 flops per byte
            (compute-bound for large ``c``).

            Work-depth: W/D is level-limited by the smoother setups; the LU factorization
            is sequential in ``c`` (``D = c``).
        Apply, one cycle from the zero guess, per call with ``k`` columns:
            Per level ``a`` sweeps from zero, one residual, one restriction, one prolongation, one
            correction and ``b`` sweeps, then one coarse solve. With weighted Jacobi
            (``PreparedJacobi``) the first sweep from zero is one scaling, so
            ``W = sum_l [2(a + b) z_l + 3(a + b) n_l + 4 p_l] k + 2 c^2 k``, ``Q = sum_l [(a + b)
            z_l (V + w) + 2 p_l (V + w) + O((a + b) V n_l k)] + V c^2``, ``D = sum_l (a + b +
            3)(ceil(log2 m_l) + 4) + D_c`` (one dependent chain through every level; ``D_c = 2c``
            for the LU solve, ``ceil(log2 c) + 1`` for the pseudo-inverse), ``L = sum_l [4(a + b)
            + 2] + 1`` and ``S = 0``. In work units the cycle costs about ``(a + b) C_op + 2
            sum_l p_l / z_0`` WU, so ``C_op`` multiplies the smoothing cost of one fine level.

            Breakdown: for any smoother the work is ``sum_l [W_sm,l(a, b) + W_res,l + 4 p_l k +
            n_l k] + 2 c^2 k``, ``W_sm,l`` the smoother's own Apply cost. Gauss-Seidel sweeps
            replace ``ceil(log2 m_l)`` per sweep in the depth by the triangular depth
            ``lv_f,l + lv_b,l``.

            Complexity: O(C_op z_0 (a + b) k + c^2 k) time, O(C_g n_0 k) workspace.

            Roofline: ``sum W / sum Q`` is about 0.15 flop per byte on sparse levels
            (memory-bound); a dense level is a GEMV, also memory-bound at ``k = 1``.

            Work-depth: W is dominated by the finest level (``C_op`` near 1 to 2); D grows
            with ``N`` and the coarse solve, so a cycle has far less parallel slack than one
            SpMV.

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
        - Trottenberg, U., Oosterlee, C. W., & Schüller, A. (2001).
          Multigrid. Academic Press. Section 2.2.1.
    """

    _GAMMA = VGamma()


class WCycle(_GammaCycle):
    """W-cycle multigrid preconditioner (gamma = 2).

    Applies two sequential coarse-grid corrections per level. After the first
    correction the fine-grid residual is recomputed and restricted again before
    the second coarse solve. This doubles the coarse-grid work relative to
    V-cycle and yields a more robust convergence factor, especially for
    anisotropic or indefinite-leaning problems.

    Cost:
        Notation as in ``VCycle``. Level ``l`` is visited ``2^l`` times and the coarsest
        level ``2^(N-1)`` times per cycle (``gamma = 2`` corrections per visit).

        Setup:
            Same as ``VCycle``'s: one ``smoother.prepare`` per non-coarsest level and one coarse
            factorization, ``W = sum_l W_sm_prep,l + W_c_prep``, ``Q = sum_l Q_sm_prep,l +
            Q_c_prep``, ``D = max(max_l D_sm_prep,l, D_c_prep)``, ``L = sum_l L_sm_prep,l +
            L_c_prep``, ``S = sum_l S_sm_prep,l + 1``.

            Complexity: O(sum_l z_l + c^3) time, O(sum_l z_l + c^2) memory.

            Roofline: as ``VCycle``: memory-bound smoother setups, compute-bound dense
            coarsest factorization (W/Q = c / 24 flops per byte).

            Work-depth: as ``VCycle``: level-limited, the LU sequential in ``c``.
        Apply, one cycle from the zero guess, per call with ``k`` columns:
            Each visit runs ``a`` sweeps from zero, two rounds of (residual, restriction, recursion,
            prolongation, correction) and ``b`` sweeps. With weighted Jacobi a visit costs ``W_l =
            [(2(a + b) + 2) z_l + (3(a + b) + 2) n_l + 8 p_l] k`` and ``L_l = 4(a + b) + 7``, so ``W
            = sum_l 2^l W_l + 2^(N-1) 2 c^2 k``, ``Q = sum_l 2^l Q_V,l (1 + 1/(a + b)) + 2^(N-1) V
            c^2`` (``Q_V,l`` the V-cycle's per-level bytes; the second residual adds one SpMV per
            visit), ``D = sum_l 2^l (a + b + 5)(ceil(log2 m_l) + 4) + 2^(N-1) D_c`` (the two
            corrections are sequential: the second restricts the residual after the first), ``L =
            sum_l 2^l L_l + 2^(N-1)`` and ``S = 0``. In work units the cycle costs ``sum_l 2^l [(a +
            b + 1) z_l + 4 p_l] / z_0`` WU, the V-cycle's ``C_op`` replaced by ``C_op^W = sum_l 2^l
            z_l / z_0``. It stays within ``r / (r - 2)`` of the fine level's term only if the
            coarsening ratio ``r = z_l / z_{l+1}`` exceeds 2.

            Complexity: O(C_op^W z_0 (a + b) k + 2^(N-1) c^2 k) time, O(C_g n_0 k)
            workspace.

            Roofline: ``sum W / sum Q`` below 1 flop per byte, memory-bound as ``VCycle``.

            Work-depth: with a coarsening ratio ``n_{l+1} / n_l`` below ``1/2`` the work
            stays dominated by the finest level, but the depth and the launch count double
            per level, so on a launch-bound device a W-cycle costs about ``2^(N-1)``
            V-cycles of latency.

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
        - Trottenberg, U., Oosterlee, C. W., & Schüller, A. (2001).
          Multigrid. Academic Press. Section 2.2.2, Algorithm 2.2 (mu = 2).
        - Stuben, K. (2001). A review of algebraic multigrid.
          J. Comput. Appl. Math., 128(1-2), 281-309.
    """

    _GAMMA = WGamma()


K_CYCLE_THRESHOLD = 0.25
"""Notay's ``t``: the inner Krylov stops after one step once the residual fell below this
fraction (Notay 2010 Algorithm 3.2; the BootCMatch reference's ``rtol = 0.25``)."""


def _column_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Inner product of two vectors ``(n,)`` (0-d) or of each column of two blocks ``(n, k)``."""
    return torch.dot(a, b) if a.ndim == 1 else (a * b).sum(0)


class KCycle(_RecursiveCycle):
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
        Notation as ``VCycle``; ``s_l in {1, 2}`` the inner flexible-CG steps run on level
        ``l`` per visit (``threshold`` decides, per column).

        Setup:
            ``prepare_hierarchy``, as ``VCycle`` (``W = sum_l W_sm_prep,l + W_c_prep``, ``Q = sum_l
            Q_sm_prep,l + Q_c_prep``, ``D = max(max_l D_sm_prep,l, D_c_prep)``, ``L = sum_l
            L_sm_prep,l + L_c_prep``, ``S = sum_l S_sm_prep,l + S_c_prep``), and the compiled export
            of ``VCycle`` on the native contract (a ``NativeCycle`` of ``KCycleGamma`` shape).

            Complexity: O(sum_l z_l + c^3) time, O(sum_l z_l + c^2) memory.

            Roofline: as ``VCycle``: memory-bound smoother setups, compute-bound dense
            coarsest factorization.

            Work-depth: as ``VCycle``.
        Apply, one cycle from the zero guess, per call with ``k`` columns:
            Level ``l`` runs ``a + b`` sweeps, a residual and the two transfers, and below it ``s_l
            <= 2`` recursive cycles of level ``l + 1``, each step adding one product with
            ``A_{l+1}`` and five inner products. The cycles of level ``l`` multiply by at most 2 per
            intermediate level, so at most ``W = sum_l 2^l W_V,l + 2^(N-2) 2 c^2 k`` (``W_V,l`` the
            V-cycle's per-level work; the inner products and updates add ``O(n_l k)`` per step,
            folded into the ``2^l`` factor), ``Q = sum_l 2^l Q_V,l + 2^(N-2) V c^2``, ``D = sum_l
            2^l D_V,l + 2^(N-2) D_c``, ``L = sum_l 2^l (L_V,l + 12)`` at most (the inner step's
            product, five inner products and updates) and ``S = 2^(N-2) - 1`` at most (one host read per
            inner step, the early-stop test).

            Breakdown: the compiled cycle runs the whole apply in one call (one launch, no host
            sync), a ``k``-column block as ``k`` one-column applies (each column stops on its
            own). With coarsening ratio ``r >= 4`` the sum stays
            within ``r / (r - 2)`` of the finest level's term, so the cycle costs about ``(a + b)
            C_op^K`` WU, ``C_op^K = sum_l 2^l z_l / z_0`` (at least ``C_op`` when every step stops
            after one inner step, at most 2 per level otherwise).

            Complexity: O(C_op^K z_0 (a + b) k + 2^(N-2) c^2 k) time, O(C_g n_0 k) workspace.

            Roofline: ``sum W / sum Q`` below 1 flop per byte, memory-bound like the V-cycle.

            Work-depth: as the V-cycle in ``W``; the host reads make it latency-bound on an
            accelerator.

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
        self._gamma = KCycleGamma(threshold)
        super().__init__(smoother, n_pre, n_post, coarse_solver_factory, export, self._gamma)

    @property
    def threshold(self) -> float:
        """Residual-reduction fraction that ends an inner solve after one step."""
        return self._gamma.threshold

    def _coarse_correction(
        self, hierarchy: PreparedHierarchy, level_idx: int, rhs: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        level = hierarchy.fine[level_idx]
        transfer, smoother = level.transfer, level.smoother
        r_coarse = transfer.restrict(smoother.residual(rhs, x))
        if level_idx + 1 == len(hierarchy.fine):
            e_coarse = hierarchy.coarsest.coarse_solve(r_coarse)
        else:
            e_coarse = self._inner_krylov(hierarchy, r_coarse, level_idx + 1)
        return x + transfer.prolongate(e_coarse)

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
        ) <= self.threshold * torch.linalg.vector_norm(rhs, dim=0)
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
