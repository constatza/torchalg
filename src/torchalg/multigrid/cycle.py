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

A cycle may also take an ``export`` (``CycleExport``) that compiles the whole prepared
hierarchy into one ``CompiledCycle`` at ``prepare`` time; ``apply`` then runs that for
every right-hand side it takes and recurses through the torch levels otherwise. The
sparse presets inject the device registry ``sparse.preconditioners.amg.export_cycle``;
the default keeps the torch cycle.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from .coarse_solve import CoarseSolverFactory, HierarchyNotPreparedError, lu_coarse_solver
from .hierarchy import CycleShape, MultigridHierarchy, PreparedHierarchy, prepare_hierarchy

if TYPE_CHECKING:
    from torchalg.preconditioners.base import Placement

    from .protocols import CompiledCycle, MultigridSmoother

type CycleExport = Callable[[PreparedHierarchy, CycleShape], CompiledCycle | None]
"""Compiles a prepared hierarchy into one cycle of the given shape, or ``None``."""


_NOT_PREPARED = "Call cycle.prepare(hierarchy) after building a hierarchy and apply the result."


def _require_prepared(hierarchy: object) -> PreparedHierarchy:
    """Boundary check: an unprepared hierarchy can still arrive from a caller.

    Everything below ``apply`` works on ``PreparedHierarchy`` by type, so this is the
    one place that turns a forgotten ``prepare`` into a clear error.
    """
    if not isinstance(hierarchy, PreparedHierarchy):
        raise HierarchyNotPreparedError(_NOT_PREPARED)
    return hierarchy


def keep_torch_cycle(hierarchy: PreparedHierarchy, shape: CycleShape) -> None:
    """The default ``CycleExport``: compile nothing, so every apply runs the torch cycle."""
    del hierarchy, shape


def _compiled(
    prepared: PreparedHierarchy, shape: CycleShape, export: CycleExport
) -> PreparedHierarchy:
    """``prepared`` carrying the export of ``shape``; unchanged when already compiled."""
    current = prepared.compiled
    if current is not None and current.shape == shape:
        return prepared
    compiled = export(prepared, shape)
    if compiled is None and current is None:
        return prepared
    return replace(prepared, compiled=compiled)


def _compiled_of(hierarchy: PreparedHierarchy, shape: CycleShape) -> CompiledCycle | None:
    """The hierarchy's compiled cycle when it was built for ``shape``."""
    compiled = hierarchy.compiled
    return compiled if compiled is not None and compiled.shape == shape else None


def _compiled_for(
    hierarchy: PreparedHierarchy, shape: CycleShape, rhs: torch.Tensor
) -> CompiledCycle | None:
    """The hierarchy's compiled cycle when it was built for ``shape`` and takes ``rhs``."""
    compiled = _compiled_of(hierarchy, shape)
    return compiled if compiled is not None and compiled.takes(rhs) else None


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
        export (CycleExport): Compiles the prepared hierarchy into one cycle call;
            ``keep_torch_cycle`` by default.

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
        export: CycleExport = keep_torch_cycle,
    ) -> None:
        """Store the smoother, pre/post-smoothing step counts and coarse solver.

        Args:
            smoother (MultigridSmoother): Smoother applied before and after
                the coarse-grid correction.
            n_pre (int): Pre-smoothing steps.
            n_post (int): Post-smoothing steps.
            coarse_solver_factory (CoarseSolverFactory): Builds the coarsest-level
                solve once per hierarchy.
            export (CycleExport): Compiles the prepared hierarchy into one cycle call.
        """
        self._smoother = smoother
        self.placement: Placement = smoother.placement
        self._n_pre = n_pre
        self._n_post = n_post
        self._coarse_solver_factory = coarse_solver_factory
        self._export = export
        self._shape = CycleShape(gamma=1, n_pre=n_pre, n_post=n_post)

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
        prepared = prepare_hierarchy(hierarchy, self._smoother, self._coarse_solver_factory)
        return _compiled(prepared, self._shape, self._export)

    def compiled(self, hierarchy: PreparedHierarchy) -> CompiledCycle | None:
        """The compiled cycle ``apply`` runs for every operand it takes, if any.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.

        Returns:
            CompiledCycle | None: The hierarchy's compiled cycle of this cycle's shape.
        """
        return _compiled_of(hierarchy, self._shape)

    def apply(self, hierarchy: PreparedHierarchy, rhs: torch.Tensor) -> torch.Tensor:
        """Compute one V-cycle starting from the finest level.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.
            rhs (torch.Tensor): Right-hand side vector on the finest grid.

        Returns:
            torch.Tensor: Approximate solution after one V-cycle (zero
                initial guess).
        """
        prepared = _require_prepared(hierarchy)
        compiled = _compiled_for(prepared, self._shape, rhs)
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
        export (CycleExport): Compiles the prepared hierarchy into one cycle call;
            ``keep_torch_cycle`` by default.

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
        export: CycleExport = keep_torch_cycle,
    ) -> None:
        """Store the smoother, pre/post-smoothing step counts and coarse solver.

        Args:
            smoother (MultigridSmoother): Smoother applied before and after
                the coarse-grid corrections.
            n_pre (int): Pre-smoothing steps.
            n_post (int): Post-smoothing steps.
            coarse_solver_factory (CoarseSolverFactory): Builds the coarsest-level
                solve once per hierarchy.
            export (CycleExport): Compiles the prepared hierarchy into one cycle call.
        """
        self._smoother = smoother
        self.placement: Placement = smoother.placement
        self._n_pre = n_pre
        self._n_post = n_post
        self._coarse_solver_factory = coarse_solver_factory
        self._export = export
        self._shape = CycleShape(gamma=2, n_pre=n_pre, n_post=n_post)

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
        prepared = prepare_hierarchy(hierarchy, self._smoother, self._coarse_solver_factory)
        return _compiled(prepared, self._shape, self._export)

    def compiled(self, hierarchy: PreparedHierarchy) -> CompiledCycle | None:
        """The compiled cycle ``apply`` runs for every operand it takes, if any.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.

        Returns:
            CompiledCycle | None: The hierarchy's compiled cycle of this cycle's shape.
        """
        return _compiled_of(hierarchy, self._shape)

    def apply(self, hierarchy: PreparedHierarchy, rhs: torch.Tensor) -> torch.Tensor:
        """Compute one W-cycle starting from the finest level.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.
            rhs (torch.Tensor): Right-hand side vector on the finest grid.

        Returns:
            torch.Tensor: Approximate solution after one W-cycle (zero
                initial guess).
        """
        prepared = _require_prepared(hierarchy)
        compiled = _compiled_for(prepared, self._shape, rhs)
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
        ``L = sum_l L_sm_prep,l + L_c_prep``, ``S`` likewise); no compiled export.
        Apply: level ``l`` runs ``a + b`` sweeps, a residual and the two transfers, and
        below it up to two recursive cycles of level ``l + 1`` plus one product with
        ``A_{l+1}`` each and five inner products, so the cycles of level ``l`` multiply
        by at most 2 per intermediate level, so at most ``W = sum_l 2^l W_V,l + 2^{N-2} 2c^2 k``
        (``W_V,l`` the V-cycle's per-level work). With coarsening ratio ``r >= 4`` the
        sum stays within ``r / (r - 2)`` of the finest level's term.
        ``D = sum_l 2^l D_V,l + 2^{N-2} D_c`` and ``L = sum_l 2^l (L_V,l + 12)`` at most (the
        inner step's product, five inner products and updates), and ``S`` one host
        read per inner step (the early-stop test), up to ``2^{N-2} - 1`` per apply.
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
    ) -> None:
        """Store the smoother, the smoothing steps, the coarse solver and the threshold.

        Args:
            smoother (MultigridSmoother): Smoother applied around each coarse correction.
            n_pre (int): Pre-smoothing steps.
            n_post (int): Post-smoothing steps.
            coarse_solver_factory (CoarseSolverFactory): Builds the coarsest-level solve.
            threshold (float): Residual-reduction fraction that ends an inner solve early.
        """
        self._smoother = smoother
        self.placement: Placement = smoother.placement
        self._n_pre = n_pre
        self._n_post = n_post
        self._coarse_solver_factory = coarse_solver_factory
        self._threshold = threshold

    def prepare(self, hierarchy: MultigridHierarchy | PreparedHierarchy) -> PreparedHierarchy:
        """Prepare every level once (smoothers, coarsest factorization). Idempotent.

        Args:
            hierarchy (MultigridHierarchy | PreparedHierarchy): Hierarchy to prepare; an
                already prepared one is returned as is.

        Returns:
            PreparedHierarchy: Hierarchy that ``apply`` accepts.
        """
        return prepare_hierarchy(hierarchy, self._smoother, self._coarse_solver_factory)

    def apply(self, hierarchy: PreparedHierarchy, rhs: torch.Tensor) -> torch.Tensor:
        """Compute one K-cycle from the zero guess on the finest level.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.
            rhs (torch.Tensor): Right-hand side vector on the finest grid.

        Returns:
            torch.Tensor: Approximate solution after one K-cycle.
        """
        return self._cycle(_require_prepared(hierarchy), rhs, 0)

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
        rho1 = torch.dot(c, v)
        alpha1 = torch.dot(c, rhs)
        rhs_tilde = rhs - (alpha1 / rho1) * v
        if torch.linalg.vector_norm(rhs_tilde) <= self._threshold * torch.linalg.vector_norm(rhs):
            return (alpha1 / rho1) * c
        d = self._cycle(hierarchy, rhs_tilde, level_idx)
        w = matrix @ d
        gamma = torch.dot(d, v)
        beta = torch.dot(d, w)
        alpha2 = torch.dot(d, rhs_tilde)
        rho2 = beta - gamma * gamma / rho1
        return (alpha1 / rho1 - gamma * alpha2 / (rho1 * rho2)) * c + (alpha2 / rho2) * d
