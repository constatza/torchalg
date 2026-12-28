"""AMG preconditioner.

Ported from ``neuralls.domain.solver.preconditioners.implementations.amg.amg``
with ``NDArray`` translated to ``torch.Tensor``.
Promoted from ``torchalg.preconditioners.implementations.amg.amg`` into this
shared, format-agnostic package - nothing in this
class commits to dense or sparse storage; see ``torchalg.multigrid``'s
package docstring.

Lifecycle and state design:
    The constructor takes configuration only (coarsening strategy, cycle, depth
    rule); ``setup(matrix)`` is the one mutating verb that binds a matrix and
    builds the prepared hierarchy. The prepared ``PreparedHierarchy`` is the
    whole prepared state - its finest level already carries the system matrix, so
    matrix and hierarchy cannot disagree and a failed ``setup`` leaves both
    untouched (the new hierarchy is built completely before it replaces the old
    one).

    The hierarchy is a plain frozen-dataclass tree of tensors, not registered
    buffers: the number of levels and their shapes depend on the coarsening
    strategy and are unknown until ``setup()`` runs, and re-registering a
    variable number of indexed buffers on every rebuild is more machinery than the
    problem needs. ``_apply`` (the ``nn.Module`` hook that ``.to()``/``.cuda()``/
    ``.double()`` etc. all funnel through) is overridden to move the hierarchy
    (``utils.device.moved_to``), so a preconditioner set up on the CPU stays ready
    after ``.to("cuda")``. A move or a load leaves the cycle's compiled copy behind, so
    both hand the moved or loaded levels back to ``cycle.prepare``, which decides the
    form again without rebuilding a level: a hierarchy that lands on the native contract
    compiles, never degrading to the torch cycle.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from torchalg.preconditioners.base import (
    BindableInputs,
    MatrixSetupPreconditioner,
    PreconditionerContext,
    PreconditionerNotReadyError,
)
from torchalg.utils import native
from torchalg.utils.device import moved_to

from .cycle import KCycle, cycle_export
from .depth import TWO_GRID, LevelCount
from .facts import hierarchy_facts
from .hierarchy import MultigridHierarchy, PreparedHierarchy, Refused, build_hierarchy
from .protocols import CompilesCycle

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Self

    from .depth import HierarchyDepth
    from .facts import HierarchyFacts
    from .hierarchy import DecidedForm
    from .protocols import CoarseningStrategy, MultigridCycle


_MIN_AMG_LEVELS = 2


class AMGPreconditioner(MatrixSetupPreconditioner, nn.Module):
    """Algebraic Multigrid preconditioner.

    Builds a multigrid hierarchy from a system matrix and applies a multigrid
    cycle as the preconditioner. Structurally implements ``BindableInputs``
    (always safe to call ``bind_inputs``/``extra_input_names``); when the
    coarsening strategy has no extra inputs, these are no-ops.

    Construction takes configuration only. Hierarchy construction is
    **explicit**: it happens in ``setup(matrix)``, which must be called once
    before the first ``apply()`` call (``apply()`` raises
    ``PreconditionerNotReadyError`` otherwise). For neural coarsening,
    ``bind_inputs`` may be called before ``setup()`` (it only forwards to the
    coarsening strategy) so the bound inputs are available when the hierarchy
    is built.

    Cost:
        Format-agnostic: the formulas hold for any injected coarsening and cycle, with ``N``
        the realized level count, ``z_l`` the stored entries of level ``l`` (``n_l^2`` when a dense
        ``CoarseningStrategy`` keeps every level a dense ``torch.Tensor``, so a level matvec
        is ``2 n_l^2 k`` regardless of the fine matrix's sparsity; ``nnz(A_l)`` when a sparse
        one keeps the non-coarsest levels sparse CSR and only the coarsest solve densifies,
        see ``torchalg.sparse.preconditioners.amg.coarse_solve``), operator complexity
        ``C_op = sum_l z_l / z_0``, grid complexity ``C_g = sum_l n_l / n_0``, ``c`` the
        coarsest order and ``k`` right-hand-side columns. One work unit is
        ``1 WU = 2 z_0 k``, one fine SpMV.

        Setup:
            ``N - 1`` ``coarsening.build_transfer`` calls in sequence (each coarse matrix is the
            next call's input) and one ``cycle.prepare``: ``W = sum_{l < N-1} W_bt,l + W_prep``, ``Q
            = sum_l Q_bt,l + Q_prep``, ``D = sum_l D_bt,l + D_prep``, ``L = sum_l L_bt,l + L_prep``
            and ``S = sum_l S_bt,l + S_prep``, with the ``bt`` terms the coarsening's
            ``build_transfer`` Cost and the ``prep`` terms the cycle's Setup Cost (smoother
            preparation per level plus the coarse factorization, ``2c^3 / 3`` flops for the default
            LU). Presets that run their own setup algorithm (adaptive, bootstrap, BootCMatch)
            document theirs. A neural coarsening or transfer adds its network's forward pass to the
            setup.

            Complexity: O(sum_l (build_transfer cost) + sum_l z_l + c^3) time,
            O(C_op z_0 + c^2) memory.

            Roofline: ``sum W / sum Q`` over the setup kernels is below 1 flop per byte
            (memory-bound); the graph steps are integer-bound (``W = 0``); the dense coarsest
            factorization (W/Q = c / 24) is the one compute-bound kernel.

            Work-depth: W/D is limited by the host-sequential aggregation or matching of each
            level and by the LU chain ``D = c``; levels build one after another.
        Apply, per call with ``k`` columns:
            One ``cycle.apply`` and nothing else: ``W = W_cycle``, ``Q = Q_cycle``, ``D = D_cycle``,
            ``L = L_cycle`` and ``S = 0``. A neural transfer adds its forward pass to every
            restriction and prolongation.

            Breakdown: for a ``VCycle`` with weighted Jacobi, in ``VCycle``'s notation, the work
            is ``sum_l [2(a + b) z_l + 3(a + b) n_l + 4 p_l] k + 2 c^2 k`` and the launch count
            ``sum_l [4(a + b) + 2] + 1``; in work units about ``(a + b) C_op + 2 sum_l p_l / z_0``
            WU (``VCycle``, ``WCycle`` and ``KCycle`` give the per-cycle work and depth).

            Complexity: O(C_op z_0 (a + b) k + c^2 k) time, O(C_g n_0 k) workspace.

            Roofline: ``sum W / sum Q`` is below 1 flop per byte, memory-bound on sparse and
            dense levels alike at ``k = 1``.

            Work-depth: the cycle is one dependent chain through the levels, so W/D is far
            below a single SpMV's.

    Args:
        coarsening (CoarseningStrategy): Strategy that builds each coarse
            level.
        cycle (MultigridCycle): Multigrid cycle to apply as preconditioner.
        depth (HierarchyDepth): When coarsening stops: ``LevelCount`` (at least 2; the
            default ``TWO_GRID`` is one coarse grid) or ``CoarseSizeLimit`` (rows of the
            coarsest matrix).
        linear (bool): Whether the preconditioner is linear (False for
            neural AMG). A ``KCycle`` is nonlinear whatever this says. Controls
            ``requires_flexible_cg``.

    Attributes:
        placement (Placement): Taken from ``cycle``, i.e. from its smoother: Jacobi
            smoothing is ``SPMV_BOUND``, Gauss-Seidel ``SEQUENTIAL_SWEEP``.
    """

    def __init__(
        self,
        coarsening: CoarseningStrategy,
        cycle: MultigridCycle,
        depth: HierarchyDepth = TWO_GRID,
        linear: bool = True,
    ) -> None:
        """Store the coarsening and cycle strategies; no matrix is bound until ``setup()``.

        Args:
            coarsening (CoarseningStrategy): Strategy that builds each
                coarse level.
            cycle (MultigridCycle): Multigrid cycle to apply as
                preconditioner.
            depth (HierarchyDepth): When coarsening stops.
            linear (bool): Whether the preconditioner is linear (False for
                neural AMG). Controls ``requires_flexible_cg``.

        Raises:
            ValueError: If ``depth`` is a ``LevelCount`` below 2 (a direct solve, not AMG).
        """
        nn.Module.__init__(self)
        if isinstance(depth, LevelCount) and depth.levels < _MIN_AMG_LEVELS:
            raise ValueError("a LevelCount depth must be at least 2 levels for AMG coarsening.")
        self._coarsening = coarsening
        self._cycle = cycle
        self.placement = cycle.placement
        self._depth = depth
        self._linear = linear
        self._hierarchy: PreparedHierarchy | None = None

    def _apply(self, fn: Callable, recurse: bool = True) -> Self:
        """Move the prepared hierarchy on a real device/dtype change.

        ``nn.Module.to()``/``.cuda()``/``.double()`` all call this, including
        ``IterativeSolverBase._place_on_device`` on every ``solve()``. The hierarchy is
        not made of buffers, so ``fn`` is probed on an empty tensor of the finest matrix's
        device and dtype (no copy of the matrix) and, when that changes either, the whole
        hierarchy (level matrices, transfers, prepared smoothers, the coarse factorization)
        is moved with ``utils.device.moved_to`` and the cycle decides its form again
        (``cycle.prepare``: the levels are reused, only the export reruns). Readiness is
        kept: setup on the CPU, then move and apply on a GPU. A dtype change casts the
        prepared state (as ``nn.Module`` casts its weights); it is not a re-setup in the new
        precision. Before ``setup()`` there is nothing to move.

        Args:
            fn (Callable): Conversion function applied to each
                parameter/buffer (see ``nn.Module._apply``).
            recurse (bool): Whether to recurse into submodules.

        Returns:
            Self: This module, per ``nn.Module._apply``'s contract.
        """
        result = super()._apply(fn, recurse=recurse)
        if self._hierarchy is not None:
            fine = self.matrix
            probe = fn(torch.empty(0, dtype=fine.dtype, device=fine.device))
            if probe.device != fine.device or probe.dtype != fine.dtype:
                moved = moved_to(self._hierarchy, probe.device, probe.dtype)
                self._hierarchy = self._cycle.prepare(moved)
        return result

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore a pickled preconditioner and let its cycle decide the loaded form again.

        A pickle carries no compiled copy (``Compiled.__reduce__``); ``cycle.prepare`` on the
        loaded levels compiles it again when they are on the native contract.

        Args:
            state (dict[str, object]): The pickled ``__dict__``.
        """
        super().__setstate__(state)
        if self._hierarchy is not None:
            self._hierarchy = self._cycle.prepare(self._hierarchy)

    # BindableInputs structural implementation ---------------------------------

    @property
    def extra_input_names(self) -> tuple[str, ...]:
        """Extra input names required by the coarsening strategy, if any.

        Returns:
            tuple[str, ...]: Names from the coarsening strategy when it
                implements ``BindableInputs``, else an empty tuple.
        """
        if isinstance(self._coarsening, BindableInputs):
            return self._coarsening.extra_input_names
        return ()

    def bind_inputs(self, **inputs: torch.Tensor) -> None:
        """Forward extra domain inputs to the coarsening strategy.

        Binding new inputs changes what the next ``setup()`` call builds;
        it does not itself rebuild or invalidate anything - call ``setup()``
        again after ``bind_inputs()`` to rebuild the hierarchy with the
        newly bound inputs.

        Args:
            **inputs (torch.Tensor): Named tensors (e.g., positions, theta).
        """
        if isinstance(self._coarsening, BindableInputs):
            self._coarsening.bind_inputs(**inputs)

    # Preconditioner -----------------------------------------------------------

    @property
    def coarsening(self) -> CoarseningStrategy:
        """The coarsening strategy building each coarse level.

        Returns:
            CoarseningStrategy: The strategy passed at construction.
        """
        return self._coarsening

    @property
    def matrix(self) -> torch.Tensor:
        """The finest-level system matrix A bound by ``setup()``.

        Returns:
            torch.Tensor: The matrix of the finest prepared level (n x n).

        Raises:
            PreconditionerNotReadyError: If ``setup()`` has not been called.
        """
        if self._hierarchy is None:
            raise PreconditionerNotReadyError(
                f"{type(self).__name__}.setup() must be called before the matrix is available."
            )
        return self._hierarchy.levels.levels[0].matrix

    @property
    def n_levels(self) -> int:
        """Number of levels of the hierarchy ``setup()`` built.

        Returns:
            int: The realized level count, the finest included.

        Raises:
            PreconditionerNotReadyError: If ``setup()`` has not been called (under a
                ``CoarseSizeLimit`` the count depends on the matrix).
        """
        if self._hierarchy is None:
            raise PreconditionerNotReadyError(
                f"{type(self).__name__}.setup() must be called before n_levels is available."
            )
        return len(self._hierarchy.levels.levels)

    @property
    def hierarchy_facts(self) -> HierarchyFacts:
        """Rows and entries of every level ``setup()`` built, with the complexities.

        Returns:
            HierarchyFacts: Per-level sizes, finest first; ``operator_complexity`` and
                ``grid_complexity`` are derived from them.

        Raises:
            PreconditionerNotReadyError: If ``setup()`` has not been called.
        """
        if self._hierarchy is None:
            raise PreconditionerNotReadyError(
                f"{type(self).__name__}.setup() must be called before hierarchy_facts is available."
            )
        return hierarchy_facts(self._hierarchy.levels)

    @property
    def requires_flexible_cg(self) -> bool:
        """Whether Flexible CG is required.

        Returns:
            bool: ``True`` for neural AMG (``linear=False``) or a ``KCycle`` (its
                inner flexible-CG solve is nonlinear in the residual); ``False`` for
                classical AMG.
        """
        return not self._linear or isinstance(self._cycle, KCycle)

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Bind ``matrix`` and build the multigrid hierarchy from it, unconditionally.

        Builds a fresh hierarchy, discarding any previously built one. Call
        again - e.g. after ``bind_inputs()`` changes an extra input, or to
        rebind to a new/changed matrix - to rebuild. If the build fails, the
        previous matrix and hierarchy are kept.

        Args:
            matrix (torch.Tensor): System matrix A (n x n).
            context (PreconditionerContext | None): Ignored (AMG hierarchy
                construction is stateless w.r.t. solver iteration).

        Returns:
            Self: This preconditioner, now ready for ``apply()``.
        """
        self._commit(self._make_hierarchy(matrix))
        return self

    def _commit(self, hierarchy: MultigridHierarchy) -> None:
        """Prepare ``hierarchy`` completely, then replace the bound state with it.

        Preparation can fail (spectral estimates, factorizations); nothing is
        assigned until it has succeeded, so a failure keeps the previous state.

        Args:
            hierarchy (MultigridHierarchy): Unprepared hierarchy of the matrix being bound.
        """
        self._hierarchy = self._cycle.prepare(hierarchy)

    @property
    def is_ready(self) -> bool:
        """Whether ``setup()`` has built the prepared hierarchy.

        Returns:
            bool: ``True`` once ``_hierarchy`` holds a ``PreparedHierarchy``.
        """
        return self._hierarchy is not None

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Apply one V-cycle (or configured cycle) to the residual.

        Args:
            residual (torch.Tensor): Current residual vector r_k.
            context (PreconditionerContext | None): Ignored (AMG cycle is
                stateless w.r.t. solver iteration).

        Returns:
            torch.Tensor: Approximate solution to Az = r from one multigrid
                cycle.

        Raises:
            PreconditionerNotReadyError: If ``setup()`` has not been called
                (also raised by the base-class guard before this method
                runs; this second check narrows ``_hierarchy`` for the type
                checker and covers a subclass bypassing the guard).
        """
        if self._hierarchy is None:
            raise PreconditionerNotReadyError(
                f"{type(self).__name__}.setup() must be called before apply()."
            )
        return self._cycle.apply(self._hierarchy, residual)

    def cycle_form(self) -> DecidedForm:
        """How ``apply`` runs, for a solver loop to apply a compiled cycle directly.

        Returns:
            DecidedForm: The cycle's form over the prepared hierarchy; ``Refused`` for a
                custom cycle that exposes no ``form``.

        Raises:
            PreconditionerNotReadyError: If ``setup()`` has not been called.
        """
        if self._hierarchy is None:
            raise PreconditionerNotReadyError(
                f"{type(self).__name__}.setup() must be called before cycle_form()."
            )
        if not isinstance(self._cycle, CompilesCycle):
            return Refused()
        return self._cycle.form(self._hierarchy)

    def native_pcg_preconditioner(self) -> native.PcgExport:
        """The native PCG loop's form of this preconditioner, or why it has none.

        Returns:
            native.PcgExport: The compiled cycle's export, else the refusal.

        Raises:
            PreconditionerNotReadyError: If ``setup()`` has not been called.
        """
        return cycle_export(self.cycle_form())

    def _make_hierarchy(self, matrix: torch.Tensor) -> MultigridHierarchy:
        """Build the unprepared hierarchy of ``matrix``.

        Called by ``setup()``, unconditionally, every time it runs. Presets
        whose levels come from their own setup algorithm override ``setup()``
        and ``_commit()`` the realized hierarchy instead.

        Args:
            matrix (torch.Tensor): Finest-level system matrix being bound.

        Returns:
            MultigridHierarchy: Levels built by the coarsening strategy.
        """
        return build_hierarchy(matrix, self._coarsening, self._depth)

    def __str__(self) -> str:
        """Human-readable structural summary.

        The generic engine formats every structural coarsening strategy
        uniformly. Feature-specific presets may override this presentation.

        Returns:
            str: e.g. ``AMG(n_levels=2, AggregationCoarsening(theta=0.25, omega=0.67))`` or
                ``AMG(max_coarse=10, max_levels=10, AggregationCoarsening(...))``.
        """
        return f"AMG({self._depth}, {self._coarsening})"

    # Private ------------------------------------------------------------------
