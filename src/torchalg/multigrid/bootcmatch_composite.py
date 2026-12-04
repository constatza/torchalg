"""The BootCMatch composite preconditioner, shared by the dense and sparse trees.

Wires ``BootCMatchSetup`` (the TOMS Section 5 outer bootstrap loop) with a tree's own
``BootCMatchCoarsening`` to build a composite of independent multigrid hierarchies in
``setup()``, then applies their composition as a fixed linear preconditioner - by default
the symmetrized ``B_0, ..., B_{r-1}, ..., B_0`` (``z = B_0(r) + B_1(r - A z_0) + ...``,
like symmetric multiplicative Schwarz).

Deliberately does **not** subclass ``AMGPreconditioner``: that class assumes exactly one
``(hierarchy, cycle)`` pair, while this one owns a tuple of hierarchies. It implements
``MatrixSetupPreconditioner`` + ``nn.Module`` directly, the pattern of every
preconditioner owning precomputed tensor state: the constructor takes configuration only,
``register_buffer`` holds the bound matrix for ``.to(device/dtype)`` propagation, never
``register_parameter`` since none of this is learnable.

Device/dtype moves: a ``.to()`` call moves the registered ``_matrix`` buffer, and the
``_apply`` override then moves every prepared hierarchy with ``utils.device.moved_to``,
once, so a preconditioner set up on the CPU stays ready after a move without rebuilding
the composite bootstrap loop (it is multiple multigrid setups, not a cheap recompute).

What differs between the trees is one ``BootCMatchBackend`` record on the subclass; a
subclass may also adopt each set of prepared hierarchies differently (``_adopt``), as the
sparse one does to decide the composite's native form.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Protocol

import torch
from torch import nn

from torchalg.preconditioners.base import MatrixSetupPreconditioner, PreconditionerContext
from torchalg.utils.bootcmatch_options import (
    CoarseBound,
    CoarseSizeRule,
    CompositeOrder,
    MatchingWeights,
    SolveCycle,
)
from torchalg.utils.device import moved_to

from .bootcmatch_setup import BootCMatchSetup
from .cycle import CycleExport, KCycle, export_registered
from .hierarchy import PreparedHierarchy

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Self

    from .bootcmatch_setup import BoundedCoarsening
    from .coarse_solve import CoarseSolverFactory
    from .protocols import MultigridCycle, MultigridSmoother

__all__ = ["BootCMatchBackend", "BootCMatchComposite"]


class PrebuiltCycleFactory(Protocol):
    """Builds a tree's V-cycle around a smoother and a coarsest-level solve."""

    def __call__(
        self,
        smoother: MultigridSmoother,
        n_pre: int,
        n_post: int,
        *,
        coarse_solver_factory: CoarseSolverFactory,
        export: CycleExport,
    ) -> MultigridCycle:
        """The V(``n_pre``, ``n_post``) cycle deciding its form with ``export``."""
        ...


class _BootCMatchCoarseningBuilder(Protocol):
    """A tree's ``BootCMatchCoarsening`` constructor, as the composite's setup calls it."""

    def __call__(
        self,
        w: torch.Tensor,
        matching_sweeps: int = ...,
        weights: MatchingWeights = ...,
        bound: CoarseBound = ...,
    ) -> BoundedCoarsening:
        """A coarsening seeded with ``w``, reporting its sweeps to ``bound``."""
        ...


@dataclass(frozen=True, slots=True)
class BootCMatchBackend:
    """What one storage format contributes to the BootCMatch composite.

    Attributes:
        coarsening_cls (_BootCMatchCoarseningBuilder): The tree's
            ``BootCMatchCoarsening``, called as ``(w, matching_sweeps=, weights=, bound=)``.
        prebuilt_cycle (PrebuiltCycleFactory): The tree's V-cycle builder.
        resolve_smoother (Callable[[MultigridSmoother | None, float | None],
            MultigridSmoother]): The solve-time smoother: the explicit one, else the
            tree's weighted Jacobi with the given damping.
        seeded_draw (Callable[[int], Callable[[int], torch.Tensor]]): ``seed -> n ->``
            uniform ``[0, 1)`` vector of length ``n``, the default random source.
        setup_export (CycleExport | None): How the bootstrap's own cycle decides its form;
            ``None`` runs the solve-time cycle itself. A tree whose solve-time cycle may
            compile sets ``keep_torch_cycle``, because the power iteration applies cycles
            whose rounding picks the later hierarchies, so it runs the torch cycle.
    """

    coarsening_cls: _BootCMatchCoarseningBuilder
    prebuilt_cycle: PrebuiltCycleFactory
    resolve_smoother: Callable[[MultigridSmoother | None, float | None], MultigridSmoother]
    seeded_draw: Callable[[int], Callable[[int], torch.Tensor]]
    setup_export: CycleExport | None = None


class BootCMatchComposite(MatrixSetupPreconditioner, nn.Module):
    """BootCMatch preconditioner (TOMS Sections 4-5); a subclass names its backend.

    The constructor takes every option explicitly: a subclass restates them with the
    defaults of its tree (the default coarsest-level solve is a storage-format choice).

    Cost:
        Symbols: ``r`` composite hierarchies, ``z = nnz(A)``, ``m`` the largest row count,
        ``k`` columns, ``V = 8`` bytes; per hierarchy ``j`` its levels ``l`` with ``z_l``,
        ``n_l`` and prolongator entries ``p_l``, coarsest order ``c_j``, operator
        complexity ``C_op,j = sum_l z_l / z`` and grid complexity ``C_g,j = sum_l n_l / n``.

        Setup:
            ``BootCMatchSetup.run`` (its Cost: ``r`` hierarchy builds and preparations, ``C = k_max
            R (R + 1) / 2`` power-iteration cycles in all, with ``R = r`` rate rounds, or ``R = r -
            1`` once ``r = max_hierarchies``) plus, when the setup cycle differs from the solve
            cycle, one extra ``cycle.prepare`` per hierarchy: ``W = sum_j (W_bt,j + W_prep,j) + C (2
            z + n + W_cyc) + R (4z + 4n)``, ``Q = sum_j (Q_bt,j + Q_prep,j) + C (z (V + w) + Q_cyc)``, ``D = sum_j
            (D_bt,j + D_prep,j) + C (D_cyc + ceil(log2 m) + 2)``, ``L = sum_j (L_bt,j + L_prep,j) +
            C (L_cyc + 2) + 12 R``, ``S = sum_j (S_bt,j + S_prep,j) + R``.

            Complexity: O(r C_op z + C C_op z) time, O(r C_op z) memory (all hierarchies are
            stored).

            Roofline: ΣW / ΣQ is below 1 flop per byte (memory-bound; the matching is
            integer-bound, W = 0).

            Work-depth: the matching rounds, the sequential levels and the ``C`` setup cycles
            chain; W/D is low, the SpMVs inside are parallel.
        Apply, per call with ``k`` columns:
            One sweep over the ``s`` cycles of ``composite_order`` (``s = 2r - 1`` symmetrized, the
            default; ``s = r`` multiplicative), each a product ``A x``, a subtraction, one cycle and
            a correction (the first product is on the zero iterate). With Jacobi V(1,1) and an LU
            coarse solve, ``W_cyc,j = sum_l (4 z_l + 6 n_l + 4 p_l) k + 2 c_j^2 k``, so ``W = s (2 z
            + 2 n) k + sum W_cyc,j`` over the ``s`` cycles (about ``(3 C_op,j + s)`` WU per
            hierarchy, ``1 WU = 2 z k``), ``Q = s z (V + w) + sum Q_cyc,j`` (one matrix read per
            use), ``D = sum [D_cyc,j + ceil(log2 m) + 3]`` over the ``s`` cycles (in sequence; the
            LU solve puts ``2 c_j`` in ``D_cyc,j``), ``L = 1 + sum (3 + L_cyc,j)`` with ``L_cyc,j =
            10 N_j - 9`` (``N_j`` levels) and ``S = 0``.

            Complexity: O(s C_op z k) time, O(n k) workspace.

            Roofline: ΣW / ΣQ is about 0.15 flop per byte (memory-bound SpMVs), as
            ``AMGPreconditioner`` per hierarchy.

            Work-depth: as ``AMGPreconditioner`` per hierarchy; the composite multiplies the
            depth by ``s``.

    Args:
        seed (int): Seed of the default random-vector source.
        draw (Callable[[int], torch.Tensor] | None): Explicit uniform ``[0, 1)`` source
            overriding ``seed``.
        max_levels (int): Maximum number of levels per hierarchy; the default is TOMS
            Section 7's 40.
        max_coarse (int | None): Stop coarsening at this many coarse nodes; ``None`` takes
            TOMS Section 7's ``40 n^(1/3)`` (``bootcmatch_setup.toms_max_coarse``).
        matching_sweeps (int): Pairwise matchings composed into one level; the default 2
            builds the double pairwise aggregates of TOMS Section 7.
        k_max (int): Power-iteration sweeps per outer-loop round.
        rho_desired (float): Target asymptotic convergence rate.
        max_hierarchies (int): Hard cap on the number of hierarchies in the composite.
        smoother (MultigridSmoother | None): Explicit solve-time smoother; ``None`` selects
            weighted Jacobi.
        smoother_omega (float | None): Damping for the default weighted-Jacobi solve
            smoother.
        n_pre (int): Solve-time pre-smoothing sweeps.
        n_post (int): Solve-time post-smoothing sweeps.
        matching_weights (MatchingWeights): Transform of the edge weights before matching.
        coarse_size_rule (CoarseSizeRule): How each hierarchy's coarse-size bound evolves.
        coarse_solver (CoarseSolverFactory): Coarsest-level solve.
        solve_cycle (SolveCycle): V-cycle (linear, PCG) or K-cycle (flexible CG).
        composite_order (CompositeOrder): Order of the composite's hierarchies.
    """

    _BACKEND: ClassVar[BootCMatchBackend]

    def __init__(
        self,
        seed: int,
        draw: Callable[[int], torch.Tensor] | None,
        max_levels: int,
        max_coarse: int | None,
        matching_sweeps: int,
        k_max: int,
        rho_desired: float,
        max_hierarchies: int,
        smoother: MultigridSmoother | None,
        smoother_omega: float | None,
        n_pre: int,
        n_post: int,
        matching_weights: MatchingWeights,
        coarse_size_rule: CoarseSizeRule,
        coarse_solver: CoarseSolverFactory,
        solve_cycle: SolveCycle,
        composite_order: CompositeOrder,
    ) -> None:
        """Store setup hyperparameters; ``setup()`` runs the BootCMatch bootstrap loop."""
        nn.Module.__init__(self)
        backend = self._BACKEND
        self._solve_cycle = solve_cycle
        self._composite_order = composite_order
        self._cycle: MultigridCycle = _build_cycle(
            backend,
            solve_cycle,
            backend.resolve_smoother(smoother, smoother_omega),
            n_pre,
            n_post,
            coarse_solver,
            export_registered,
        )
        self.placement = self._cycle.placement
        setup_cycle = (
            self._cycle
            if backend.setup_export is None
            else _build_cycle(
                backend,
                solve_cycle,
                backend.resolve_smoother(smoother, smoother_omega),
                n_pre,
                n_post,
                coarse_solver,
                backend.setup_export,
            )
        )
        self._bootcmatch_setup = BootCMatchSetup(
            coarsening_factory=partial(
                backend.coarsening_cls, matching_sweeps=matching_sweeps, weights=matching_weights
            ),
            cycle=setup_cycle,
            draw=draw if draw is not None else backend.seeded_draw(seed),
            max_levels=max_levels,
            max_coarse=max_coarse,
            k_max=k_max,
            rho_desired=rho_desired,
            max_hierarchies=max_hierarchies,
            coarse_size_rule=coarse_size_rule,
        )
        self._hierarchies: tuple[PreparedHierarchy, ...] = ()
        self._matrix: torch.Tensor
        self.register_buffer("_matrix", None)

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Run the BootCMatch bootstrap loop and store its composite hierarchies.

        Args:
            matrix (torch.Tensor): SPD system matrix A (n x n).
            context (PreconditionerContext | None): Ignored.

        Returns:
            Self: This preconditioner, now ready for ``apply()``.
        """
        hierarchies = self._bootcmatch_setup.run(matrix)
        if self._bootcmatch_setup.cycle is not self._cycle:
            hierarchies = tuple(self._cycle.prepare(hierarchy) for hierarchy in hierarchies)
        self._matrix = matrix
        self._adopt(hierarchies)
        return self

    def _adopt(self, hierarchies: tuple[PreparedHierarchy, ...]) -> None:
        """Store the composite's prepared hierarchies (``_matrix`` is already bound).

        Args:
            hierarchies (tuple[PreparedHierarchy, ...]): ``B_0, ..., B_{r-1}``, prepared by
                the solve-time cycle.
        """
        self._hierarchies = hierarchies

    @property
    def is_ready(self) -> bool:
        """Whether ``setup()`` has bound a matrix and built its hierarchies.

        Returns:
            bool: ``True`` once the ``_matrix`` buffer is set.
        """
        return self._matrix is not None

    def _apply(self, fn: Callable, recurse: bool = True) -> Self:
        """Re-bind the prepared hierarchies when the matrix buffer changes device/dtype.

        ``nn.Module.to()`` moves the ``_matrix`` buffer but not the hierarchies built from
        it, so a real move moves every prepared hierarchy (level matrices, transfers,
        smoothers, coarse factorization) with ``utils.device.moved_to``, once, here, and the
        cycle decides each one's form again (``cycle.prepare``, levels reused).

        Args:
            fn (Callable): Conversion applied to each parameter/buffer.
            recurse (bool): Whether to recurse into submodules.

        Returns:
            Self: This module.
        """
        before = None if self._matrix is None else (self._matrix.device, self._matrix.dtype)
        result = super()._apply(fn, recurse=recurse)
        if before is not None and (self._matrix.device, self._matrix.dtype) != before:
            moved = moved_to(self._hierarchies, self._matrix.device, self._matrix.dtype)
            self._adopt(tuple(self._cycle.prepare(hierarchy) for hierarchy in moved))
        return result

    @property
    def hierarchies(self) -> tuple[PreparedHierarchy, ...]:
        """The composite's hierarchies, in application order.

        Returns:
            tuple[PreparedHierarchy, ...]: ``B_0, B_1, ..., B_{r-1}``.
        """
        return self._hierarchies

    @property
    def requires_flexible_cg(self) -> bool:
        """Whether Flexible CG is required.

        Returns:
            bool: ``True`` for the K-cycle, which is nonlinear; ``False`` for the
                V-cycle, a fixed linear composite of fixed linear cycles.
        """
        return self._solve_cycle is SolveCycle.K_CYCLE

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Apply the composite correction, hierarchies in ``composite_order``.

        Args:
            residual (torch.Tensor): Current residual vector r_k.
            context (PreconditionerContext | None): Ignored (the composite
                is stateless w.r.t. solver iteration).

        Returns:
            torch.Tensor: Approximate solution to ``A z = r`` from sweeping
            every cycle of the composite order once, multiplicative-Schwarz style.
        """
        x = torch.zeros_like(residual)
        for hierarchy in application_order(self._hierarchies, self._composite_order):
            x = x + self._cycle.apply(hierarchy, residual - self._matrix @ x)
        return x

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: e.g. ``"BootCMatch(n_hierarchies=2)"``.
        """
        return f"BootCMatch(n_hierarchies={len(self._hierarchies)})"


def _build_cycle(
    backend: BootCMatchBackend,
    solve_cycle: SolveCycle,
    smoother: MultigridSmoother,
    n_pre: int,
    n_post: int,
    coarse_solver: CoarseSolverFactory,
    export: CycleExport,
) -> MultigridCycle:
    """The cycle ``solve_cycle`` names, around ``smoother`` and ``coarse_solver``.

    Args:
        backend (BootCMatchBackend): Supplies the V-cycle builder.
        solve_cycle (SolveCycle): Cycle kind.
        smoother (MultigridSmoother): Smoother of every non-coarsest level.
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        coarse_solver (CoarseSolverFactory): Coarsest-level solve.
        export (CycleExport): Decides the cycle's form at ``prepare``.

    Returns:
        MultigridCycle: The cycle.
    """
    match solve_cycle:
        case SolveCycle.V_CYCLE:
            return backend.prebuilt_cycle(
                smoother, n_pre, n_post, coarse_solver_factory=coarse_solver, export=export
            )
        case SolveCycle.K_CYCLE:
            return KCycle(
                smoother, n_pre, n_post, coarse_solver_factory=coarse_solver, export=export
            )


def application_order[T](hierarchies: tuple[T, ...], order: CompositeOrder) -> tuple[T, ...]:
    """The hierarchies (or their indices) in the order one composite application visits them.

    Args:
        hierarchies (tuple[T, ...]): ``B_0, ..., B_{r-1}``.
        order (CompositeOrder): Composite order.

    Returns:
        tuple[T, ...]: ``B_0 .. B_{r-1}``, or ``B_0 .. B_{r-1} .. B_0``.
    """
    match order:
        case CompositeOrder.MULTIPLICATIVE:
            return hierarchies
        case CompositeOrder.SYMMETRIZED:
            return hierarchies + hierarchies[-2::-1]
