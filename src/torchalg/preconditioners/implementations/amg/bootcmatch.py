"""BootCMatch preconditioner, dense sibling.

Wires ``torchalg.multigrid.bootcmatch_setup.BootCMatchSetup`` (Component E,
the TOMS Section 5 outer bootstrap loop) with this tree's own
``BootCMatchCoarsening`` (dense, ``bootcmatch_coarsening.py``) to build a
composite of independent multigrid hierarchies in ``setup()``, then applies
their composition as a fixed linear preconditioner - by default the symmetrized
``B_0, ..., B_{r-1}, ..., B_0`` (``z = B_0(r) + B_1(r - A z_0) + ...``, like symmetric
multiplicative Schwarz).

Deliberately does **not** subclass ``torchalg.multigrid.AMGPreconditioner``:
that class hard-assumes exactly one ``(hierarchy, cycle)`` pair (its
``apply`` is literally ``self._cycle.apply(self._hierarchy, residual)``,
singular), while this one owns a tuple of hierarchies.
Instead this class implements ``MatrixSetupPreconditioner`` + ``nn.Module`` directly,
the established pattern for any preconditioner owning precomputed tensor
state (``JacobiPreconditioner``, etc.): the constructor takes configuration only,
``register_buffer`` holds the bound matrix for ``.to(device/dtype)`` propagation,
never ``register_parameter`` since none of this is learnable.

Device/dtype moves: a ``.to()`` call moves the registered ``_matrix`` buffer, and the
``_apply`` override then moves every prepared hierarchy with ``utils.device.moved_to``,
once, so a preconditioner set up on the CPU stays ready after a move without
rebuilding the composite bootstrap loop (it is multiple multigrid setups, not a cheap
recompute).
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import nn

from torchalg.multigrid import KCycle, PreparedHierarchy
from torchalg.multigrid.bootcmatch_setup import BootCMatchSetup
from torchalg.multigrid.coarse_solve import lu_coarse_solver
from torchalg.preconditioners.base import (
    MatrixSetupPreconditioner,
    PreconditionerContext,
)
from torchalg.utils.bootcmatch_options import (
    TOMS_MAX_LEVELS,
    CoarseSizeRule,
    CompositeOrder,
    MatchingWeights,
    SolveCycle,
)
from torchalg.utils.device import moved_to

from ._presets import prebuilt_cycle, seeded_draw
from .bootcmatch_coarsening import BootCMatchCoarsening
from .smoothers import ForwardBackwardGaussSeidelSmoother, resolve_jacobi_default

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Self

    from torchalg.multigrid.coarse_solve import CoarseSolverFactory
    from torchalg.multigrid.protocols import MultigridCycle

    from .protocols import MultigridSmoother

__all__ = ["BootCMatchPreconditioner", "toms2018_preconditioner"]


class BootCMatchPreconditioner(MatrixSetupPreconditioner, nn.Module):
    """BootCMatch preconditioner (TOMS Sections 4-5), dense.

    Runs ``BootCMatchSetup.run`` in ``setup()`` to build a composite of
    independent multigrid hierarchies, then applies their composition as the
    preconditioner. The default symmetrized order (TOMS Section 7.3) composes
    symmetric linear cycles symmetrically, so plain PCG is valid; the one-pass
    ``CompositeOrder.MULTIPLICATIVE`` is linear but not symmetric once ``h > 1``.

    Cost:
        Dense ``(n, n)`` matrix, ``h`` the hierarchies built
        (``1 <= h <= max_hierarchies``, data dependent), dense level dimensions
        ``n_l`` and coarsest ``c`` per hierarchy, ``nu = n_pre + n_post``, weighted
        Jacobi by default. One cycle of one hierarchy costs
        ``W_cyc = sum_l [2 nu n_l^2 + 4n_l n_{l+1} + 3 nu n_l] + 2c^2``,
        ``D_cyc = sum_l (nu + 3)(ceil(log2 n_l) + 4) + 2c`` and
        ``L_cyc = sum_l (4 nu + 2) + 1`` (the V-cycle of ``vcycle_amg``'s cost, with
        the default LU coarse solve's two substitutions; the pseudo-inverse's product
        has depth ``ceil(log2 c) + 1``). One hierarchy build costs ``W_build`` =
        ``sum_l`` of ``BootCMatchCoarsening.build_transfer`` plus a Jacobi ``prepare``
        per level (an unshared ``rho(D^-1 A_l)`` estimate ``W_rho,l``) plus the coarse
        LU factorization (``2c^3 / 3``; the pseudo-inverse is ``~ c^3`` on the SPD path,
        ``~ 24c^3`` through ``pinv``).
        Setup, ``BootCMatchSetup.run``: ``h`` builds and ``R`` power-iteration rounds,
        ``R = h`` or, once ``h = max_hierarchies``, ``R = h - 1`` (a full composite
        skips its rate round); round ``j`` runs ``k_max`` sweeps of ``j`` cycles, each
        with a matvec on ``A``, and two ``A``-norms. With ``C = k_max R(R + 1) / 2``:
        ``W = h W_build + C (W_cyc + 2n^2 + n) + 4Rn^2``,
        ``D = h D_build + C (D_cyc + ceil(log2 n) + 2)``,
        ``L = h L_build + C (L_cyc + 3) + O(h)`` and
        ``S = h S_build + R`` (one ``rho`` comparison read per round). The power
        iteration, quadratic in ``R``, dominates once ``h`` exceeds 2.
        Apply: ``s`` cycles in ``composite_order`` (``s = 2h - 1`` symmetrized, the
        default; ``s = h`` multiplicative), each with one matvec on ``A``, a
        subtraction and an addition: ``W = s(W_cyc + 2n^2 + 2n)``,
        ``Q`` about ``s V(n^2 + Q_cyc / V)``, ``D = s(D_cyc + ceil(log2 n) + 3)``,
        ``L = 1 + s(L_cyc + 3)`` and ``S = 0``.
        Roofline: apply is memory-bound (dense matvecs).
        Work-depth: the ``s`` cycles are sequential (each corrects the previous
        residual), so ``D`` grows linearly with ``h``.

    Args:
        seed (int): Seed of the default random-vector source.
        draw (Callable[[int], torch.Tensor] | None): Explicit uniform
            ``[0, 1)`` source overriding ``seed``.
        max_levels (int): Maximum number of levels per hierarchy; the default is TOMS
            Section 7's 40.
        max_coarse (int | None): Stop coarsening at this many coarse nodes;
            ``None`` takes TOMS Section 7's ``40 n^(1/3)``
            (``bootcmatch_setup.toms_max_coarse``).
        matching_sweeps (int): Pairwise matchings composed into one level; the
            default 2 builds the double pairwise aggregates of TOMS Section 7 (a
            coarsening ratio up to 4).
        k_max (int): Power-iteration sweeps per outer-loop round.
        rho_desired (float): Target asymptotic convergence rate.
        max_hierarchies (int): Hard cap on the number of hierarchies in the
            composite.
        smoother (MultigridSmoother | None): Explicit solve-time smoother;
            ``None`` selects weighted Jacobi.
        smoother_omega (float | None): Damping for the default
            weighted-Jacobi solve smoother; ``None`` selects
            ``1 / rho(D^-1 A)`` per level.
        n_pre (int): Solve-time pre-smoothing sweeps.
        n_post (int): Solve-time post-smoothing sweeps.
        matching_weights (MatchingWeights): Transform of the edge weights before
            matching.
        coarse_size_rule (CoarseSizeRule): How each hierarchy's coarse-size bound
            evolves (TOMS Section 7's slow-coarsening rule or a fixed bound).
        coarse_solver (CoarseSolverFactory): Coarsest-level solve; the default
            ``lu_coarse_solver`` is TOMS Section 7's direct solve, ``pseudo_inverse_coarse_solver``
            the robust choice for a singular coarsest level.
        solve_cycle (SolveCycle): V-cycle (linear, PCG) or K-cycle (flexible CG).
        composite_order (CompositeOrder): Order of the composite's hierarchies.

    References:
        - D'Ambra, Filippone, Vassilevski (2018). BootCMatch: a Software
          Package for Bootstrap AMG Based on Graph Weighted Matching.
          ACM TOMS 44(4). Sections 4-5.
    """

    def __init__(
        self,
        seed: int = 0,
        draw: Callable[[int], torch.Tensor] | None = None,
        max_levels: int = TOMS_MAX_LEVELS,
        max_coarse: int | None = None,
        matching_sweeps: int = 2,
        k_max: int = 10,
        rho_desired: float = 0.8,
        max_hierarchies: int = 5,
        smoother: MultigridSmoother | None = None,
        smoother_omega: float | None = None,
        n_pre: int = 1,
        n_post: int = 1,
        matching_weights: MatchingWeights = MatchingWeights.LOG_PRODUCT,
        coarse_size_rule: CoarseSizeRule = CoarseSizeRule.FIXED,
        coarse_solver: CoarseSolverFactory = lu_coarse_solver,
        solve_cycle: SolveCycle = SolveCycle.V_CYCLE,
        composite_order: CompositeOrder = CompositeOrder.SYMMETRIZED,
    ) -> None:
        """Store setup hyperparameters; ``setup()`` runs the BootCMatch bootstrap loop.

        Args:
            seed (int): Seed of the default random-vector source.
            draw (Callable[[int], torch.Tensor] | None): Explicit uniform
                ``[0, 1)`` source overriding ``seed``.
            max_levels (int): Maximum number of levels per hierarchy.
            max_coarse (int | None): Stop coarsening at this many coarse nodes,
                or ``None`` for ``40 n^(1/3)``.
            matching_sweeps (int): Pairwise matchings composed into one level.
            k_max (int): Power-iteration sweeps per outer-loop round.
            rho_desired (float): Target asymptotic convergence rate.
            max_hierarchies (int): Hard cap on the number of hierarchies in
                the composite.
            smoother (MultigridSmoother | None): Explicit solve-time
                smoother, or ``None`` for weighted Jacobi.
            smoother_omega (float | None): Damping for the default
                weighted-Jacobi solve smoother.
            n_pre (int): Solve-time pre-smoothing sweeps.
            n_post (int): Solve-time post-smoothing sweeps.
            matching_weights (MatchingWeights): Transform of the edge weights.
            coarse_size_rule (CoarseSizeRule): How the coarse-size bound evolves.
            coarse_solver (CoarseSolverFactory): Coarsest-level solve.
            solve_cycle (SolveCycle): V-cycle or K-cycle.
            composite_order (CompositeOrder): Order of the composite's hierarchies.
        """
        nn.Module.__init__(self)
        self._solve_cycle = solve_cycle
        self._composite_order = composite_order
        self._cycle: MultigridCycle = _build_cycle(
            solve_cycle,
            resolve_jacobi_default(smoother, smoother_omega),
            n_pre,
            n_post,
            coarse_solver,
        )
        self.placement = self._cycle.placement
        self._bootcmatch_setup = BootCMatchSetup(
            coarsening_factory=partial(
                BootCMatchCoarsening, matching_sweeps=matching_sweeps, weights=matching_weights
            ),
            cycle=self._cycle,
            draw=draw if draw is not None else seeded_draw(seed),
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
        self._hierarchies = self._bootcmatch_setup.run(matrix)
        self._matrix = matrix
        return self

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
            self._hierarchies = tuple(self._cycle.prepare(hierarchy) for hierarchy in moved)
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
        for hierarchy in _application_order(self._hierarchies, self._composite_order):
            x = x + self._cycle.apply(hierarchy, residual - self._matrix @ x)
        return x

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: e.g. ``"BootCMatch(n_hierarchies=2)"``.
        """
        return f"BootCMatch(n_hierarchies={len(self._hierarchies)})"


def _build_cycle(
    solve_cycle: SolveCycle,
    smoother: MultigridSmoother,
    n_pre: int,
    n_post: int,
    coarse_solver: CoarseSolverFactory,
) -> MultigridCycle:
    """The solve-time cycle ``solve_cycle`` names, around ``smoother`` and ``coarse_solver``.

    Args:
        solve_cycle (SolveCycle): Cycle kind.
        smoother (MultigridSmoother): Smoother of every non-coarsest level.
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        coarse_solver (CoarseSolverFactory): Coarsest-level solve.

    Returns:
        MultigridCycle: The cycle.
    """
    match solve_cycle:
        case SolveCycle.V_CYCLE:
            return prebuilt_cycle(smoother, n_pre, n_post, coarse_solver_factory=coarse_solver)
        case SolveCycle.K_CYCLE:
            return KCycle(smoother, n_pre, n_post, coarse_solver_factory=coarse_solver)


def _application_order(
    hierarchies: tuple[PreparedHierarchy, ...], order: CompositeOrder
) -> tuple[PreparedHierarchy, ...]:
    """The hierarchies in the order one composite application visits them.

    Args:
        hierarchies (tuple[PreparedHierarchy, ...]): ``B_0, ..., B_{r-1}``.
        order (CompositeOrder): Composite order.

    Returns:
        tuple[PreparedHierarchy, ...]: ``B_0 .. B_{r-1}``, or ``B_0 .. B_{r-1} .. B_0``.
    """
    match order:
        case CompositeOrder.MULTIPLICATIVE:
            return hierarchies
        case CompositeOrder.SYMMETRIZED:
            return hierarchies + hierarchies[-2::-1]


def toms2018_preconditioner(seed: int = 0) -> BootCMatchPreconditioner:
    """BootCMatch as TOMS 2018 Section 7 runs it for Table 5 (single component).

    One hierarchy (no bootstrap, ``nboot = 1``), seeded with the constant vector;
    double pairwise unsmoothed aggregation on log-product matching weights; a coarse
    bound of ``40 n^(1/3)`` raised tenfold after slow coarsening; at most 40 levels;
    an LU coarsest solve (the paper's SuperLU, here dense); a symmetric K-cycle with two
    inner flexible-CG steps and one forward Gauss-Seidel pre- and one backward
    post-smoothing sweep on every level. Solve with flexible CG under
    ``bootcmatch_options.TOMS2018_KRYLOV`` (FCG(1), ``rtol = 1e-6``, 1000 iterations).

    Args:
        seed (int): Seed of the random source (unused by a single component, kept for
            a reproducible preconditioner).

    Returns:
        BootCMatchPreconditioner: The preset, before ``setup``.
    """
    return BootCMatchPreconditioner(
        seed=seed,
        max_levels=TOMS_MAX_LEVELS,
        matching_sweeps=2,
        max_hierarchies=1,
        smoother=ForwardBackwardGaussSeidelSmoother(),
        matching_weights=MatchingWeights.LOG_PRODUCT,
        coarse_size_rule=CoarseSizeRule.SLOW_COARSENING,
        coarse_solver=lu_coarse_solver,
        solve_cycle=SolveCycle.K_CYCLE,
        composite_order=CompositeOrder.MULTIPLICATIVE,
    )
