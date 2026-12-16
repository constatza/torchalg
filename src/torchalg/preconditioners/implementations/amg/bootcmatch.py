"""BootCMatch preconditioner, dense sibling.

Pairs ``torchalg.multigrid.bootcmatch_composite.BootCMatchComposite`` (the composite
of independent hierarchies built by ``BootCMatchSetup``, the TOMS Section 5 outer
bootstrap loop; see that module for the design) with this tree's own dense
``BootCMatchCoarsening`` (``bootcmatch_coarsening.py``), dense Jacobi default and
``lu_coarse_solver``. It exports no native PCG preconditioner: the composite applies
through its torch loop.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torchalg.multigrid.bootcmatch_composite import BootCMatchBackend, BootCMatchComposite
from torchalg.multigrid.coarse_solve import lu_coarse_solver
from torchalg.multigrid.multiplicative import CompositeOrder
from torchalg.utils.bootcmatch_options import (
    TOMS_MAX_LEVELS,
    CoarseSizeRule,
    MatchingWeights,
    SolveCycle,
)

from ._presets import prebuilt_cycle, seeded_draw
from .bootcmatch_coarsening import BootCMatchCoarsening
from .smoothers import ForwardBackwardGaussSeidelSmoother, resolve_jacobi_default

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from torchalg.multigrid.coarse_solve import CoarseSolverFactory
    from torchalg.multigrid.protocols import MultigridSmoother

__all__ = ["BootCMatchPreconditioner", "toms2018_preconditioner"]

_DENSE_BACKEND = BootCMatchBackend(
    coarsening_cls=BootCMatchCoarsening,
    prebuilt_cycle=prebuilt_cycle,
    resolve_smoother=resolve_jacobi_default,
    seeded_draw=seeded_draw,
)


class BootCMatchPreconditioner(BootCMatchComposite):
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

        Setup, ``BootCMatchSetup.run``:
            ``h`` builds and ``R`` power-iteration rounds, ``R = h`` or, once ``h =
            max_hierarchies``, ``R = h - 1`` (a full composite skips its rate round); round ``j``
            runs ``k_max`` sweeps of ``j`` cycles, each with a matvec on ``A``, and two ``A``-norms.
            With ``C = k_max R(R + 1) / 2``: ``W = h W_build + C (W_cyc + 2n^2 + n) + 4Rn^2``, ``D =
            h D_build + C (D_cyc + ceil(log2 n) + 2)``, ``L = h L_build + C (L_cyc + 3) + O(h)`` and
            ``S = h S_build + R`` (one ``rho`` comparison read per round) and ``Q = h Q_build + C
            (Q_cyc + V (n^2 + 2n)) + 4 R V n^2`` (one dense matvec on ``A`` per cycle; unverified).
            The power iteration, quadratic in ``R``, dominates once ``h`` exceeds 2.

            Complexity: ``O(h n^2 c_1 + k_max R^2 nu C_op n^2)`` time, ``O(h C_op n^2)``
            memory (``h`` dense hierarchies), ``C_op = sum_l n_l^2 / n_0^2``.

            Roofline: ``sum W / sum Q``; the power iteration and cycles are dense GEMVs
            (about 0.25 flops per byte, memory-bound), the Galerkin products compute-bound.

            Work-depth: the cycles and rounds are sequential chains; the GEMMs inside are
            parallel.
        Apply:
            ``s`` cycles in ``composite_order`` (``s = 2h - 1`` symmetrized, the default; ``s = h``
            multiplicative), each with one matvec on ``A``, a subtraction and an addition: ``W = s
            (W_cyc + 2 n^2 + 2 n)``, about ``s (nu C_op + 1)`` WU (``1 WU = 2 n^2``, one fine GEMV;
            dense operators make an SpMV a GEMV with ``Q_gemv = V (n^2 + 2 n k)`` (about)), ``Q = s
            V (n^2 + Q_cyc / V)`` (about), ``D = s (D_cyc + ceil(log2 n) + 3)``, ``L = 1 + s (L_cyc
            + 3)`` and ``S = 0``.

            Complexity: ``O(s nu C_op n^2)`` time, ``O(C_g n)`` workspace.

            Roofline: ``W/Q`` is about 0.25 flops per byte (memory-bound: dense matvecs).

            Work-depth: the ``s`` cycles are sequential (each corrects the previous
            residual), so ``D`` grows linearly with ``s``.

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

    _BACKEND = _DENSE_BACKEND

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

        Args: as the class.
        """
        super().__init__(
            seed,
            draw,
            max_levels,
            max_coarse,
            matching_sweeps,
            k_max,
            rho_desired,
            max_hierarchies,
            smoother,
            smoother_omega,
            n_pre,
            n_post,
            matching_weights,
            coarse_size_rule,
            coarse_solver,
            solve_cycle,
            composite_order,
        )


def toms2018_preconditioner(seed: int = 0) -> BootCMatchPreconditioner:
    """BootCMatch as TOMS 2018 Section 7 runs it for Table 5 (single component).

    One hierarchy (no bootstrap, ``nboot = 1``), seeded with the constant vector;
    double pairwise unsmoothed aggregation on log-product matching weights; a coarse
    bound of ``40 n^(1/3)`` raised tenfold after slow coarsening; at most 40 levels;
    an LU coarsest solve (the paper's SuperLU, here dense); a symmetric K-cycle with two
    inner flexible-CG steps and one forward Gauss-Seidel pre- and one backward
    post-smoothing sweep on every level. Solve with flexible CG under
    ``bootcmatch_options.TOMS2018_KRYLOV`` (FCG(1), ``rtol = 1e-6``, 1000 iterations).

    Cost:
        Setup:
            Constructing the preset, ``W = 0``, ``Q = 0``, ``D = 1``, ``L = 0``, ``S = 0``;
            ``setup()`` is then ``BootCMatchPreconditioner``'s with ``r = 1`` (``nboot = 1``, no
            rate rounds beyond the first hierarchy).

            Complexity: O(1) time and memory for the construction.

            Roofline: no data is touched (``W = 0``, ``Q = 0``); not a flop roofline.

            Work-depth: W/D = 0, trivial.
        Apply, per call with ``k`` columns:
            ``BootCMatchPreconditioner``'s with ``s = 1`` cycle (multiplicative, one hierarchy) and
            forward/backward Gauss-Seidel sweeps. The symmetric K-cycle's two inner flexible-CG
            steps visit each coarse level twice per level above it, ``W = k sum_l g_l (6 n_l^2 +
            4 n_l n_{l+1} + 2 n_l) + 2c^2 k`` with ``g_l = 2^l`` (unverified as a closed form;
            per visit the forward pre-sweep from zero skips its product, ``n_l^2``, the backward
            post-sweep of ``PreparedForwardBackwardGaussSeidel`` costs ``3 n_l^2 + n_l``, the
            residual ``2 n_l^2``, the transfers ``4 n_l n_{l+1}``, the correction ``n_l``),
            ``Q = V sum_l g_l (n_l^2 + 2 n_l k)`` (one dense GEMV per visit), ``D = sum_l g_l D_l``
            and ``L = sum_l g_l L_l`` with ``D_l``, ``L_l`` the per-level terms of ``VCycle``'s Cost
            (unverified), ``S = 0``.

            Complexity: O(k sum_l 2^l n_l^2) time, O(n k) memory (workspace).

            Roofline: W/Q about 0.25 flops per byte (memory-bound: dense matvecs).

            Work-depth: W/D low, level-limited (Gauss-Seidel sweeps) and sequential
            over levels.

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
