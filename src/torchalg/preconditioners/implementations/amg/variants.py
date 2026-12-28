"""Concrete AMG preconditioner presets.

Ported from ``neuralls.domain.solver.preconditioners.implementations.amg.variants``
with ``NDArray`` translated to ``torch.Tensor``. Each
factory function bundles a fixed multigrid cycle and smoothed-aggregation
coarsening with a weighted-Jacobi smoother by default, returning a plain
``AMGPreconditioner``. Use these parametrizable presets instead of wiring
``AMGPreconditioner`` manually when the standard SA-AMG configuration
suffices.

Note (DIP):
    These are preset/factory functions - they wire concrete domain objects
    and forward them to ``AMGPreconditioner``, the same pattern as
    ``JacobiPreconditioner``. For custom wiring (neural coarsening,
    polynomial smoothers, etc.) use ``AMGPreconditioner`` directly.

References:
    - Vanek, P., Mandel, J., & Brezina, M. (1996). Algebraic multigrid by
      smoothed aggregation for second and fourth order elliptic problems.
      Computing, 56(3), 179-196.
    - Briggs, W. L., Henson, V. E., & McCormick, S. F. (2000).
      A Multigrid Tutorial (2nd ed.). SIAM.
    - Stuben, K. (2001). A review of algebraic multigrid.
      J. Comput. Appl. Math., 128(1-2), 281-309.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torchalg.multigrid.aggregation import IMPROVE_CANDIDATE_SWEEPS
from torchalg.multigrid.depth import DEFAULT_COARSE_LIMIT, CoarseSizeLimit

from ._jacobi_omega import SMOOTHING_NOMINAL
from .amg import AMGPreconditioner
from .coarsening import AggregationCoarsening
from .cycle import VCycle, WCycle
from .smoothers import resolve_jacobi_default

if TYPE_CHECKING:
    import torch

    from .protocols import MultigridSmoother


def vcycle_amg(
    depth: CoarseSizeLimit = DEFAULT_COARSE_LIMIT,
    smoother_omega: float | None = None,
    prolongation_omega: float | None = None,
    n_pre: int = 2,
    n_post: int = 2,
    theta: float = 0.25,
    smoother: MultigridSmoother | None = None,
    *,
    candidates: torch.Tensor | None = None,
    dofs_per_node: int = 1,
    improve_candidates: int = IMPROVE_CANDIDATE_SWEEPS,
) -> AMGPreconditioner:
    """Build an AMG preconditioner with V-cycle and smoothed aggregation (SA-AMG).

    Standard choice for SPD problems arising from elliptic PDEs. One coarse-grid
    correction per level (gamma = 1). Optimal for isotropic problems; use
    ``wcycle_amg`` when the convergence factor is poor.

    Cost:
        Dense levels ``n_0 = n > n_1 > ... > n_{N-1} = c`` (``N`` the realized level count, ``L_l = N``),
        one right-hand side, ``nu = n_pre + n_post``, ``V = 8`` bytes per ``float64``,
        weighted Jacobi with the default spectral damping (an explicit ``smoother``
        replaces the sweep terms with its own cost). Dense operators: an SpMV is a dense
        GEMV, ``W = 2 n^2 k`` and ``Q = V (n^2 + 2 n k)`` (about), so the dense tree is
        memory-bound at about 0.25 flops per byte for ``k = 1``. The operator and grid
        complexities are ``C_op = sum_l n_l^2 / n_0^2`` and ``C_g = sum_l n_l / n_0``;
        ``1 WU = 2 n^2`` flops, one fine GEMV.

        Setup:
            ``AMGPreconditioner.setup``: one ``AggregationCoarsening.build_transfer`` per
            non-coarsest level (``W_agg,l = 4 n_l^2 n_{l+1} + 2 n_{l+1}^2 n_l + 5 n_l^2 + W_rho,l``,
            see that method), one Jacobi ``prepare`` per non-coarsest level (``O(n_l)``: the ``rho``
            estimate is memoized on the level matrix and shared with the prolongator smoothing when
            both dampings are spectral), then the LU factor of the coarsest matrix (``2 c^3 / 3``).
            ``W = sum_l W_agg,l + 2 c^3 / 3 + O(sum_l n_l)``, ``Q = sum_l Q_agg,l + 2 V c^2`` with
            ``Q_agg,l = V (12 n_l^2 + 4 n_l n_{l+1})``, ``D = sum_l (3 n_l + D_rho,l) + c`` (each
            level's host aggregation and Arnoldi chain, then the elimination), ``L = sum_l (40 +
            L_rho,l) + 2`` approximately and ``S = sum_l (5 + P_l) + 1`` (per level the aggregation
            reads and ``P_l`` Hessenberg copies; the singularity read of the LU).

            Complexity: ``O(sum_l n_l^2 n_{l+1} + c^3)`` time, ``O(C_op n^2)`` memory (the
            dense level matrices and prolongators).

            Roofline: ``sum W / sum Q``; the Galerkin and smoothing GEMMs are
            compute-bound once ``n_{l+1}`` exceeds the machine balance, the strength and
            Arnoldi steps are memory-bound near 0.25; the aggregation is integer-bound.

            Work-depth: the host aggregation (``3 n_l`` steps), the Arnoldi chain and the
            ``c``-step elimination bound the depth; the GEMMs are parallel.
        Apply, one V-cycle:
            per non-coarsest level ``nu`` dense matvecs (``n_pre - 1`` sweeps from zero, the
            residual, ``n_post`` sweeps) and one restriction and one prolongation with the dense
            ``n_l x n_{l+1}`` prolongator, then one LU solve: ``W = sum_l [2 nu n_l^2 + 4 n_l
            n_{l+1} + 3 nu n_l] + 2 c^2``, about ``nu C_op`` WU, ``Q = V (sum_l [nu n_l^2 + 2 n_l
            n_{l+1} + O(nu n_l)] + c^2)``, ``D = sum_l (nu + 3)(ceil(log2 n_l) + 4) + 2c``
            approximately (the levels are visited one after the other, then the coarse
            substitutions), ``L = sum_l (4 nu + 2) + 1`` and ``S = 0``.

            Complexity: ``O(nu C_op n^2)`` time, ``O(C_g n)`` workspace.

            Roofline: ``W/Q = sum W / sum Q`` is about 0.25 flops per byte (memory-bound);
            the finest level's matvecs dominate.

            Work-depth: every term but the ``2c``-step coarse solve is a parallel matvec or
            vector update; with ``c`` in the hundreds the coarse solve sets the depth.

    Args:
        depth (CoarseSizeLimit): Coarsen until the coarsest matrix has at most
            ``depth.max_coarse`` rows (``depth.max_levels`` caps the level count); the
            default is 10 rows and 10 levels.
            3 is an unsourced-but-reasonable default for medium-sized
            problems (n ~ 100-10 000); not derived from a specific paper -
            tune per problem, or use ``TargetDimensionCoarsening``
            (``coarsening.py``) to target a coarse dimension directly.
        smoother_omega (float | None): Weighted-Jacobi relaxation damping.
            ``None`` (default) is ``(4/3) / rho(D^{-1}A)`` per level
            (``SMOOTHING_NOMINAL``: the minimax over ``[rho/2, rho]``, measured faster
            overall than PyAMG's ``1 / rho`` relaxation rule); a float fixes it.
        prolongation_omega (float | None): Damping of the Jacobi step that
            smooths the tentative prolongator. ``None`` (default) is
            ``(4/3) / rho(D^{-1}A)`` (Vanek et al. 1996, Section 3); a float
            fixes it. ``rho`` is estimated once per level while the level is
            coarsened; the smoother's own estimate happens in ``setup()``.
        n_pre (int): Pre-smoothing steps (symmetric pre/post preserves SPD).
        n_post (int): Post-smoothing steps.
        theta (float): Strength-of-connection threshold theta in (0, 1).
            Default 0.25 is a literature/practice-standard default (e.g.
            hypre BoomerAMG's ``strong_threshold``, PyAMG's
            ``smoothed_aggregation_solver``), not from Stuben (2001) - see
            ``strength_of_connection``'s docstring in ``_aggregation.py``.
        smoother (MultigridSmoother | None): Explicit solve-time smoother.
            ``None`` selects weighted Jacobi. When supplied,
            ``smoother_omega`` must remain ``None``.
        candidates (torch.Tensor | None): Fine-level near-null-space candidates
            ``(n, k)``, node-major (rigid-body modes for elasticity); ``None`` is the
            constant per dof (``AggregationCoarsening``).
        dofs_per_node (int): Dofs per node of the fine matrix.
        improve_candidates (int): Symmetric Gauss-Seidel sweeps relaxing the fine-level
            candidates on ``A x = 0`` (PyAMG's default 4); 0 keeps them as given.

    Returns:
        AMGPreconditioner: Wired with smoothed-aggregation coarsening and a
        V-cycle; call ``.setup(A)`` with the system matrix to build it.

    References:
        - Vanek, Mandel & Brezina (1996), Sections 3-4 (SA-AMG, V-cycle
          convergence).
        - Briggs, Henson & McCormick (2000), Algorithm 3.7 (V-cycle).
    """
    return AMGPreconditioner(
        coarsening=AggregationCoarsening(
            theta=theta,
            omega=prolongation_omega,
            candidates=candidates,
            dofs_per_node=dofs_per_node,
            improve_candidates=improve_candidates,
        ),
        cycle=VCycle(
            resolve_jacobi_default(smoother, smoother_omega, SMOOTHING_NOMINAL),
            n_pre=n_pre,
            n_post=n_post,
        ),
        depth=depth,
        linear=True,
    )


def wcycle_amg(
    depth: CoarseSizeLimit = DEFAULT_COARSE_LIMIT,
    smoother_omega: float | None = None,
    prolongation_omega: float | None = None,
    n_pre: int = 2,
    n_post: int = 2,
    theta: float = 0.25,
    smoother: MultigridSmoother | None = None,
    *,
    candidates: torch.Tensor | None = None,
    dofs_per_node: int = 1,
    improve_candidates: int = IMPROVE_CANDIDATE_SWEEPS,
) -> AMGPreconditioner:
    """Build an AMG preconditioner with W-cycle and smoothed aggregation (SA-AMG).

    More robust than ``vcycle_amg``: applies two coarse-grid corrections per
    level (gamma = 2), recomputing the fine-grid residual between them. Better
    convergence factors for anisotropic problems at roughly twice the coarse-grid
    cost. For isotropic SPD problems the iteration counts will be similar to or
    fewer than V-cycle.

    Cost:
        Notation, dense-operator convention (GEMV intensity about 0.25 flops per byte),
        ``C_op``, ``C_g``, WU and setup as in ``vcycle_amg`` (the coarsening and
        preparation are identical, only the cycle differs).

        Setup:
            ``W = sum_l W_agg,l + 2 c^3 / 3 + O(sum_l n_l)``, ``Q = sum_l Q_agg,l + 2 V c^2``, ``D =
            sum_l (3 n_l + D_rho,l) + c``, ``L = sum_l (40 + L_rho,l) + 2`` approximately and ``S =
            sum_l (5 + P_l) + 1``.

            Complexity: ``O(sum_l n_l^2 n_{l+1} + c^3)`` time, ``O(C_op n^2)`` memory.

            Roofline: ``sum W / sum Q`` as in ``vcycle_amg`` (GEMMs compute-bound at large
            ``n_{l+1}``, the rest memory-bound).

            Work-depth: as in ``vcycle_amg`` (host aggregation and the elimination bound the
            depth).
        Apply, one W-cycle (``gamma = 2``):
            fine level ``l`` is visited ``2^l`` times and the coarsest ``2^{N-1}`` times; each visit
            pre-smooths, then twice forms the residual, restricts, recurses and prolongates, then
            post-smooths: ``W = sum_l 2^l [2 (nu + 1) n_l^2 + 8 n_l n_{l+1} + (3 nu + 2) n_l] +
            2^{N-1} 2 c^2``, about ``(nu + 1) sum_l 2^l n_l^2 / n_0^2`` WU, ``Q = V (sum_l 2^l [(nu
            + 1) n_l^2 + 4 n_l n_{l+1} + O(nu n_l)] + 2^{N-1} c^2)``, ``D = sum_l 2^l (nu +
            4)(ceil(log2 n_l) + 4) + 2^{N-1} 2c`` approximately (every visit is sequential), ``L =
            sum_l 2^l (4 nu + 7) + 2^{N-1}`` and ``S = 0``. Against the V-cycle the finest level
            costs one extra matvec and two extra transfers per cycle; the coarse work doubles per
            level, so the coarsest solve's ``2^{N-1}`` repetitions dominate the depth for deep
            hierarchies.

            Complexity: ``O((nu + 1) sum_l 2^l n_l^2)`` time, ``O(C_g n)`` workspace.

            Roofline: ``W/Q`` is about 0.25 flops per byte (memory-bound).

            Work-depth: every visit is a sequential chain; ``W/D`` is that of the V-cycle
            divided by the repeated visits.

    Args:
        depth (CoarseSizeLimit): Coarsen until the coarsest matrix has at most
            ``depth.max_coarse`` rows (``depth.max_levels`` caps the level count); the
            default is 10 rows and 10 levels.
        smoother_omega (float | None): Relaxation damping (same role as in
            ``vcycle_amg``).
        prolongation_omega (float | None): Prolongation-smoothing damping
            (same role as in ``vcycle_amg``).
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        theta (float): Strength-of-connection threshold theta in (0, 1).
        smoother (MultigridSmoother | None): Explicit solve-time smoother.
            ``None`` selects weighted Jacobi. When supplied,
            ``smoother_omega`` must remain ``None``.
        candidates (torch.Tensor | None): Fine-level near-null-space candidates
            ``(n, k)``, node-major (rigid-body modes for elasticity); ``None`` is the
            constant per dof (``AggregationCoarsening``).
        dofs_per_node (int): Dofs per node of the fine matrix.
        improve_candidates (int): Symmetric Gauss-Seidel sweeps relaxing the fine-level
            candidates on ``A x = 0`` (PyAMG's default 4); 0 keeps them as given.

    Returns:
        AMGPreconditioner: Wired with smoothed-aggregation coarsening and a
        W-cycle.

    References:
        - Briggs, Henson & McCormick (2000), Section 3.3 (W-cycle /
          gamma-cycle).
        - Trottenberg, Oosterlee & Schuller (2001), Section 2.2.2, Algorithm
          2.2 (mu = 2).
        - Stuben (2001), "A review of algebraic multigrid", J. Comput. Appl.
          Math. 128(1-2), discusses AMG cycle complexity generally; unlike
          the strength-of-connection formula elsewhere in this codebase
          (which was verified against this same paper and found to be
          misattributed - see ``_aggregation.py``), the specific section
          number for this citation was not independently verified against
          the paper text (paywalled) - cited for the general topic only.
    """
    return AMGPreconditioner(
        coarsening=AggregationCoarsening(
            theta=theta,
            omega=prolongation_omega,
            candidates=candidates,
            dofs_per_node=dofs_per_node,
            improve_candidates=improve_candidates,
        ),
        cycle=WCycle(
            resolve_jacobi_default(smoother, smoother_omega, SMOOTHING_NOMINAL),
            n_pre=n_pre,
            n_post=n_post,
        ),
        depth=depth,
        linear=True,
    )
