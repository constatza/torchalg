"""POD-2G preconditioner preset."""

from __future__ import annotations

from torchalg.utils.spans import CoarseBasis

from ..amg.amg import AMGPreconditioner
from ..amg.cycle import VCycle
from ..amg.protocols import MultigridSmoother
from ..amg.smoothers import JacobiSmoother
from .coarsening import PODCoarseningStrategy

DEFAULT_SMOOTHER: MultigridSmoother = JacobiSmoother()
"""Weighted Jacobi with the spectral damping ``1 / rho(D^-1 A)``. A smoother holds only
its configuration (``prepare`` returns a separate ``PreparedSmoother`` per matrix), so one
shared instance carries no state between presets."""

N_LEVELS = 2
"""POD-2G is a two-grid method: the fine level and the one POD coarse level."""


def pod2g_preconditioner(
    basis: CoarseBasis,
    *,
    smoother: MultigridSmoother = DEFAULT_SMOOTHER,
    n_pre: int = 2,
    n_post: int = 2,
) -> AMGPreconditioner:
    """Build a POD-2G preconditioner (Nikolopoulos et al. 2024, §3.3-3.4).

    A two-grid V-cycle whose prolongation and restriction are the POD ``basis`` instead of an
    algebraic aggregation, with ``smoother`` relaxing before and after the coarse correction.
    Fit the basis first with ``fit_pod``; bind the SPD system matrix later with ``.setup(A)``.
    For other coarsening or cycle combinations, use ``AMGPreconditioner`` directly with a
    ``PODCoarseningStrategy``.

    The default smoother is weighted Jacobi with damping ``1 / rho(D^-1 A)``, which keeps the
    cycle symmetric for PCG; the paper leaves the relaxation open. Pass
    ``GaussSeidelSmoother()`` for symmetric Gauss-Seidel.

    Cost:
        Dense ``(n, n)`` matrix, ``r`` the basis rank, the default two levels and
        weighted Jacobi with spectral damping, one right-hand side,
        ``nu = n_pre + n_post``, ``V = 8`` bytes per ``float64``. Building the preset is free;
        the basis fit (``fit_pod``, documented there) happens before the call.
        Dense operators: an SpMV is a dense GEMV, ``W = 2 n^2 k`` and ``Q`` about
        ``V (n^2 + 2 n k)``, so the dense tree is memory-bound at about 0.25 flops per byte.

        Setup:
            ``AMGPreconditioner.setup``: the Galerkin
            product of ``PODCoarseningStrategy.build_transfer`` (``2 n^2 r + 2 n r^2``), the Jacobi
            ``prepare`` of the fine level, whose ``rho(D^-1 A)`` estimate ``W_rho`` (``P`` Arnoldi
            passes of ``2 n^2 m + 2 n m (m + 1) + 25 m^3 + 3 n (m + 1)`` flops with CPU modified
            Gram-Schmidt, ``4 n m (m + 1)`` for the block variant registered for CUDA,
            ``m = min(n, 15)``) is not shared with the
            coarsening here, and the LU factor of the ``r x r`` coarse matrix: ``W = 2 n^2 r + 2 n
            r^2 + W_rho + 2 r^3 / 3 + O(n)``, ``Q = V (n^2 (3 + P m) + 4 n r + 2 r^2)`` (about), ``D
            = O(P m log n) + r`` (the Arnoldi chain, then the elimination), ``L = O(P m) + 12`` on a
            GPU (``O(P m^2)`` on the CPU) and ``S = P + 1`` (the Hessenberg copies, the LU
            singularity read).

            Complexity: ``O(n^2 r + P m n^2 + r^3)`` time, ``O(n r)``
            memory beyond the matrix (the basis, the coarse matrix and its factor).

            Roofline: ``sum W / sum Q``; the Galerkin GEMM leans compute-bound at ``r`` in
            the tens, the Arnoldi passes are memory-bound at about 0.25.

            Work-depth: the Arnoldi chain and the ``r``-step elimination bound the depth;
            the Galerkin product is the most parallel stage.
        Apply:
            smoother plus coarse correction, one two-grid V-cycle: ``nu`` dense fine matvecs, the
            dense restriction and prolongation with the ``n x r`` basis and one ``r x r`` LU solve,
            ``1 WU = 2 n^2`` flops (one fine GEMV), ``W = 2 nu n^2 + 4 n r + 3 nu n + 2 r^2``, about
            ``nu + 2 r / n`` WU, ``Q = V (nu n^2 + 2 n r + O(nu n) + r^2)``, ``D = (nu +
            3)(ceil(log2 n) + 4) + 2r`` approximately, ``L = 4 nu + 3`` and ``S = 0``.

            Complexity: ``O(nu n^2 + n r + r^2)`` time, ``O(n)`` workspace.

            Roofline: ``W/Q`` is about 0.25 flops per byte (memory-bound on the ``nu``
            matrix reads); the transfers add ``2 n r`` flops each, small beside the
            ``2 nu n^2`` dense matvecs here but about half of the sparse-level cycle (``4 n r``
            against ``2 (a + b) z``); the basis is dense, unlike an aggregation prolongator.

            Work-depth: apply is parallel matvecs and products except the ``2r``-step coarse
            substitution.

    Args:
        basis (CoarseBasis): Fitted POD basis ``Phi_r``, shape ``(n_dofs, r)``.
        smoother (MultigridSmoother): Pre- and post-relaxation; weighted Jacobi by default.
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.

    Returns:
        AMGPreconditioner: Wired with POD coarsening and a V-cycle; call
        ``.setup(A)`` with the SPD system matrix to build it. Its
        ``__str__`` is ``AMGPreconditioner``'s generic
        ``"AMG(n_levels=..., <coarsening>)"`` format (e.g.
        ``"AMG(n_levels=2, POD-2G(rank=10))"``), not a POD-specific override.

    References:
        - Nikolopoulos, S., Kalogeris, I., Papadopoulos, V., & Stavroulakis, G.
          (2024). AI-enhanced iterative solvers for accelerating the solution of
          large-scale parametrized systems. International Journal for Numerical
          Methods in Engineering, 125(2), e7372. doi:10.1002/nme.7372 (preprint
          arXiv:2207.02543, 2022).
    """
    return AMGPreconditioner(
        coarsening=PODCoarseningStrategy(basis),
        cycle=VCycle(smoother, n_pre=n_pre, n_post=n_post),
        n_levels=N_LEVELS,
        linear=True,
    )
