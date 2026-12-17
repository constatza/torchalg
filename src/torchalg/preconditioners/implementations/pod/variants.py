"""POD-2G preconditioner preset."""

from __future__ import annotations

import torch

from torchalg.multigrid.jacobi import PreparedJacobi
from torchalg.multigrid.multiplicative import CompositeOrder, MultiplicativeComposite
from torchalg.multigrid.protocols import ExposesCycleForm, PreparedSmoother
from torchalg.preconditioners.base import Placement
from torchalg.sparse.preconditioners.amg.smoothers import JacobiSmoother as SparseJacobiSmoother
from torchalg.utils.spans import CoarseBasis

from ..amg.amg import AMGPreconditioner
from ..amg.cycle import VCycle
from ..amg.protocols import MultigridSmoother
from ..amg.smoothers import JacobiSmoother
from .coarsening import PODCoarseningStrategy


class _LayoutJacobiSmoother:
    """Weighted Jacobi with the spectral damping ``1 / rho(D^-1 A)`` for a dense or a sparse-CSR level.

    A POD basis is dense whatever the fine matrix's layout, so one preset serves both, but
    the dense and the sparse ``JacobiSmoother`` each prepare one layout only (the dense one
    reads ``torch.diagonal``, which a CSR tensor lacks). ``prepare`` hands the level to the
    one that matches its layout.
    """

    placement = Placement.SPMV_BOUND

    def __init__(self) -> None:
        self._dense = JacobiSmoother()
        self._sparse = SparseJacobiSmoother()

    def prepare(self, A: torch.Tensor) -> PreparedSmoother:
        """Prepare weighted Jacobi for ``A`` in its own layout.

        Args:
            A (torch.Tensor): Level matrix, dense or sparse CSR.

        Returns:
            PreparedSmoother: The dense or sparse Jacobi bound to ``A``.
        """
        if A.layout == torch.sparse_csr:
            return self._sparse.prepare(A)
        return self._dense.prepare(A)


DEFAULT_SMOOTHER: MultigridSmoother = _LayoutJacobiSmoother()
"""Weighted Jacobi with the spectral damping ``1 / rho(D^-1 A)``, dense or sparse CSR by the
level's layout. A smoother holds only its configuration (``prepare`` returns a separate
``PreparedSmoother`` per matrix), so one shared instance carries no state between presets."""

N_LEVELS = 2
"""POD-2G is a two-grid method: the fine level and the one POD coarse level."""


class _SweeplessSmoother:
    """The smoother of a cycle that runs no sweep, for a dense or a sparse-CSR level alike.

    ``prepare`` binds the level matrix in a ``PreparedJacobi`` (the form the native cycle
    compiler takes, which multiplies by dense and CSR matrices with the same ``@``) whose
    ``diag_inv`` is zero: no sweep reads it, because ``coarse_only_pod_preconditioner``
    fixes the sweep counts at zero. It needs no diagonal and no spectral estimate, which is
    also why neither the dense nor the sparse ``JacobiSmoother`` is used: each prepares one
    layout only, and a smoother that never runs should not pick a layout.
    """

    placement = Placement.SPMV_BOUND

    def prepare(self, A: torch.Tensor) -> PreparedJacobi:
        """Bind ``A`` with a zero damped diagonal inverse.

        Args:
            A (torch.Tensor): System matrix of the fine level, dense or sparse CSR.

        Returns:
            PreparedJacobi: Bound to ``A``; its sweeps would add nothing.
        """
        return PreparedJacobi(A, torch.zeros(A.shape[0], dtype=A.dtype, device=A.device))


_SWEEPLESS_SMOOTHER = _SweeplessSmoother()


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


def coarse_only_pod_preconditioner(basis: CoarseBasis) -> AMGPreconditioner:
    """Build the coarse-only POD preconditioner: the Galerkin projection onto ``basis`` alone.

    A POD-2G cycle with no smoothing (``n_pre = n_post = 0``), so ``apply`` is
    ``z = Phi (Phi^T A Phi)^-1 Phi^T r`` and nothing else. It is the coarse correction a
    multiplicative composite runs between two smoothing cycles. It takes no smoother
    because none ever runs: a function over ``pod2g_preconditioner`` with the sweeps fixed
    at zero, instead of a ``pod2g_preconditioner`` call whose smoother the caller could
    pass and never see used. A pre-smooth of zero sweeps from the zero guess is the zero
    vector on the torch cycle and on the native cycle alike, so the coarse correction
    starts from zero and the cycle compiles natively on a float64 CPU CSR matrix.

    Cost:
        Dense ``(n, n)`` matrix or CSR with ``z = nnz(A)``, ``r`` the basis rank, one
        right-hand side, ``V = 8`` bytes per ``float64``. Building the preset is free; the
        basis fit (``fit_pod``, documented there) happens before the call.

        Setup:
            ``pod2g_preconditioner``'s without the diagonal and the spectral estimate (the smoother
            is bound with a zero diagonal inverse, ``O(n)``): the Galerkin product ``2 z r + 2 n r^2``
            and the LU factor of the ``r x r`` coarse matrix: ``W = 2 z r + 2 n r^2 + 2 r^3 / 3``,
            ``Q = V (z + 4 n r + 2 r^2) + z (V + w) + n w`` (about, dense ``z = n^2``; the last
            two terms are the copy of ``A`` into the compiled cycle, on the native contract
            only, ``w`` the index width), ``D = ceil(log2 n) + r``, ``L = O(1)`` and ``S = 1`` (the LU singularity read).

            Complexity: ``O(z r + n r^2 + r^3)`` time, ``O(n r)`` memory beyond the matrix.

            Roofline: the Galerkin GEMM leans compute-bound at ``r`` in the tens.

            Work-depth: the ``r``-step elimination bounds the depth.
        Apply:
            the cycle computes the fine residual ``r - A * 0`` (one product and a subtraction:
            the zero pre-smooth leaves the iterate zero, but the cycle still forms the residual,
            on the torch cycle and on the native cycle alike), restricts it, solves the ``r x r``
            LU system and prolongates, adding into the zero iterate: ``W = 2 z + 4 n r + 2 r^2 + 2 n``
            per column, ``Q = z (V + w) + V (2 n r + r^2 + 4 n)``, ``D = ceil(log2 m) +
            ceil(log2 n) + ceil(log2 r) + 2 r + 2`` (``m`` the largest row count), ``L = 6`` on
            torch (one extension call natively) and ``S = 0``.

            Complexity: ``O(z + n r + r^2)`` time, ``O(n)`` workspace.

            Roofline: ``W/Q`` is about 0.25 flops per byte (memory-bound on the dense basis
            and the one fine product).

            Work-depth: parallel products around the ``2r``-step coarse substitution.

    Args:
        basis (CoarseBasis): Fitted basis ``Phi_r``, shape ``(n_dofs, r)``.

    Returns:
        AMGPreconditioner: Wired with POD coarsening and a smoothing-free V-cycle; call
        ``.setup(A)`` with the SPD system matrix to build it.
    """
    return pod2g_preconditioner(basis, smoother=_SWEEPLESS_SMOOTHER, n_pre=0, n_post=0)


def smoothed_pod_preconditioner(
    relaxation: ExposesCycleForm, basis: CoarseBasis
) -> MultiplicativeComposite:
    """Build ``B_TL``: a whole preconditioner ``M`` as the smoother of a POD coarse space.

    The symmetrized multiplicative composite of ``M`` and the coarse-only POD correction
    ``C = Phi (Phi^T A Phi)^-1 Phi^T``, visited ``M, C, M``: ``z = M r``,
    ``z += C (r - A z)``, ``z += M (r - A z)``. That is the two-level method whose error
    propagator is ``(I - M A)(I - C A)(I - M A)``, so a symmetric ``M`` gives a symmetric
    ``B_TL`` and PCG applies. ``B_TL`` is positive definite, and the two-level bound holds,
    when ``||I - M A||_A < 1``: the caller's ``M`` must converge on its own (a smoothed
    aggregation V-cycle does on an SPD matrix). On the native contract (float64 CPU CSR)
    ``M`` must compile to a single-hierarchy cycle, such as an SA V-cycle; a ``Refused``
    ``M`` and a multi-hierarchy ``M`` (a ``BootCMatchPreconditioner`` or another composite)
    make ``apply`` raise ``NativeLoopUnavailable`` rather than run a torch loop.

    ``setup(A)`` sets up the composite's own copy of ``relaxation`` on ``A``; the object
    passed in is left as it was.

    Cost:
        ``z = nnz(A)``, ``r`` the basis rank, ``m`` the largest row count, one right-hand
        side, ``V = 8`` bytes, ``w`` the index width; ``W_M``, ``Q_M``, ``D_M`` one apply
        of ``M`` and ``T_M`` its setup.

        Setup:
            ``T_M`` plus ``coarse_only_pod_preconditioner``'s setup and, on the native contract,
            the composite handle's copy of ``A``: ``W = W_T_M + 2 z r + 2 n r^2 + 2 r^3 / 3``,
            ``Q = Q_T_M + V (z + 4 n r + 2 r^2) + 2 (z (V + w) + n w)`` (a copy into the coarse
            cycle and one into the composite), ``D = D_T_M + ceil(log2 n) + r``, ``L = O(1)``
            and ``S = S_T_M + 1``.

            Complexity: that of ``M``'s setup plus ``O(z r + n r^2 + r^3)`` time.

            Roofline: that of ``M``'s setup; the Galerkin GEMM leans compute-bound.

            Work-depth: ``M``'s setup, then the ``r``-step elimination.
        Apply:
            natively, two applies of ``M``, one of ``C`` (which forms its own fine residual, one
            product) and two composite residuals (the first visit applies ``M`` to ``r`` directly):
            six ``z`` of products in all, ``W = 2 W_M + 6 z + 4 n r + 2 r^2 + 6 n``,
            ``Q = 2 Q_M + 3 z (V + w) + V (2 n r + r^2 + 10 n)``, ``D = 2 D_M + 2 r +
            ceil(log2 n) + ceil(log2 r) + 3 ceil(log2 m) + 8``, ``L = 1`` and ``S = 0`` (one
            extension call).

            Breakdown: the torch sweep differs: it also forms the product ``A * 0`` of the first
            visit, so eight ``z`` of products and ``W = 2 W_M + 8 z + 4 n r + 2 r^2 + 8 n``, and
            ``D`` gains ``ceil(log2 m) + 3``.

            Complexity: ``O(W_M + z + n r)`` time, ``O(n)`` workspace.

            Roofline: memory-bound, as ``M``'s apply and the basis products.

            Work-depth: the three visits run in sequence; each is parallel inside.

    Args:
        relaxation (ExposesCycleForm): ``M``, not yet set up, a fixed linear preconditioner
            with ``||I - M A||_A < 1`` on the matrix ``setup`` receives, compiling to a
            single-hierarchy cycle on the native contract.
        basis (CoarseBasis): Fitted coarse basis ``Phi``, shape ``(n, r)``.

    Returns:
        MultiplicativeComposite: ``B_TL``; call ``.setup(A)`` with the SPD system matrix.

    Raises:
        ValueError: If ``relaxation`` requires flexible CG.
    """
    return MultiplicativeComposite(
        (relaxation, coarse_only_pod_preconditioner(basis)), CompositeOrder.SYMMETRIZED
    )
