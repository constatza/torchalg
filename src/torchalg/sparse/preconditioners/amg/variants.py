"""Concrete sparse AMG preconditioner presets.

Sparse-CSR sibling of
``torchalg.preconditioners.implementations.amg.variants`` - same preset
shape (a plain factory function wiring concrete domain objects into
``AMGPreconditioner``, no new class, no behavior beyond constructor wiring,
so composition rather than inheritance), composed entirely from this package's own
sparse-native kernels/preconditioners plus the shared, format-agnostic
``torchalg.multigrid`` engine. This function *is* "the
sparse AMG orchestrator" - there is no separate sparse ``AMGPreconditioner``
class, since ``torchalg.multigrid.AMGPreconditioner`` is already
format-agnostic.

The one sparse-specific wiring detail relative to the dense presets: the
cycle's ``coarse_solver_factory`` is ``dense_lu_coarse_solver`` (``coarse_solve.py``)
instead of the bare ``torch.linalg.solve`` default, since the coarsest-level
matrix in a sparse hierarchy is still sparse CSR and ``torch.linalg.solve``
has no sparse-CSR direct-solve path.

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

from torchalg.multigrid import AMGPreconditioner, VCycle, WCycle
from torchalg.multigrid.aggregation import IMPROVE_CANDIDATE_SWEEPS
from torchalg.multigrid.depth import DEFAULT_COARSE_LIMIT, CoarseSizeLimit

from ._jacobi_omega import SMOOTHING_NOMINAL
from .coarse_solve import dense_lu_coarse_solver
from .coarsening import AggregationCoarsening
from .smoothers import resolve_jacobi_default

if TYPE_CHECKING:
    import torch

    from torchalg.multigrid.protocols import MultigridSmoother


def vcycle_amg(
    theta: float = 0.25,
    omega: float | None = None,
    depth: CoarseSizeLimit = DEFAULT_COARSE_LIMIT,
    smoother_omega: float | None = None,
    n_pre: int = 2,
    n_post: int = 2,
    smoother: MultigridSmoother | None = None,
    *,
    candidates: torch.Tensor | None = None,
    dofs_per_node: int = 1,
    improve_candidates: int = IMPROVE_CANDIDATE_SWEEPS,
) -> AMGPreconditioner:
    """Build a sparse AMG preconditioner with V-cycle and smoothed aggregation (SA-AMG).

    Sparse-CSR sibling of
    ``torchalg.preconditioners.implementations.amg.variants.vcycle_amg``.
    Every non-coarsest hierarchy level stays sparse CSR throughout setup and
    solve; only the coarsest-level direct solve densifies
    (``dense_lu_coarse_solver``).

    Cost:
        ``N`` the realized level count, non-coarsest levels ``l`` with ``n_l`` rows, ``z_l`` stored
        entries and ``p_l`` prolongator entries, coarsest dimension ``c``,
        ``a = n_pre``, ``b = n_post``, ``k`` right-hand-side columns, ``V = 8`` bytes,
        ``w`` the index width, operator complexity ``C_op = Σ z_l / z_0``, grid
        complexity ``C_g = Σ n_l / n_0``, default weighted-Jacobi smoother with
        spectral damping (an explicit ``smoother`` replaces the sweep terms with its
        own Cost).

        Setup (``AMGPreconditioner.setup``), per level:
            ``N - 1`` sparse ``AggregationCoarsening.build_transfer`` calls (``bt``, its Cost:
            strength, host aggregation, one Arnoldi estimate, prolongation smoothing ``A P0`` and
            the Galerkin product), one ``JacobiSmoother.prepare`` per level (``z_l + 3 n_l`` flops,
            the Arnoldi estimate already memoized on the level matrix when both dampings are
            spectral), then the densified coarsest LU: ``W = sum_l (W_bt,l + z_l + 3 n_l) + 2c^3 / 3
            + nu_c (2 z_0 + 7 n_0) + (z_0 - n_0)`` (``nu_c = improve_candidates`` symmetric
            Gauss-Seidel sweeps on the fine candidates), ``Q = sum_l (Q_bt,l + O(z_l (V + w))) +
            2Vc^2``, ``D = sum_l D_bt,l + c`` (the host aggregation and the Arnoldi chain of each
            level, then the elimination), ``L = sum_l (L_bt,l + 19) + 2`` and ``S = sum_l S_bt,l +
            1`` (the LU singularity read).

            Complexity: O(C_op z_0 + P m (z_0 + n_0 m)) time (``P`` Arnoldi passes of
            ``m = 15`` steps on each level's matrix, the Galerkin products dominate
            the rest), O(C_op z_0 + c^2) memory (the stored hierarchy and the dense
            LU).

            Roofline: W/Q = ΣW / ΣQ over the kernels, below 1 flop per byte
            (memory-bound); strength and aggregation are integer-bound (W = 0,
            I = O(z_l + n_l)), not a flop roofline.

            Work-depth: W/D low: the host-sequential aggregation and the Arnoldi
            recurrence chain per level; the sparse products are parallel.
        Apply, per call with ``k`` columns, one V-cycle (``VCycle``'s Cost):
            per level ``a + b`` Jacobi sweeps, a residual, a restriction, a prolongation and a
            correction, then the coarse LU solve, ``W = sum_l [2(a + b) z_l + 3(a + b) n_l + 4 p_l]
            k + 2c^2 k`` (about ``(a + b) C_op + 2 sum_l nnz(P_l) / z_0`` WU, ``1 WU = 2 z_0 k``),
            ``Q = sum_l [(a + b) z_l (V + w) + 2 p_l (V + w) + 9 (a + b) V n_l k] + V c^2`` (one
            matrix read per use plus ``9Vnk`` of vector traffic per sweep), ``D = sum_l (a + b +
            3)(ceil(log2 m_l) + 4) + 2c`` (``m_l`` the largest row count; the dense LU substitutions
            set the depth when ``c`` is in the hundreds), ``L = sum_l [4(a + b) + 2] + 1`` and ``S =
            0``.

            Complexity: O(C_op z_0 k) time, O(C_g n_0 k) memory (workspace).

            Roofline: W/Q = ΣW / ΣQ, about 0.15 flops per byte (memory-bound SpMVs).

            Work-depth: W/D = W / D, large (parallel Jacobi sweeps); levels are
            sequential and the LU substitution adds ``2c`` dependent steps.

    Args:
        theta (float): Strength-of-connection threshold theta in (0, 1).
        omega (float | None): Damping of the Jacobi step that smooths the
            tentative prolongator. ``None`` (default) is ``(4/3) /
            rho(D^{-1}A)``, estimated once per level.
        depth (CoarseSizeLimit): Coarsen until the coarsest matrix has at most
            ``depth.max_coarse`` rows (``depth.max_levels`` caps the level count); the
            default is 10 rows and 10 levels.
        smoother_omega (float | None): Weighted-Jacobi relaxation damping.
            ``None`` (default) is ``(4/3) / rho(D^{-1}A)`` per level
            (``SMOOTHING_NOMINAL``: the minimax over ``[rho/2, rho]``, measured faster
            overall than PyAMG's ``1 / rho`` relaxation rule); a float fixes it.
        n_pre (int): Pre-smoothing steps (symmetric pre/post preserves SPD).
        n_post (int): Post-smoothing steps.
        smoother (MultigridSmoother | None): Explicit solve-time smoother.
            ``None`` selects sparse weighted Jacobi. When supplied,
            ``smoother_omega`` must remain ``None``.
        candidates (torch.Tensor | None): Fine-level near-null-space candidates
            ``(n, k)``, node-major (rigid-body modes for elasticity); ``None`` is the
            constant per dof (``AggregationCoarsening``).
        dofs_per_node (int): Dofs per node of the fine matrix.
        improve_candidates (int): Symmetric Gauss-Seidel sweeps relaxing the fine-level
            candidates on ``A x = 0`` (PyAMG's default 4); 0 keeps them as given.

    Returns:
        AMGPreconditioner: Wired with sparse smoothed-aggregation coarsening
        and a V-cycle; call ``.setup(A)`` with the sparse CSR system matrix to build it.
    """
    return AMGPreconditioner(
        coarsening=AggregationCoarsening(
            theta=theta,
            omega=omega,
            candidates=candidates,
            dofs_per_node=dofs_per_node,
            improve_candidates=improve_candidates,
        ),
        cycle=VCycle(
            resolve_jacobi_default(smoother, smoother_omega, SMOOTHING_NOMINAL),
            n_pre=n_pre,
            n_post=n_post,
            coarse_solver_factory=dense_lu_coarse_solver,
        ),
        depth=depth,
        linear=True,
    )


def wcycle_amg(
    theta: float = 0.25,
    omega: float | None = None,
    depth: CoarseSizeLimit = DEFAULT_COARSE_LIMIT,
    smoother_omega: float | None = None,
    n_pre: int = 2,
    n_post: int = 2,
    smoother: MultigridSmoother | None = None,
    *,
    candidates: torch.Tensor | None = None,
    dofs_per_node: int = 1,
    improve_candidates: int = IMPROVE_CANDIDATE_SWEEPS,
) -> AMGPreconditioner:
    """Build a sparse AMG preconditioner with W-cycle and smoothed aggregation (SA-AMG).

    Sparse-CSR sibling of
    ``torchalg.preconditioners.implementations.amg.variants.wcycle_amg`` -
    same parameters and wiring as ``vcycle_amg`` above, with ``WCycle``
    (two coarse-grid corrections per level, gamma = 2) instead of ``VCycle``.

    Cost:
        Notation as in ``vcycle_amg``.

        Setup, identical to ``vcycle_amg``'s per level and in total:
            ``W = sum_l (W_bt,l + z_l + 3 n_l) + 2c^3 / 3 + nu_c (2 z_0 + 7 n_0) + (z_0 - n_0)``
            (``nu_c = improve_candidates`` symmetric Gauss-Seidel sweeps on the fine candidates),
            ``Q = sum_l (Q_bt,l + O(z_l (V + w))) + 2Vc^2``, ``D = sum_l D_bt,l + c``, ``L = sum_l
            (L_bt,l + 19) + 2``, ``S = sum_l S_bt,l + 1``.

            Complexity: as ``vcycle_amg``, O(C_op z_0 + P m (z_0 + n_0 m)) time,
            O(C_op z_0 + c^2) memory.

            Roofline: W/Q below 1 flop per byte (memory-bound); strength and
            aggregation are integer-bound (W = 0), not a flop roofline.

            Work-depth: W/D low, as ``vcycle_amg``'s.
        Apply, per call with ``k`` columns:
            one W-cycle (``WCycle``'s Cost; level ``l`` visited ``2^l`` times, the coarsest
            ``2^(N-1)`` times): ``W = sum_l 2^l [(2(a + b) + 2) z_l + (3(a + b) + 2) n_l + 8 p_l] k
            + 2^(N-1) 2c^2 k``, ``Q = sum_l 2^l [(a + b) z_l (V + w) + 2 p_l (V + w) + 9 (a + b) V
            n_l k] + 2^(N-1) V c^2`` (one matrix read per use, the same visit counts), ``D = sum_l
            2^l (a + b + 5)(ceil(log2 m_l) + 4) + 2^(N-1) 2c``, ``L = sum_l 2^l [4(a + b) + 7] +
            2^(N-1)`` and ``S = 0``.

            Complexity: O(sum_l 2^l z_l k) time (bounded by O(C_op z_0 k) while the
            coarsening ratio exceeds 2), O(C_g n_0 k) memory (workspace).

            Roofline: W/Q about 0.15 flops per byte (memory-bound).

            Work-depth: W/D = W / D, large per sweep; the ``2^l`` visits multiply the
            depth of the lower levels.

    Args:
        theta (float): Strength-of-connection threshold theta in (0, 1).
        omega (float | None): Prolongation-smoothing damping (same role as
            in ``vcycle_amg``).
        depth (CoarseSizeLimit): Coarsen until the coarsest matrix has at most
            ``depth.max_coarse`` rows (``depth.max_levels`` caps the level count); the
            default is 10 rows and 10 levels.
        smoother_omega (float | None): Relaxation damping (same role as in
            ``vcycle_amg``).
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        smoother (MultigridSmoother | None): Explicit solve-time smoother.
            ``None`` selects sparse weighted Jacobi. When supplied,
            ``smoother_omega`` must remain ``None``.
        candidates (torch.Tensor | None): Fine-level near-null-space candidates
            ``(n, k)``, node-major (rigid-body modes for elasticity); ``None`` is the
            constant per dof (``AggregationCoarsening``).
        dofs_per_node (int): Dofs per node of the fine matrix.
        improve_candidates (int): Symmetric Gauss-Seidel sweeps relaxing the fine-level
            candidates on ``A x = 0`` (PyAMG's default 4); 0 keeps them as given.

    Returns:
        AMGPreconditioner: Wired with sparse smoothed-aggregation coarsening
        and a W-cycle; call ``.setup(A)`` with the sparse CSR system matrix to build it.
    """
    return AMGPreconditioner(
        coarsening=AggregationCoarsening(
            theta=theta,
            omega=omega,
            candidates=candidates,
            dofs_per_node=dofs_per_node,
            improve_candidates=improve_candidates,
        ),
        cycle=WCycle(
            resolve_jacobi_default(smoother, smoother_omega, SMOOTHING_NOMINAL),
            n_pre=n_pre,
            n_post=n_post,
            coarse_solver_factory=dense_lu_coarse_solver,
        ),
        depth=depth,
        linear=True,
    )
