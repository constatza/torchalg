"""Spectral damping rules for weighted Jacobi, built on a pure ``rho(D^-1 A)`` estimate.

Three roles use the same operator ``D^-1 A`` with different nominal damping,
divided by its spectral radius ``rho``:

- **relaxation** (smoothing the error every cycle, PyAMG's default): ``omega = 1 / rho``;
- **smoothing rule** (the SA presets' relaxation, minimax over ``[rho/2, rho]``,
  Briggs, Henson & McCormick 2000): ``omega = (4/3) / rho``;
- **prolongation smoothing** (smoothing the interpolation once, at setup,
  Vanek, Mandel & Brezina 1996): ``omega = (4/3) / rho``.

``rho`` is estimated with the restarted-Arnoldi routine of ``utils/spectral.py``,
started from a fixed seed so it is deterministic. The estimate is a pure function
of the matrix, memoized per matrix object: the two setup stages that need it
(prolongator smoothing at coarsening time, ``JacobiSmoother.prepare`` when the
cycle is prepared) share one run per level, and ``apply`` never estimates.
An explicit float always overrides the rule. Unlike a fixed 0.67, the rule keeps
the iteration convergent when ``rho`` is well above 2 (``omega`` must stay below
``2 / rho``).

References:
    - PyAMG 5.3.0, ``relaxation/smoothing.py`` (``rho_D_inv_A``) and
      ``aggregation/smooth.py`` (``jacobi_prolongation_smoother``).
    - Vanek, P., Mandel, J., & Brezina, M. (1996). Computing, 56(3), 179-196.
    - Briggs, W. L., Henson, V. E., & McCormick, S. F. (2000). *A Multigrid Tutorial*
      (2nd ed.). SIAM. doi:10.1137/1.9780898719505. §2 (weighted Jacobi smoothing factor).
"""

from __future__ import annotations

import torch

from torchalg.utils.spectral import approximate_spectral_radius
from torchalg.utils.weak_cache import tensor_memo

RELAXATION_NOMINAL = 1.0
"""Nominal Jacobi damping for relaxation: ``omega = 1 / rho``."""

PROLONGATION_NOMINAL = 4.0 / 3.0
"""Nominal Jacobi damping for prolongator smoothing: ``omega = (4/3) / rho``."""

SMOOTHING_NOMINAL = 4.0 / 3.0
"""Nominal Jacobi damping for a smoother that targets the upper half of the spectrum:
``omega = (4/3) / rho`` equalizes ``|1 - omega lambda| = 1/3`` at ``lambda = rho/2`` and
``lambda = rho``, the minimax over ``[rho/2, rho]`` (Briggs, Henson & McCormick 2000,
§2: ``omega = 2/3`` damps the oscillatory modes of the 1-D model problem, ``rho = 2``,
by ``1/3``). The same value as ``PROLONGATION_NOMINAL``, a different role: the SA
presets' solve-time relaxation, measured faster overall than ``1 / rho``."""

_SEED = 0


def scaled_by_inverse_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    """``D^-1 A`` with ``D^-1`` zero where the diagonal is zero (PyAMG's ``get_diagonal(inv=True)``).

    Dense-only - see ``torchalg.sparse.preconditioners.amg._jacobi_omega``
    for the sparse-CSR sibling: same algorithm, separate implementation,
    tested against the dense result.

    Cost:
        ``W = n^2 + n`` (a reciprocal per diagonal entry, one multiply per matrix entry),
        ``Q = V (2 n^2 + 2 n)`` (``V = 8`` bytes), ``D = 1``, ``L = O(1)``, ``S = 0``.

        Complexity: ``O(n^2)`` time, ``O(n^2)`` memory.

        Roofline: ``W/Q = 0.125`` flops per byte (memory-bound).

        Work-depth: ``W/D = n^2 + n`` (parallel; elementwise).

    Args:
        matrix (torch.Tensor): Square dense matrix ``A``.

    Returns:
        torch.Tensor: Row-scaled matrix, same format as ``matrix``.
    """
    diagonal = torch.diagonal(matrix)
    inverse = torch.where(diagonal != 0, 1.0 / diagonal, torch.zeros_like(diagonal))
    return inverse.unsqueeze(1) * matrix


def _seeded_draw(size: int) -> torch.Tensor:
    """Fixed-seed uniform ``[0, 1)`` start vector for the Arnoldi estimate.

    Args:
        size (int): Vector length.

    Returns:
        torch.Tensor: The same vector on every call.
    """
    generator = torch.Generator().manual_seed(_SEED)
    return torch.rand(size, generator=generator, dtype=torch.float64)


@tensor_memo
def jacobi_spectral_radius(matrix: torch.Tensor) -> torch.Tensor:
    """Deterministic Arnoldi estimate of ``rho(D^-1 A)``, memoized per matrix object.

    The start vector is fixed, so the estimate is a pure function of ``A``. The
    prolongator smoothing (``AggregationCoarsening``) and the relaxation
    (``JacobiSmoother.prepare``) of one level both receive only that level's matrix,
    so the shared object identity (``torchalg.utils.weak_cache.tensor_memo``) is the
    only channel to share one estimate; an in-place edit of ``A`` invalidates it.

    Cost:
        ``P`` Arnoldi passes of ``m`` steps (``approximate_spectral_radius``, dense: the
        SpMV is a GEMV with ``z = n^2``), ``V = 8`` bytes:
        ``W = P (2 n^2 m + 2 n m (m + 1) + 25 m^3 + 3 n (m + 1)) + 2 n m (P - 1) + n^2 + n``
        (CPU modified Gram-Schmidt; ``4 n m (m + 1)`` replaces ``2 n m (m + 1)`` for the block
        variant registered for CUDA), ``Q = P (m V (n^2 + 2 n) + 2 V n m (m + 1)) + 2 V n^2``,
        ``D = P (m (m + 1) / 2) (ceil(log2 n) + 1)`` (CPU; ``m (ceil(log2 n) + 1)`` per pass for
        the block variant), ``L = O(P m^2)`` and ``S = P`` on an accelerator (one Hessenberg copy
        per pass; the CPU recorder counts ``2P``, see that function). Paid once per matrix
        object instead of once per consumer, so a Jacobi-smoothed, aggregation-coarsened
        level pays one run, not two.

        Complexity: ``O(P m n^2)`` time, ``O(n^2 + n m)`` memory (the scaled matrix and
        the Krylov basis).

        Roofline: ``W/Q`` is about 0.25 flops per byte (memory-bound; dominated by the
        GEMVs at ``2 n^2 / (V n^2)``).

        Work-depth: ``W/D = 2 n^2 / (ceil(log2 n) + 1)`` per step (parallel GEMV; the
        ``m`` steps are a dependent chain).

    Args:
        matrix (torch.Tensor): Square matrix ``A``.

    Returns:
        torch.Tensor: Estimated spectral radius of ``D^-1 A``, 0-d.
    """
    return approximate_spectral_radius(scaled_by_inverse_diagonal(matrix), _seeded_draw)


def jacobi_omega(
    matrix: torch.Tensor, nominal: float, override: float | torch.Tensor | None
) -> torch.Tensor:
    """Resolve a Jacobi damping factor: the explicit value, else ``nominal / rho``.

    Cost:
        Memo miss: one ``jacobi_spectral_radius`` run plus one division,
        ``W = W_rho + 1``, ``Q = Q_rho + 2 V``, ``D = D_rho + 1``, ``L = L_rho + 1`` and
        ``S = S_rho`` (the subscript names that function's totals).

        Breakdown: an explicit ``override`` costs no flops, ``V`` bytes, depth 1, one launch and
        no host sync. A memo hit (a second consumer of the same level matrix) costs one flop,
        ``2 V`` bytes, depth 1, one launch and no host sync.

        Complexity: ``O(P m n^2)`` time on a miss, ``O(1)`` otherwise; ``O(1)`` memory
        beyond the memo.

        Roofline: as ``jacobi_spectral_radius`` on a miss; none otherwise (scalar work).

        Work-depth: as ``jacobi_spectral_radius`` on a miss.

        The memo outlives a setup, so repeated setups of one matrix object skip the estimate
        after the first; a benchmark includes it in every timed setup by running each one
        inside ``torchalg.utils.weak_cache.fresh_memos()``.

    Args:
        matrix (torch.Tensor): Matrix the damping is applied to.
        nominal (float): ``RELAXATION_NOMINAL``, ``SMOOTHING_NOMINAL`` or
            ``PROLONGATION_NOMINAL``.
        override (float | torch.Tensor | None): Explicit omega; ``None``
            selects the spectral rule.

    Returns:
        torch.Tensor: Damping factor, 0-d, matching ``matrix``'s dtype/device
            (an explicit ``override`` is wrapped to match rather than left a
            bare Python float, so callers never have to branch on which case
            they got - see ``strategies/convergence.py``'s
            ``has_converged_from_norm`` for the same mixed tensor/float
            dtype-matching fix applied to the solver's own convergence check).
    """
    if override is not None:
        return torch.as_tensor(override, dtype=matrix.dtype, device=matrix.device)
    return nominal / jacobi_spectral_radius(matrix)
