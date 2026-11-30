"""Sparse-native SA-AMG aggregation algorithm: standard aggregation and prolongation smoothing.

Companion to the dense ``preconditioners.implementations.amg._aggregation``
module (kept unmodified for comparison; strength of connection and aggregation are
sparse-native too, so the fine-grid matrix is never densified):
``standard_aggregation``'s three-pass greedy algorithm is inherently
sequential regardless of storage format (a genuinely new, independent
transcription here, not a port, per the same "new code, not shared code"
precedent this plan uses for IC0 - the only thing sparse storage changes is
how the per-node neighbor lists are built: directly from CSR's row-grouped
``col_indices()``, replacing the dense version's O(n^2) ``torch.nonzero()``
scan.

References:
    - Vanek, P., Mandel, J., & Brezina, M. (1996). Algebraic multigrid by
      smoothed aggregation for second and fourth order elliptic problems.
      Computing, 56(3), 179-196.
"""

from __future__ import annotations

import torch

from torchalg.sparse.kernels.diagonal import sparse_diagonal
from torchalg.sparse.kernels.rowscale import sparse_row_scale
from torchalg.utils import native

_NEAR_ZERO_DIAGONAL_TOL = 1e-14
"""Diagonal entries with magnitude below this are treated as 1.0 when
normalizing (protects against division by near-zero) - matches the dense
``_aggregation.py`` constant."""

# TODO(parallel-algorithm): Add a distinct MIS-based aggregation coarsening
# strategy for tensor-parallel CPU/GPU setup. Do not vectorize or replace this
# VMB96 three-pass greedy algorithm: a parallel MIS aggregation has different
# selection semantics and must be exposed as a separate coarsening strategy,
# with convergence/operator-complexity validation rather than dense-output
# parity. Brannick et al., "Parallel Unsmoothed Aggregation Algebraic
# Multigrid Algorithms on GPUs," arXiv:1302.2547,
# https://arxiv.org/abs/1302.2547.


def sparse_standard_aggregation(strength: torch.Tensor) -> torch.Tensor:
    """Assign each node to an aggregate via VMB96's three-pass algorithm, sparse input.

    Identical three-pass algorithm to the dense
    ``_aggregation.standard_aggregation`` (see that function's docstring for
    the full description of each pass), run in the native extension over
    CSR's already row-grouped indices instead of scanning a dense boolean
    matrix.

    Cost:
        With ``s = nnz`` of ``strength``: ``W = 0`` and ``I = O(n + s)`` (the
        three passes visit each node and neighbor a constant number of times),
        ``D = 3n + s`` (a pass reads the markers its own earlier picks wrote,
        so each is a sequential recurrence), ``Q = O(s w)`` for the index
        copies to the host and ``8n`` bytes for the int64 result back,
        ``L = 1`` native call (the loop is compiled, no per-node tensor or
        interpreter work) and ``S = 0`` host syncs beyond the index copies. The
        step runs on the host at any device placement.
        Work-depth: ``I/D`` is about 1, essentially no parallelism; a
        parallel MIS aggregation is a different algorithm with a different
        hierarchy.

    Args:
        strength (torch.Tensor): Sparse CSR boolean strength-of-connection
            matrix, shape ``(n, n)``. Must be symmetric (as produced by
            ``sparse_strength_of_connection`` on a symmetric matrix).

    Returns:
        torch.Tensor: Long tensor of length n where entry i is the
            aggregate index of node i, or ``-1`` if node i is isolated.
    """
    # integer-only graph work: runs on the host on every device (docs/rust-native.md section 2)
    crow = strength.crow_indices().cpu()
    col = strength.col_indices().cpu()
    index_dtype = torch.promote_types(crow.dtype, col.dtype)  # a derived strength may mix widths
    aggregate = native.standard_aggregation(
        crow.to(index_dtype), col.to(index_dtype), strength.shape[0]
    )
    return aggregate.to(strength.device)


def sparse_smoothed_prolongation(
    matrix: torch.Tensor, tentative: torch.Tensor, omega: float | torch.Tensor
) -> torch.Tensor:
    """Apply one Jacobi smoothing step to the tentative prolongation P0, sparse input.

    Computes ``P = (I - omega * D^{-1} A) P0`` (Vanek et al. 1996, Eq. 3.2) -
    identical formula to the dense ``_aggregation.smoothed_prolongation``,
    via sparse-sparse matmul (``A @ P0``) and per-row scaling
    (``sparse_row_scale``) instead of dense broadcasting.

    Args:
        matrix (torch.Tensor): Sparse CSR fine-grid matrix ``A``, shape
            ``(n, n)``.
        tentative (torch.Tensor): Sparse CSR piecewise-constant tentative
            prolongation P0, shape ``(n, n_coarse)``.
        omega (float | torch.Tensor): Jacobi damping factor omega.

    Returns:
        torch.Tensor: Sparse CSR smoothed prolongation matrix ``P``, shape
            ``(n, n_coarse)``.
    """
    diag = sparse_diagonal(matrix)
    diag_safe = torch.where(
        diag.abs() > _NEAR_ZERO_DIAGONAL_TOL,
        diag,
        torch.ones_like(diag),
    )
    update = matrix @ tentative
    scaled_update = sparse_row_scale(update, omega / diag_safe)
    # CSR - CSR has no kernel in this torch build ("unsupported tensor
    # layout: SparseCsr"); COO subtraction does, and round-trips losslessly.
    difference = tentative.to_sparse_coo() - scaled_update.to_sparse_coo()
    return difference.to_sparse_csr()
