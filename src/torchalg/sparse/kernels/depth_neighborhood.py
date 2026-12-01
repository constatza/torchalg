"""Sparse boolean matrix power (depth-``d`` graph adjacency) for Bootstrap AMG.

Sparse-CSR sibling of
``preconditioners.implementations.amg._graph.depth_neighborhood`` (dense;
kept unmodified for comparison). The dense version repeats a dense boolean
matmul over an ``(n, n)`` tensor, ``O(n^2)``. This one runs in the native
extension on the host on every device: the pattern is integer-only, so the
indices go to the CPU and the result returns to ``matrix.device``. Each row
expands its frontier ``depth`` times over the off-diagonal pattern (walks of
exactly ``depth`` edges, the pattern of the boolean matrix power, not shortest
paths), then sorts its columns and drops the diagonal, so the output is the
ascending-column, off-diagonal CSR the consumers rely on (row lookups by
``searchsorted``).

Consumed by the sparse Bootstrap-AMG algebraic-distance kernel
(``kernels.algebraic_distance``) for both the depth-``d`` neighborhood
``V_i`` ([AD11] eq. 4.2) and the LS-ring candidate neighborhood (depth
``d + 2``, [AD11] eq. 4.5).
"""

from __future__ import annotations

import torch

from torchalg.utils import native

from .triangular import _require_csr


def sparse_depth_neighborhood(matrix: torch.Tensor, depth: int) -> torch.Tensor:
    """Sparse CSR boolean off-diagonal adjacency of ``matrix`` raised to ``depth``.

    Cost:
        Per call, ``z = nnz(matrix)``, ``z_d`` the stored size of the depth-``d``
        reach. Native host kernel: each row expands a deduplicated frontier
        ``depth`` times over the pattern, then sorts its reach (``O(z_d log z_d)``
        in total); the indices cross to the host and the result returns to the
        device. ``W = 0`` flops of use (integer pattern work), ``I`` is the frontier
        expansion, ``sum`` over rows and levels of the degrees of the frontier
        nodes (bounded by ``depth * z_d``-order fill) plus the sort. ``L = 1``
        native call (plus the host copies on a GPU), no per-product launches and
        no intermediate CSR products. ``Q`` is the bytes of the input indices and
        the output reach (``w`` bytes per index in, int64 out; no values). ``D``
        is the frontier depth ``depth`` times the per-row sort ``O(log z_d)``
        (rows are independent, expanded sequentially on one core), and ``S = 0``
        host syncs beyond the index copies. The reach grows toward ``n^2`` with
        ``depth`` (13% of ``n^2`` at depth 3 on a 3D elasticity matrix of
        ``n = 2946``), so ``Q`` and ``I`` grow with the fill, not with ``z``.
        Roofline: ``W/Q`` is below 1 flop per byte (memory-bound).
        Work-depth: ``W/D`` is modest (one core; rows could be parallel).

    Args:
        matrix (torch.Tensor): Sparse CSR matrix ``A``, shape ``(n, n)``.
        depth (int): Search depth ``d``, ``>= 1``.

    Returns:
        torch.Tensor: Sparse CSR boolean neighborhood matrix, shape ``(n, n)``,
        columns ascending within each row.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR.
    """
    _require_csr(matrix, "sparse_depth_neighborhood")
    device = matrix.device
    # integer-only pattern work: runs on the host on every device (docs/rust-native.md section 2)
    crow, col = native.depth_neighborhood(
        matrix.crow_indices().cpu(), matrix.col_indices().cpu(), matrix.shape[0], depth
    )
    return torch.sparse_csr_tensor(
        crow.to(device),
        col.to(device),
        torch.ones(col.numel(), dtype=torch.bool, device=device),
        size=matrix.shape,
        check_invariants=False,
    )
