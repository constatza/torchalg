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
``searchsorted``). Rows expand in parallel on the extension's pool; the output is the
same on any thread count.

Consumed by the sparse Bootstrap-AMG algebraic-distance kernel
(``kernels.algebraic_distance``) for both the depth-``d`` neighborhood
``V_i`` ([AD11] eq. 4.2) and the LS-ring candidate neighborhood (depth
``d + 2``, [AD11] eq. 4.5).

References:
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). An algebraic
      distances measure of AMG strength of connection. arXiv:1106.5990.
      Cited as [AD11]: eq. 4.2 (``V_i := {j : (A^d)_ij != 0}``, the pattern
      of the boolean matrix power), eq. 4.5 (the LS-ring candidate set).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import torch

from torchalg.execution import dispatch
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
        (rows are independent, expanded in parallel blocks), and ``S = 0``
        host syncs beyond the index copies. The reach grows toward ``n^2`` with
        ``depth`` (13% of ``n^2`` at depth 3 on a 3D elasticity matrix of
        ``n = 2946``), so ``Q`` and ``I`` grow with the fill, not with ``z``.
        Roofline: ``W/Q`` is below 1 flop per byte (memory-bound).
        Work-depth: rows are independent, so ``I`` splits across the pool's threads.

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


type NeighborhoodOf = Callable[[torch.Tensor, int], torch.Tensor]
"""``(matrix, depth) -> boolean CSR neighborhood``: ``sparse_depth_neighborhood`` or its memo."""


def _torch_ls_candidates(
    matrix: torch.Tensor,
    coarse_mask: torch.Tensor,
    depth: int,
    neighborhood_of: NeighborhoodOf,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LS candidate pairs by filtering the (memoizable) depth neighborhood: the spec.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix ``A``, shape ``(n, n)``.
        coarse_mask (torch.Tensor): Boolean coarse mask, shape ``(n,)``.
        depth (int): Walk length ``d``.
        neighborhood_of (NeighborhoodOf): Evaluates ``(matrix, depth)``'s neighborhood.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(local_row, col)``, see ``sparse_ls_candidates``.
    """
    neighborhood = neighborhood_of(matrix, depth)
    crow = neighborhood.crow_indices()
    all_col = neighborhood.col_indices()
    all_row = torch.repeat_interleave(
        torch.arange(matrix.shape[0], device=matrix.device),
        crow[1:] - crow[:-1],
        output_size=all_col.numel(),
    )
    fine_mask = ~coarse_mask
    keep = fine_mask[all_row] & coarse_mask[all_col]
    fine_rank = torch.cumsum(fine_mask, dim=0) - 1
    return fine_rank[all_row[keep]], all_col[keep]


def _native_ls_candidates(
    matrix: torch.Tensor,
    coarse_mask: torch.Tensor,
    depth: int,
    neighborhood_of: NeighborhoodOf,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LS candidate pairs from one fused extension pass that expands only the fine rows.

    ``neighborhood_of`` goes unused: the pairs depend on the coarse mask, so there is no
    per-matrix result to share between hierarchy builds.
    """
    del neighborhood_of
    return native.ls_candidates(matrix.crow_indices(), matrix.col_indices(), coarse_mask, depth)


type LsCandidates = Callable[
    [torch.Tensor, torch.Tensor, int, NeighborhoodOf], tuple[torch.Tensor, torch.Tensor]
]
"""``(matrix, coarse_mask, depth, neighborhood_of) -> (local_row, col)``."""

LS_CANDIDATES_BY_DEVICE: Mapping[str, LsCandidates] = MappingProxyType(
    {"cpu": _native_ls_candidates}
)
"""Device type to LS candidate builder; unlisted devices filter the memoized neighborhood.

The pattern is integer-only, so the CPU entry needs no dtype gate. An accelerator keeps the
torch filter on device over the neighborhood the native kernel built on the host."""


def sparse_ls_candidates(
    matrix: torch.Tensor,
    coarse_mask: torch.Tensor,
    depth: int,
    neighborhood_of: NeighborhoodOf = sparse_depth_neighborhood,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Least-squares interpolation candidates of every fine row ([AD11] eq. 4.5).

    The coarse columns of each fine row's depth-``depth`` neighborhood (walks of exactly
    ``depth`` edges, as ``sparse_depth_neighborhood``), the contract
    ``padded_candidate_sets`` relies on.

    Cost:
        CPU: one native pass expanding only the fine rows, in parallel, ``I`` the fine
        rows' share of ``sparse_depth_neighborhood``'s, ``L = 1``, ``S = 0``. Other
        devices: ``neighborhood_of`` (free on a memo hit) plus ``O(z_d)`` gathers and one
        boolean-mask compaction (one host read).

    Args:
        matrix (torch.Tensor): Sparse CSR matrix ``A``, shape ``(n, n)``.
        coarse_mask (torch.Tensor): Boolean coarse mask, shape ``(n,)``.
        depth (int): Walk length ``d``, ``>= 1``.
        neighborhood_of (NeighborhoodOf): Neighborhood source of the torch path; pass a
            per-setup memo there so the finest level's is built once.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Long ``(local_row, col)`` pairs sorted by row,
        then column; ``local_row`` is the fine row's rank among the fine rows.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR.
    """
    _require_csr(matrix, "sparse_ls_candidates")
    builder = dispatch(
        LS_CANDIDATES_BY_DEVICE, matrix.device, "ls_candidates", _torch_ls_candidates
    )
    return builder(matrix, coarse_mask, depth, neighborhood_of)
