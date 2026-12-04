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
        ``W = 0``, ``I = Σ_rows Σ_{t<d} Σ_{frontier} deg + z_d log2 z_d``, ``Q = (n + z) w + 8 n + 9
        z_d``, ``D = I_row`` (the integer work of the costliest row), ``L = 1``, ``S = 2``, with ``z
        = nnz(matrix)``, ``z_d`` the stored size of the depth-``d`` reach, ``w`` the index width and
        ``d`` the depth.

        Breakdown: The ``Q`` terms are the input indices, then the int64 output and its boolean
        values (copied back to the device on an accelerator); ``S = 2`` counts the two index copies
        to the host (zero on the CPU). Each row expands a deduplicated frontier ``d`` times over the
        pattern, then sorts its reach; rows are independent and run in blocks of 64 on the
        extension's pool.

        Complexity: ``O(Σ frontier degrees + z_d log z_d)`` time, ``O(n + z_d)`` memory. The
        reach grows toward ``n^2`` with ``d`` (13% of ``n^2`` at depth 3 on a 3D elasticity
        matrix of ``n = 2946``), so the cost grows with the fill, not with ``z``.

        Roofline: integer-bound (``W = 0``, ``I`` above); not a flop roofline.

        Work-depth: ``I/D = I / I_row`` (parallel across rows; one row is sequential).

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
        ``W = 0``, ``I = Σ_{fine rows} Σ_{t<d} Σ_{frontier} deg + z_c log2 z_c``, ``Q = (n + z) w +
        n + 16 z_c``, ``D = I_row``, ``L = 1``, ``S = 0`` on the CPU (one native pass expanding only
        the fine rows, in parallel blocks of 64), with ``z_c`` the number of ``(fine row, coarse
        column)`` pairs returned; the ``Q`` terms are the input indices, the coarse mask and the two
        int64 outputs.

        Breakdown: Other devices run ``neighborhood_of`` (free on a memo hit; see
        ``sparse_depth_neighborhood``) plus ``O(z_d)`` gathers and two boolean-mask compactions: ``L
        = 12`` (unverified), ``S = 2`` and ``Q = O(z_d (8 + w))``.

        Complexity: ``O(Σ frontier degrees + z_c log z_c)`` time, ``O(n + z_c)`` memory.

        Roofline: integer-bound (``W = 0``, ``I`` above); not a flop roofline.

        Work-depth: ``I/D = I / I_row`` (parallel across fine rows).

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
    builder = dispatch(LS_CANDIDATES_BY_DEVICE, matrix.device, _torch_ls_candidates)
    return builder(matrix, coarse_mask, depth, neighborhood_of)
