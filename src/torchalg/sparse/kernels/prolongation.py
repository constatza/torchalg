"""Sparse-native tentative prolongation kernel for SA-AMG coarsening.

A leaf primitive - no standalone breakdown/convergence story of its own,
consumed by the SA-AMG algorithm in
``torchalg.sparse.preconditioners.amg.aggregation``. Sparse-native like
strength of connection and aggregation, so the fine-grid matrix is never densified.

References:
    - Vanek, P., Mandel, J., & Brezina, M. (1996). Algebraic multigrid by
      smoothed aggregation for second and fourth order elliptic problems.
      Computing, 56(3), 179-196 (the tentative prolongator built from the
      aggregates).
"""

from __future__ import annotations

import torch


def sparse_piecewise_constant_prolongation(
    aggregate: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Build the sparse piecewise-constant tentative prolongation P0.

    One nonzero (1.0) per assigned row, at the column of that row's
    aggregate - a scatter, cheap to construct sparse from the start rather
    than building dense and converting. An isolated node (aggregate index
    ``-1``, see ``sparse_standard_aggregation``) gets no stored entry in its
    row, matching the dense reference's all-zero row.

    Cost:
        ``W = 0``, ``I = O(n)``, ``Q = 17 n + (16 + V) n_a``, ``D = ceil(log2 n) + 2``,
        ``L = 8``, ``S = 2`` (the ``max`` read and the boolean-mask compaction), with
        ``n_a`` the number of assigned rows. The terms are the aggregate vector, the
        mask, the row pointer and the compacted columns and values.

        Complexity: ``O(n)`` time, ``O(n)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(n)``); not a flop roofline.

        Work-depth: ``I/D = n / (ceil(log2 n) + 2)`` (parallel: one prefix sum).

    Args:
        aggregate (torch.Tensor): Long tensor of length n mapping each fine
            node to its aggregate index, or ``-1`` if isolated.
        dtype (torch.dtype): Floating dtype for the returned matrix.

    Returns:
        torch.Tensor: Sparse CSR indicator matrix, shape ``(n, n_coarse)``.

    Raises:
        ValueError: If no node is assigned to an aggregate (every node isolated).
    """
    n = aggregate.shape[0]
    # The level's one host read: it sizes the operator (the host-sequential aggregation
    # that produced ``aggregate`` already synchronized this stage).
    n_coarse = int(aggregate.max().item()) + 1 if aggregate.numel() else 0
    if n_coarse == 0:
        raise ValueError(
            "aggregation produced no coarse node: the matrix has no strong connections "
            "at this level (lower theta)"
        )
    assigned = aggregate >= 0
    # One entry per assigned row in row order: the CSR arrays directly, no COO round trip.
    crow = torch.zeros(n + 1, dtype=torch.long, device=aggregate.device)
    crow[1:] = torch.cumsum(assigned, dim=0)
    cols = aggregate[assigned]
    values = torch.ones(cols.shape[0], dtype=dtype, device=aggregate.device)
    return torch.sparse_csr_tensor(crow, cols, values, size=(n, n_coarse), check_invariants=False)


def sparse_interpolation_prolongation(
    row_indices: torch.Tensor,
    col_indices: torch.Tensor,
    values: torch.Tensor,
    size: tuple[int, int],
) -> torch.Tensor:
    """Build a sparse CSR prolongation from ``(row, col, value)`` triples, multiple per row.

    General COO-accumulate-then-CSR-convert builder - the sparse-native
    sibling of Bootstrap AMG's dense ``prolongation[i,
    coarse_index_cpu[interp_set]] = row`` scatter assignment
    (``preconditioners.implementations.amg.bootstrap``'s
    ``BAMGCoarsening._prolongation``): each fine row contributes at most
    ``caliber`` LS-fitted nonzeros, accumulated across a CPU-resident
    per-row loop into flat ``(row, col, value)`` triples, then built once
    here rather than ever materializing a dense ``(n, n_coarse)``
    intermediate. Unlike ``sparse_piecewise_constant_prolongation`` above
    (exactly one nonzero per row, already in row-ascending order by
    construction), triples here may arrive in any order and span multiple
    columns per row, so ``.coalesce()`` is needed before the CSR conversion
    to get the row-major-sorted storage CSR requires.

    Cost:
        ``W = 0``, ``I = O(t log t)``, ``Q = 2 t (16 + V) + 8 (n + 1)``,
        ``D = ceil(log2 t)^2`` (a parallel sort, unverified), ``L = 10`` (unverified),
        ``S = 1``, with ``t`` the number of triples. The conversion stacks the indices,
        sorts and merges duplicates (``coalesce``, at most ``t`` additions) and builds
        the row pointer.

        Complexity: ``O(t log t)`` time, ``O(t)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(t log t)``); not a flop roofline.

        Work-depth: ``I/D = t / ceil(log2 t)`` (parallel sort).

    Args:
        row_indices (torch.Tensor): Long tensor, fine-row index per triple.
        col_indices (torch.Tensor): Long tensor, coarse-column index per
            triple, same shape as ``row_indices``.
        values (torch.Tensor): Values per triple, same shape as
            ``row_indices``.
        size (tuple[int, int]): ``(n, n_coarse)`` shape of the result.

    Returns:
        torch.Tensor: Sparse CSR matrix, shape ``size``.
    """
    indices = torch.stack([row_indices, col_indices])
    return (
        torch.sparse_coo_tensor(indices, values, size=size, check_invariants=False)
        .coalesce()
        .to_sparse_csr()
    )
