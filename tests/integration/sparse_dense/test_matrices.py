"""Structural checks for ``benchmarks.sparse_dense.matrices`` helpers."""

from __future__ import annotations

import torch
from benchmarks.sparse_dense import matrices as bench_matrices


def test_sparse_prolongation_row_nnz_is_requested_count_clamped_to_rank(
    test_seed: int, prolongation_case: tuple[int, int, int, int]
) -> None:
    torch.manual_seed(test_seed)
    n, rank, nnz_per_row, expected = prolongation_case

    p = bench_matrices.sparse_prolongation(n, rank, nnz_per_row=nnz_per_row, dtype=torch.float64)

    assert p.shape == (n, rank)
    assert p.dtype == torch.float64
    assert torch.all(p.crow_indices().diff() == expected)
