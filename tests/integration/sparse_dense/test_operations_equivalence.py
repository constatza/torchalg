"""Galerkin-product legs of ``benchmarks.sparse_dense.operations`` against the dense reference.

Sanity checks that the benchmark harness times numerically valid products.
"""

from __future__ import annotations

import torch
from benchmarks.sparse_dense import operations as ops

_RTOL = 1e-8
_ATOL = 1e-10


def test_galerkin_formed_dense_spmm_spgemm_agree(
    small_dense_matrix: torch.Tensor,
    small_sparse_matrix: torch.Tensor,
    prolongation_dense: torch.Tensor,
    prolongation_sparse: torch.Tensor,
) -> None:
    dense_coarse = ops.form_galerkin_dense(prolongation_dense, small_dense_matrix)
    spmm_coarse = ops.form_galerkin_spmm(prolongation_dense, small_sparse_matrix)
    spgemm_coarse = ops.form_galerkin_spgemm(prolongation_sparse, small_sparse_matrix)

    assert torch.allclose(dense_coarse, spmm_coarse, rtol=_RTOL, atol=_ATOL)
    assert torch.allclose(dense_coarse, spgemm_coarse.to_dense(), rtol=1e-6, atol=1e-8)


def test_galerkin_matrix_free_equals_formed(
    small_dense_matrix: torch.Tensor,
    prolongation_dense: torch.Tensor,
    coarse_vector: torch.Tensor,
) -> None:
    coarse_matrix = ops.form_galerkin_dense(prolongation_dense, small_dense_matrix)
    formed_result = ops.apply_formed(coarse_matrix, coarse_vector)
    matrix_free_result = ops.apply_matrix_free(
        prolongation_dense, small_dense_matrix, coarse_vector
    )
    assert torch.allclose(formed_result, matrix_free_result, rtol=1e-6, atol=1e-8)
