"""CSR index-width compaction for operators applied many times.

PyTorch builds CSR tensors with int64 ``crow_indices``/``col_indices``, but the CPU
sparse BLAS behind ``csr @ x`` (MKL) works on 32-bit indices, so every product with
an int64 matrix first copies and narrows both index arrays. Narrowing once at setup
removes that copy: SpMV measured 1.5-2.5x faster at n = 1.7k-90k and an adaptive SA
V-cycle 1.45-1.57x faster, with bit-identical results (the same kernel runs on the
same values). Only apply-time operators are narrowed; setup products (SpGEMM)
promote back to int64 on their own.

This is a dtype-only leaf so that the dense solver base (``torchalg.base``) can narrow
a CSR system matrix without importing ``torchalg.sparse``.
"""

from __future__ import annotations

import torch

from torchalg.utils.weak_cache import tensor_memo

INT32_INDEX_LIMIT = 2**31 - 1
"""Largest dimension or stored-entry count an int32 CSR index can address."""


def compact_csr_indices(matrix: torch.Tensor) -> torch.Tensor:
    """Return ``matrix`` with int32 CSR indices, sharing its values tensor.

    A non-CSR tensor, an already-int32 CSR tensor, or one too large for 32-bit
    indices is returned unchanged. The narrowed view is memoized per matrix object
    (``tensor_memo``, cleared by ``fresh_memos()``), so repeated calls on one
    matrix, such as the many ``native.csr_operand`` calls of a setup, narrow it
    once. Callers that hold a matrix across many operations should still narrow
    once at their own load boundary: the memo is a safety net, not a substitute.

    Args:
        matrix (torch.Tensor): Any tensor; only sparse CSR is converted.

    Returns:
        torch.Tensor: The same operator, with int32 indices where possible.
    """
    if matrix.layout != torch.sparse_csr or matrix.crow_indices().dtype == torch.int32:
        return matrix
    if max(*matrix.shape, matrix.values().numel()) > INT32_INDEX_LIMIT:
        return matrix
    return _narrowed(matrix)


@tensor_memo
def _narrowed(matrix: torch.Tensor) -> torch.Tensor:
    # Same structure as the valid input; checking it would add O(nnz) to the setup.
    # ``values()`` is a view whose ``_base`` is ``matrix``: kept in the memo entry it would
    # pin its own key, so the entry's finalizer never runs and every narrowed matrix leaks.
    # ``detach()`` shares the storage and the version counter without that base reference.
    return torch.sparse_csr_tensor(
        matrix.crow_indices().to(torch.int32),
        matrix.col_indices().to(torch.int32),
        matrix.values().detach(),
        matrix.shape,
        check_invariants=False,
    )
