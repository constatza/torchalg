"""Tensor-to-array crossing helpers shared by the native wrappers."""

from __future__ import annotations

from typing import Any

import torch
from numpy.typing import NDArray


def _view(tensor: torch.Tensor) -> NDArray[Any]:
    # torch types .numpy() by array only; the extension checks the dtype at the boundary.
    return tensor.detach().contiguous().numpy()


def _indices(crow: torch.Tensor, col: torch.Tensor) -> tuple[NDArray[Any], NDArray[Any]]:
    # `sparse_csr_tensor(..., check_invariants=False)` skips torch's same-dtype check, and
    # the torch strength path pairs an int64 `cumsum` crow with int32 input columns; the
    # extension takes one width per pair, so widen (a no-op when they already match).
    dtype = torch.promote_types(crow.dtype, col.dtype)
    return _view(crow.to(dtype)), _view(col.to(dtype))


type _CsrArg = tuple[NDArray[Any], NDArray[Any], NDArray[Any], int, int]
"""``(crow, col, values, n_rows, n_cols)`` as the extension takes a CSR matrix."""


def _csr(matrix: torch.Tensor) -> _CsrArg:
    rows, cols = matrix.shape
    return (
        *_indices(matrix.crow_indices(), matrix.col_indices()),
        _view(matrix.values()),
        rows,
        cols,
    )
