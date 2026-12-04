"""Diagonal extraction for sparse CSR matrices.

``torch.diagonal`` has no sparse-CSR overload, so the sparse smoothers,
strength-of-connection and prolongation kernels read the diagonal through this
function.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import torch

from torchalg.execution import dispatch
from torchalg.utils import native


def _torch_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    """Extract the diagonal of a sparse CSR matrix without densifying it.

    Vectorized via a row-index expansion of ``crow_indices()`` (mirroring
    ``benchmarks.sparse_dense.operations``' COO
    ``extract_inv_diag``): no Python loop, no ``(n, n)`` dense intermediate.
    A row with no stored diagonal entry (structural zero) reads back as
    ``0.0``, matching ``torch.diagonal``'s dense behavior. The scatter masks
    off-diagonal values to zero instead of boolean-indexing them out, so the
    call never synchronizes with the device (boolean indexing and
    ``repeat_interleave`` without ``output_size`` both read a count back).

    Args:
        matrix (torch.Tensor): Sparse CSR matrix, shape ``(n, n)``.

    Returns:
        torch.Tensor: Dense ``(n,)`` diagonal.
    """
    n = matrix.shape[0]
    crow = matrix.crow_indices()
    col = matrix.col_indices()
    values = matrix.values()

    row_nnz = crow[1:] - crow[:-1]
    row_index = torch.repeat_interleave(
        torch.arange(n, device=matrix.device), row_nnz, output_size=col.numel()
    )
    diagonal_values = torch.where(row_index == col, values, torch.zeros_like(values))
    return torch.zeros(n, dtype=matrix.dtype, device=matrix.device).scatter_add(
        0, row_index, diagonal_values
    )


@native.unless_eligible(_torch_diagonal)
def _native_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = matrix.shape
    return native.csr_diagonal(
        matrix.crow_indices(), matrix.col_indices(), matrix.values(), n_rows, n_cols
    )


type DiagonalExtractor = Callable[[torch.Tensor], torch.Tensor]
"""Reads the diagonal of a sparse CSR matrix."""

DIAGONAL_BY_DEVICE: Mapping[str, DiagonalExtractor] = MappingProxyType({"cpu": _native_diagonal})
"""Device type to diagonal extraction; unlisted devices run the torch path.

CPU runs the Rust extension for float64 values and the torch path
otherwise; an accelerator keeps the sync-free torch scatter."""


def sparse_diagonal(matrix: torch.Tensor) -> torch.Tensor:
    """Extract the diagonal of a sparse CSR matrix without densifying it.

    A row with no stored diagonal entry (structural zero) reads back as
    ``0.0``, matching ``torch.diagonal``'s dense behavior. On the CPU a float64
    matrix takes the Rust extension; every other case takes
    the vectorized torch scatter.

    Cost:
        ``W = n``, ``Q = (n + 1) w + z w + 2 V n``, ``D = z``, ``L = 1``, ``S = 0`` on the CPU
        extension, with ``z = nnz``: one sequential pass adds each stored diagonal entry onto zero
        (at most ``n`` adds, reading values only there).

        Breakdown: Torch path (accelerator, float32): ``W = z`` (masked ``scatter_add``), ``Q = z (V
        + w) + (n + 1) w + V n``, ``D = O(1)``, ``L = 5``, ``S = 0``.

        Complexity: ``O(z)`` time, ``O(n)`` memory (``O(z)`` workspace on the torch path).

        Roofline: ``W/Q`` is about ``1 / (6w + 2V)``, 0.025 flop per byte at ``z = 5 n`` and
        ``w = 4`` (memory-bound); the diagonal is read, not computed.

        Work-depth: ``W/D = n / z`` (sequential on the CPU extension); about ``z`` on the
        torch path (one scatter).

    Args:
        matrix (torch.Tensor): Sparse CSR matrix, shape ``(n, n)``.

    Returns:
        torch.Tensor: Dense ``(n,)`` diagonal.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR.
    """
    if matrix.layout != torch.sparse_csr:
        raise ValueError(
            f"sparse_diagonal requires a sparse CSR tensor, got layout {matrix.layout}"
        )

    return dispatch(DIAGONAL_BY_DEVICE, matrix.device, _torch_diagonal)(matrix)
