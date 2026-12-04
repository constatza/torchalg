"""Level residual shared by every prepared relaxation, dense and sparse."""

from __future__ import annotations

import torch


def level_residual(matrix: torch.Tensor, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return ``rhs - A x`` for a dense or sparse CSR level matrix.

    Cost:
        Per call, ``k`` columns, ``z = nnz(A)`` (``n^2`` dense), ``m`` the largest row count,
        ``V = 8`` bytes per ``float64``, ``w`` the index width of a sparse matrix.
        ``W = (2 z + n) k`` (the product, then one subtraction per element),
        ``Q = z (V + w) + (n + 1) w + 5 V n k`` sparse (``V (n^2 + 5 n k)`` dense: the matrix
        once, the product's operands and result, the subtraction's three operands),
        ``D = ceil(log2 m) + 2``, ``L = 2``, ``S = 0``. In a cycle's work units
        (``1 WU = 2 z_0 k``) this call on the fine level is one WU.

        Complexity: O(z k) time, O(n k) memory.

        Roofline: W/Q is about 0.15 flop per byte sparse, 0.25 dense, at ``k = 1``
        (memory-bound on the matrix read).

        Work-depth: W/D = (2 z + n) k / (ceil(log2 m) + 2), parallel across rows.

    Args:
        matrix (torch.Tensor): The level matrix ``A``, shape ``(n, n)``.
        rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
        x (torch.Tensor): Current iterate, same shape as ``rhs``.

    Returns:
        torch.Tensor: Residual, same shape as ``rhs``.
    """
    return rhs - matrix @ x
