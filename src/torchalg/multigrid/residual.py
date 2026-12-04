"""Level residual shared by every prepared relaxation, dense and sparse."""

from __future__ import annotations

import torch


def level_residual(matrix: torch.Tensor, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return ``rhs - A x`` for a dense or sparse CSR level matrix.

    Args:
        matrix (torch.Tensor): The level matrix ``A``, shape ``(n, n)``.
        rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
        x (torch.Tensor): Current iterate, same shape as ``rhs``.

    Returns:
        torch.Tensor: Residual, same shape as ``rhs``.
    """
    return rhs - matrix @ x
