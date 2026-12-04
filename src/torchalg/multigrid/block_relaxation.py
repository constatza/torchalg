"""Block Gauss-Seidel state shared by the dense and sparse block smoothers.

PyAMG's smoothed aggregation smooths with ``block_gauss_seidel``: node ``I`` takes
``x_I = D_I^+ (b_I - sum_{J != I} A_IJ x_J)`` with ``D_I^+`` the pseudo-inverse of its
diagonal block. That is pointwise Gauss-Seidel on ``M = D^+ A`` with every diagonal block
replaced by the identity and right-hand side ``D^+ b``: the identity couples no two rows
of a block, so each row reads only the other blocks' newest values, the block update.
Each tree builds ``M`` in its own storage and prepares its own pointwise sweeps on it
(native on the CPU for the sparse tree); this module holds the block pseudo-inverses and
the prepared state that scales right-hand sides and forms residuals with ``A``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch

from .multicolor import level_residual

if TYPE_CHECKING:
    from .protocols import PreparedSmoother

BLOCK_PINV_RTOL: Mapping[torch.dtype, float] = MappingProxyType(
    {
        torch.float32: 1e3 * torch.finfo(torch.float32).eps,
        torch.float64: 1e6 * torch.finfo(torch.float64).eps,
    }
)
"""PyAMG's ``set_tol``: block singular values below this times the largest are dropped.

PyAMG inverts the diagonal blocks with ``pinv_array`` at this cutoff, so a singular block
(an SA coarse level whose aggregate leaves a candidate column zero) relaxes in its range."""


def block_pseudo_inverses(blocks: torch.Tensor) -> torch.Tensor:
    """Pseudo-inverse of each diagonal block at PyAMG's cutoff.

    Args:
        blocks (torch.Tensor): Diagonal blocks, shape ``(nodes, b, b)``, float32 or float64.

    Returns:
        torch.Tensor: ``D_I^+`` per node, same shape.
    """
    return torch.linalg.pinv(blocks, rtol=BLOCK_PINV_RTOL[blocks.dtype])


@dataclass(frozen=True, slots=True)
class PreparedBlockGaussSeidel:
    """Symmetric block Gauss-Seidel bound to one matrix (``PreparedSmoother``).

    Cost:
        Apply, one symmetric iteration, ``k`` columns, ``b`` dofs per node: the pointwise
        sweeps on ``M`` (``sweeps``' Apply, with ``nnz(M)`` up to ``b`` times the
        off-block entries of ``A`` plus ``n``) after one batched block product scaling
        the right-hand side, ``W = 2nbk``, ``D = ceil(log2 b) + 1``, ``L = 1`` and
        ``S = 0`` per ``smooth`` call. ``residual`` is ``A``'s product and a subtraction.

    Attributes:
        matrix (torch.Tensor): Level matrix ``A``, for cycle residuals.
        inverse_blocks (torch.Tensor): ``D_I^+`` per node, shape ``(n / b, b, b)``.
        sweeps (PreparedSmoother): Pointwise symmetric Gauss-Seidel on ``M``.
    """

    matrix: torch.Tensor
    inverse_blocks: torch.Tensor
    sweeps: PreparedSmoother

    def _scaled(self, rhs: torch.Tensor) -> torch.Tensor:
        """``D^+ rhs`` for a vector ``(n,)`` or a block ``(n, k)``."""
        columns = rhs.reshape(self.inverse_blocks.shape[0], self.inverse_blocks.shape[1], -1)
        return (self.inverse_blocks @ columns).reshape(rhs.shape)

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return ``rhs - A x`` with the bound level matrix.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape as ``rhs``.

        Returns:
            torch.Tensor: Residual, same shape as ``rhs``.
        """
        return level_residual(self.matrix, rhs, x)

    def smooth(self, rhs: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` symmetric block sweeps from ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape; not modified.
            steps (int): Number of symmetric iterations.

        Returns:
            torch.Tensor: Updated iterate, same shape as ``x``.
        """
        return self.sweeps.smooth(self._scaled(rhs), x, steps)

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` symmetric block sweeps from the zero guess.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            steps (int): Number of symmetric iterations.

        Returns:
            torch.Tensor: Iterate after ``steps`` iterations, same shape as ``rhs``.
        """
        return self.sweeps.smooth_from_zero(self._scaled(rhs), steps)
