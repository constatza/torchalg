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

from .residual import level_residual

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

    Cost:
        ``n_b`` blocks of order ``b`` (``n = n_b b``), ``V = 8`` bytes per ``float64``:
        ``W = 24 n_b b^3`` (the SVD behind ``pinv``, textbook coefficient), ``Q = 2 V n_b b^2``,
        ``D = O(b)`` (unverified; blocks are independent, the SVD of each is a chain in
        ``b``), ``L = O(1)`` (unverified), ``S = 0``.

        Complexity: O(n b^2) time, O(n b) memory.

        Roofline: W/Q = 12 b / V = 1.5 b flops per byte; memory-bound below the machine
        balance (``b`` of 1 to 6 for elasticity), compute-bound only for large blocks.

        Work-depth: W/D = 24 n_b b^3 / O(b), large: the blocks are independent.

    Args:
        blocks (torch.Tensor): Diagonal blocks, shape ``(nodes, b, b)``, float32    Returns:
        torch.Tensor: ``D_I^+`` per node, same shape.
    """
    return torch.linalg.pinv(blocks, rtol=BLOCK_PINV_RTOL[blocks.dtype])


@dataclass(frozen=True, slots=True)
class PreparedBlockGaussSeidel:
    """Symmetric block Gauss-Seidel bound to one matrix (``PreparedSmoother``).

    Cost:
        Symbols: ``k`` columns, ``b`` dofs per node, ``n`` rows, ``V = 8`` bytes per
        ``float64``. The caller pays the setup (``block_pseudo_inverses`` and the pointwise
        sweeps' own ``prepare`` on ``M``); this record only binds them.

        Apply, per ``smooth`` call with ``k`` columns:
            One symmetric iteration is one batched block product scaling the right-hand side, then
            the pointwise sweeps on ``M`` (``sweeps``' Apply, with ``nnz(M)`` up to ``b`` times the
            off-block entries of ``A`` plus ``n``): ``W = 2 n b k + W_sweeps``, ``Q = V (n b + 2 n
            k) + Q_sweeps``, ``D = ceil(log2 b) + 1 + D_sweeps``, ``L = 1 + L_sweeps`` and ``S =
            0``. ``residual`` is ``A``'s product and a subtraction (``level_residual``). Each
            further step repeats the sweeps only: the scaling is paid once per call.

            Complexity: O(n b k) time plus the sweeps', O(n k) workspace.

            Roofline: the scaling has W/Q = 2 b / (V (b + 2)) flops per byte at ``k = 1``,
            below 0.25 (memory-bound); the sweeps are as the pointwise smoother's.

            Work-depth: the scaling is parallel (``D = ceil(log2 b) + 1``); the sweeps are
            level-limited, as ``sweeps``.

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
