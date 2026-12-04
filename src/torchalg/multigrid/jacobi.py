"""Weighted Jacobi sweep and its default-smoother resolution, shared by both AMG trees.

``PreparedJacobi`` multiplies by the level matrix with plain ``@``, so one class serves a
dense ``(n, n)`` tensor and a sparse CSR one; each tree's ``JacobiSmoother.prepare``
builds ``diag_inv`` in its own storage. ``resolve_jacobi_default`` is the one rule for
choosing between an injected smoother and a preset's Jacobi default.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .protocols import MultigridSmoother
from .residual import level_residual


@dataclass(frozen=True, slots=True)
class PreparedJacobi:
    """Weighted Jacobi bound to one matrix: ``x <- x + diag_inv * (rhs - A x)``.

    Cost:
        Symbols: ``k`` columns, ``V = 8`` bytes per ``float64``, ``w`` the index width of a
        sparse matrix, ``z = nnz``, ``m`` the largest row count.

        Setup:
            None of its own: ``W = 0``, ``Q = 0``, ``D = 0``, ``L = 0``, ``S = 0``; it is
            constructed with a ready ``diag_inv`` by ``JacobiSmoother.prepare``, which carries the
            work.

            Complexity: O(1) time and memory (it holds references).

            Roofline: integer-bound (W = 0, I = 0); not a flop roofline.

            Work-depth: W/D is undefined (no work).
        Apply, one sweep of ``smooth``, per call with ``k`` columns:
            Sparse CSR, with ``z = n^2`` for a dense ``(n, n)`` matrix: ``W = (2 z + 3 n) k`` (the
            matvec, then subtract, scale and add), ``Q = z (V + w) + (n + 1) w + 11 V n k``,
            ``D = ceil(log2 m) + 4`` (the matvec's row reduction, then three dependent elementwise
            kernels; ``m = n`` dense), ``L = 4`` and ``S = 0``. A sweep is one work unit
            (``1 WU = 2 z k``).

            Breakdown: a dense matrix has no index bytes, ``Q = V (n^2 + 11 n k)`` (the matrix
            read once, the ``n x k`` operands of four kernels). ``smooth_from_zero`` with ``s``
            sweeps skips the first matvec: its first sweep is one scaling (``n k`` flops, one
            launch) and the others cost as above, ``1 + 4 (s - 1)`` launches. ``residual`` is one
            matvec and a subtraction: two launches.

            Complexity: O(z k) time per sweep (O(n^2 k) dense), O(n k) workspace.

            Roofline: a sweep's W/Q is about 0.25 flop per byte dense and 0.15 sparse for
            ``k = 1`` (memory-bound on the matrix read).

            Work-depth: W/D is about ``2 n^2 k / log2 n`` dense and ``2 z k / log2 m``
            sparse, fully parallel across rows, which is why Jacobi-smoothed cycles are
            ``SPMV_BOUND`` and may run on a GPU.

    Attributes:
        matrix (torch.Tensor): The level matrix ``A``, shape ``(n, n)``, dense or sparse
            CSR (int32 indices where they fit, since every sweep and residual multiplies
            by it).
        diag_inv (torch.Tensor): ``omega / diag(A)``, zero where the diagonal is
            near zero, shape ``(n,)``. The damping is already folded in.
    """

    matrix: torch.Tensor
    diag_inv: torch.Tensor

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return ``rhs - A x`` with the bound level matrix.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape as ``rhs``.

        Returns:
            torch.Tensor: Residual, same shape as ``rhs``.
        """
        return level_residual(self.matrix, rhs, x)

    def _scale_for(self, rhs: torch.Tensor) -> torch.Tensor:
        return self.diag_inv.unsqueeze(-1) if rhs.ndim == 2 else self.diag_inv

    def smooth(self, rhs: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` weighted Jacobi iterations from ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate (not modified), same shape as ``rhs``.
            steps (int): Number of sweeps.

        Returns:
            torch.Tensor: Updated iterate after ``steps`` sweeps.
        """
        if steps == 0:
            return x.clone()
        scale = self._scale_for(rhs)
        for _ in range(steps):
            x = x + scale * (rhs - self.matrix @ x)
        return x

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` weighted Jacobi iterations from the zero iterate.

        The first sweep is ``diag_inv * rhs`` (no ``A @ 0`` matvec).

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            steps (int): Number of sweeps.

        Returns:
            torch.Tensor: Iterate after smoothing, same shape as ``rhs``.
        """
        if steps == 0:
            return torch.zeros_like(rhs)
        scale = self._scale_for(rhs)
        x = scale * rhs
        for _ in range(steps - 1):
            x = x + scale * (rhs - self.matrix @ x)
        return x


def resolve_jacobi_default(
    smoother: MultigridSmoother | None,
    smoother_omega: float | None,
    jacobi_factory: Callable[[float | None], MultigridSmoother],
) -> MultigridSmoother:
    """Select an injected smoother or build the preset's Jacobi default.

    ``smoother_omega`` belongs specifically to the default Jacobi strategy;
    accepting it alongside an injected smoother would silently ignore user
    configuration.

    Args:
        smoother (MultigridSmoother | None): Explicit smoother strategy.
        smoother_omega (float | None): Damping for the Jacobi default.
        jacobi_factory (Callable[[float | None], MultigridSmoother]): Builds the tree's
            weighted-Jacobi smoother from a damping (``None`` for the spectral rule).

    Returns:
        MultigridSmoother: The explicit strategy or the factory's Jacobi smoother.

    Raises:
        ValueError: If both an explicit smoother and Jacobi damping are supplied.
    """
    if smoother is not None and smoother_omega is not None:
        raise ValueError("smoother_omega only applies when smoother is not provided")
    if smoother is not None:
        return smoother
    return jacobi_factory(smoother_omega)
