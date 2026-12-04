"""Dense transfer operator for multigrid-style prolongation and restriction.

Promoted out of ``preconditioners.implementations.amg.transfer`` because
this class only ever requires its ``P`` argument to be a
dense ``torch.Tensor`` and does plain ``P @ x`` / ``P.T @ x`` - nothing about
it assumes anything about any other tensor in the system (not the fine-grid
matrix ``A``, not any result format). That makes it format-agnostic in
exactly the same sense as ``torchalg.utils.spectral``'s Arnoldi routine, so
it lives here as a dependency-free leaf consumed by the AMG and POD trees
(``PODCoarseningStrategy``'s basis ``Phi_r`` is always dense, even when the
fine-grid matrix is sparse CSR).
"""

from __future__ import annotations

import torch

from torchalg.utils.device import moved_tensor


class DenseTransferOperator:
    """Transfer operator backed by a dense prolongation matrix P.

    Prolongation: ``P @ coarse`` (inject coarse correction to fine grid).
    Restriction: ``P.T @ fine`` (Galerkin restriction, R = P^T).

    Cost:
        Setup:
            ``W = 0``, ``Q = 0``, ``D = 0``, ``L = 0``, ``S = 0``: the constructor keeps ``P`` and
            its transposed view, with no copy.

            Breakdown: ``moved_to`` copies ``P`` once (``Q = 2 V n_f n_c``, ``L = 1``).

            Complexity: ``O(1)`` time, ``O(1)`` extra memory.

            Roofline: no flops, no traffic.

            Work-depth: ``W/D`` is undefined (no work).
        Apply, per call with ``k`` columns (``prolongate`` or ``restrict``):
            ``W = 2 n_f n_c k``, ``Q = V (n_f n_c + (n_f + n_c) k)``, ``D = ceil(log2 max(n_f, n_c))
            + 1``, ``L = 1``, ``S = 0``, for ``n_f`` fine and ``n_c`` coarse unknowns and ``V = 8``
            bytes per ``float64``; the transposed view needs no copy.

            Complexity: ``O(n_f n_c k)`` time, ``O((n_f + n_c) k)`` workspace.

            Roofline: ``W/Q`` is about 0.25 flop per byte at ``k = 1``, rising to
            ``k / 4`` (memory-bound for a vector, compute-bound for a block).

            Work-depth: ``W/D = 2 n_f n_c k / (ceil(log2 max(n_f, n_c)) + 1)`` (parallel).

    Args:
        P (torch.Tensor): Prolongation matrix (n_fine x n_coarse), dense.
    """

    def __init__(self, P: torch.Tensor) -> None:
        """Store the prolongation matrix and its transpose (Galerkin restriction).

        Args:
            P (torch.Tensor): Prolongation matrix (n_fine x n_coarse), dense.
        """
        self._P = P
        self._R = P.T

    @property
    def prolongation(self) -> torch.Tensor:
        """The dense prolongation ``P``, shape ``(n_fine, n_coarse)``; ``R`` is its transpose.

        Returns:
            torch.Tensor: The stored ``P``.
        """
        return self._P

    def prolongate(self, coarse: torch.Tensor) -> torch.Tensor:
        """Interpolate coarse-grid vector to fine grid.

        Args:
            coarse (torch.Tensor): Coarse-grid vector of length n_coarse.

        Returns:
            torch.Tensor: Fine-grid vector of length n_fine.
        """
        return self._P @ coarse

    def restrict(self, fine: torch.Tensor) -> torch.Tensor:
        """Restrict fine-grid vector to coarse grid (R = P^T).

        Args:
            fine (torch.Tensor): Fine-grid vector of length n_fine.

        Returns:
            torch.Tensor: Coarse-grid vector of length n_coarse.
        """
        return self._R @ fine

    def moved_to(self, device: torch.device, dtype: torch.dtype) -> DenseTransferOperator:
        """Return this operator with its matrices on ``device`` (values cast to ``dtype``).

        Args:
            device (torch.device): Target device.
            dtype (torch.dtype): Target floating dtype.

        Returns:
            DenseTransferOperator: The moved operator.
        """
        return DenseTransferOperator(moved_tensor(self._P, device, dtype))
