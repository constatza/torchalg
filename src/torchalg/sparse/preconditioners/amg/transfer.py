"""Sparse-backed transfer operator for multigrid prolongation and restriction.

Second implementation of ``preconditioners.implementations.amg.protocols
.TransferOperator`` (dense ``DenseTransferOperator`` is the first):
uses ``torch.sparse.mm`` instead of a dense ``@`` so the
fine-grid-sized prolongation matrix ``P`` never needs a dense ``(n,
n_coarse)`` materialization.
"""

from __future__ import annotations

import torch

from torchalg.utils.csr_index import compact_csr_indices
from torchalg.utils.device import moved_tensor


class SparseTransferOperator:
    """Transfer operator backed by a sparse CSR prolongation matrix P.

    Prolongation: ``P @ coarse`` (inject coarse correction to fine grid).
    Restriction: ``P.T @ fine`` (Galerkin restriction, R = P^T).

    Cost:
        Setup:
            ``p = nnz(P)``, ``w`` the index width (4 after ``compact_csr_indices``), ``V = 8`` bytes
            per ``float64``: one CSR transpose, ``W = 0``, ``I = O(p)``, ``Q = 2p(V + w) + O((n_f +
            n_c) w)`` (read ``P``, write ``R``), ``D = O(log p)`` (a sort), ``L = O(1)`` and ``S =
            0``; paid once per level (``moved_to`` moves the stored pair and never retransposes).

            Complexity: O(p log p) time, O(p) memory (the second copy, ``R``).

            Roofline: integer-bound (W = 0, I = O(p)); not a flop roofline.

            Work-depth: W/D = 0, parallel (a sort).
        Apply, each ``prolongate`` or ``restrict`` is one SpMV, ``k`` columns:
            ``W = 2pk``, ``Q = p(V + w) + (n_r + 1)w + Vk(n_f + n_c)`` (``n_r`` rows of the applied
            matrix, ``n_f`` and ``n_c`` the fine and coarse sizes), ``D = ceil(log2 m_P) + 1`` with
            ``m_P`` the largest row count, ``L = 1`` and ``S = 0``; a cycle applies one of each per
            non-coarsest level.

            Complexity: O(p k) time, O((n_f + n_c) k) memory (the result).

            Roofline: W/Q is about 0.15 flops per byte (memory-bound).

            Work-depth: W/D = 2pk / (ceil(log2 m_P) + 1) is large, so the transfers
            parallelize well.

    Args:
        P (torch.Tensor): Sparse CSR prolongation matrix (n_fine x
            n_coarse).
    """

    def __init__(self, P: torch.Tensor) -> None:
        """Store the sparse prolongation matrix and build its transpose once.

        ``P`` is kept by reference (an operator never mutates it, and a
        hierarchy never mutates a built ``P`` in place); only an inference
        tensor is copied, because ``P.t()`` fails on one with "Cannot set
        version_counter for inference tensor" and the operator must persist
        past the inference-mode block that built it.

        Args:
            P (torch.Tensor): Sparse CSR prolongation matrix (n_fine x
                n_coarse).
        """
        with torch.inference_mode(False):
            prolongation = P.clone() if P.is_inference() else P
            # int32 indices: ``P``/``R`` are applied every cycle (``utils.csr_index``).
            self._P = compact_csr_indices(prolongation)
            self._R = compact_csr_indices(prolongation.t().to_sparse_csr())

    @property
    def prolongation(self) -> torch.Tensor:
        """``P`` as sparse CSR, int32 indices where they fit."""
        return self._P

    @property
    def restriction(self) -> torch.Tensor:
        """``R = P^T`` as sparse CSR, int32 indices where they fit."""
        return self._R

    def prolongate(self, coarse: torch.Tensor) -> torch.Tensor:
        """Interpolate coarse-grid vector to fine grid.

        Args:
            coarse (torch.Tensor): Dense coarse-grid vector of length
                n_coarse.

        Returns:
            torch.Tensor: Dense fine-grid vector of length n_fine.
        """
        return _sparse_matvec(self._P, coarse)

    def restrict(self, fine: torch.Tensor) -> torch.Tensor:
        """Restrict fine-grid vector to coarse grid (R = P^T).

        Args:
            fine (torch.Tensor): Dense fine-grid vector of length n_fine.

        Returns:
            torch.Tensor: Dense coarse-grid vector of length n_coarse.
        """
        return _sparse_matvec(self._R, fine)

    def moved_to(self, device: torch.device, dtype: torch.dtype) -> SparseTransferOperator:
        """Return this operator with its matrices on ``device`` (values cast to ``dtype``).

        Args:
            device (torch.device): Target device.
            dtype (torch.dtype): Target floating dtype.

        Returns:
            SparseTransferOperator: The moved operator.
        """
        moved = object.__new__(SparseTransferOperator)
        # Move the stored pair; rebuilding would recompute the transpose.
        moved._P = moved_tensor(self._P, device, dtype)
        moved._R = moved_tensor(self._R, device, dtype)
        return moved


class TransferOperatorMemo:
    """Builds one ``SparseTransferOperator`` per prolongation tensor, for one setup stage.

    Setup algorithms rebuild sub-hierarchies over the same prolongations many
    times (adaptive ``_solve`` per candidate, bootstrap improvement passes);
    wrapping each ``P`` through this memo transposes it once per stage
    instead of once per sub-hierarchy. Keyed by tensor identity and holding
    the prolongations alive, so it must not outlive the stage and a memoized
    ``P`` must not be mutated in place. Callable as the
    ``prolongation -> TransferOperator`` factory ``BootstrapSetup`` expects.
    """

    def __init__(self) -> None:
        """Start with no operators."""
        self._operators: dict[int, tuple[torch.Tensor, SparseTransferOperator]] = {}

    def __call__(self, P: torch.Tensor) -> SparseTransferOperator:
        """Return the operator of ``P``, building it on first use.

        Args:
            P (torch.Tensor): Sparse CSR prolongation matrix.

        Returns:
            SparseTransferOperator: Shared by every later call with this tensor.
        """
        key = id(P)
        entry = self._operators.get(key)
        if entry is None:
            # ``P`` is stored beside its operator so its id cannot be recycled.
            entry = (P, SparseTransferOperator(P))
            self._operators[key] = entry
        return entry[1]


def _sparse_matvec(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Sparse-CSR-matrix @ dense-vector product, dense output.

    A vector goes through the SpMV kernel directly: routing it through SpMM on an
    ``(n, 1)`` view measured 2-3x slower per transfer on CPU (results equal to rounding).

    Args:
        matrix (torch.Tensor): Sparse CSR matrix, shape ``(m, n)``.
        vector (torch.Tensor): Dense vector, shape ``(n,)`` or ``(n, k)``.

    Returns:
        torch.Tensor: Dense result, same ``ndim`` as ``vector``.
    """
    return matrix @ vector
