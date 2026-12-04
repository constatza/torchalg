"""Jacobi (diagonal scaling) preconditioner, sparse-CSR sibling.

Sparse-CSR counterpart of
``preconditioners.implementations.jacobi.JacobiPreconditioner`` (dense; kept
unmodified for comparison).
Same algorithm, separate implementation, tested against the dense result: the
sparse tree never imports the dense tree (enforced by ``tach.toml``). Same name,
disambiguated by package (``torch.mm`` vs. ``torch.sparse.mm`` convention),
never imported by the dense class. The only behavioral difference from the
dense sibling is how the diagonal is extracted: ``kernels.diagonal.
sparse_diagonal`` instead of ``torch.diagonal``, which has no sparse-CSR
overload.
"""

from __future__ import annotations

from typing import Self

import torch
from torch import nn

from torchalg.models.execution import RefusalReason
from torchalg.preconditioners.base import LinearPreconditioner, PreconditionerContext
from torchalg.sparse.kernels.diagonal import sparse_diagonal
from torchalg.utils import native
from torchalg.utils.numerics import ZERO_PIVOT_TOL


class JacobiPreconditioner(LinearPreconditioner[torch.Tensor], nn.Module):
    """Jacobi (diagonal scaling) preconditioner for sparse CSR systems: z = D^{-1}r.

    Follows the ``Preconditioner`` + ``nn.Module`` pattern established by the
    dense sibling: ``nn.Module.__init__()`` is called explicitly and
    ``inv_diag`` is stored via ``register_buffer`` (never
    ``register_parameter`` - it is never learned or autograd-tracked) so it
    participates in ``.to(device=..., dtype=...)`` propagation.

    Mathematical Properties:
        - M = diag(A) (diagonal of system matrix).
        - z = D^{-1}r where D = diag(A).
        - O(n) storage, O(nnz) extraction cost, O(n) application cost.
        - SPD if A is SPD.

    Cost:
        Setup:
            ``z = nnz``, ``m`` the largest row count, ``w`` the index width, ``V = 8`` bytes per
            ``float64``: ``W = 3n`` (the zero-pivot guard's ``abs``, the reciprocal and its
            scaling), ``Q = z (V + w) + (n + 1) w + 2Vn`` (read the index and value arrays once,
            write the diagonal and ``inv_diag``), ``D = ceil(log2 m) + 4`` (a per-row search for the
            diagonal, then the guard and reciprocal as dependent maps), ``L = 15`` and ``S = 0``
            (``sparse_diagonal`` reads no count back).

            Breakdown: Executed, torch path: the diagonal is a masked ``scatter_add`` over every
            stored entry plus a row-count difference, so ``W = z + 4n``, ``I = O(z)`` for the
            row-index expansion, ``Q`` is a constant number of passes over the ``z``-sized arrays
            and ``D = m + O(1)`` (the scatter's same-row additions are the only chain). Float64 on
            the CPU runs the extension in ``sparse_diagonal`` (one sequential pass, ``W = n``, ``L =
            1``), so its ``W`` and ``L`` drop accordingly (unverified).

            Complexity: O(z) time (the diagonal is read, not computed), O(n) memory
            (``inv_diag``).

            Roofline: W/Q is about 0.04 flop per byte at ``z = 5n`` (memory-bound).

            Work-depth: W/D = 3n / (ceil(log2 m) + 4), parallel; the setup adds no depth beyond a
            few maps.
        Apply, per call with ``k`` columns:
            ``W = nk``, ``Q = V(2nk + n)`` (read ``r`` and the ``n``-vector ``inv_diag``, write
            ``z``), ``D = 1``, ``L = 1``, ``S = 0``.

            Complexity: O(n k) time, O(n k) memory (the output).

            Roofline: W/Q = 0.04 flop per byte at ``k = 1`` (memory-bound).

            Work-depth: W/D = nk, fully parallel; the preconditioner adds no depth to the
            PCG iteration.

    Example:
        >>> import torch
        >>> matrix = torch.diag(torch.tensor([2.0, 4.0, 1.0])).to_sparse_csr()
        >>> precond = JacobiPreconditioner()
        >>> precond.setup(matrix)
        >>> z = precond.apply(torch.tensor([2.0, 4.0, 1.0]))  # z = D^{-1}r
    """

    def __init__(self) -> None:
        """Register the (not yet computed) inverse-diagonal buffer."""
        nn.Module.__init__(self)
        self.inv_diag: torch.Tensor
        self.register_buffer("inv_diag", None)

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Compute and register the inverse diagonal of a sparse CSR ``matrix``.

        Args:
            matrix (torch.Tensor): Sparse CSR system matrix ``A``, shape
                ``(n, n)``.
            context (PreconditionerContext | None): Ignored.
        """
        self.inv_diag = self._compute_operator(matrix)
        return self

    @property
    def is_ready(self) -> bool:
        """Whether the inverse diagonal has been computed.

        Returns:
            bool: ``True`` once ``setup()`` has stored ``inv_diag``.
        """
        return self.inv_diag is not None

    def _compute_operator(self, matrix: torch.Tensor) -> torch.Tensor:
        """Extract and invert the diagonal of a sparse CSR matrix.

        Args:
            matrix (torch.Tensor): Sparse CSR system matrix ``A``, shape
                ``(n, n)``.

        Returns:
            torch.Tensor: Dense diagonal inverse for fast elementwise
                multiplication, shape ``(n,)``.

        Raises:
            ValueError: If ``matrix`` is not sparse CSR (raised by
                ``sparse_diagonal``).
        """
        diag = sparse_diagonal(matrix)
        safe_diag = torch.where(
            diag.abs() < ZERO_PIVOT_TOL,
            torch.ones_like(diag),
            diag,
        )
        return 1.0 / safe_diag

    def native_pcg_preconditioner(self) -> native.PcgJacobi | RefusalReason:
        """The native PCG loop's copy of ``apply``: the inverse diagonal itself.

        Returns:
            native.PcgJacobi | RefusalReason: ``NO_EXPORT`` before ``setup`` or when ``inv_diag`` is
                not a CPU tensor. A float32 ``inv_diag`` is widened to
                float64, which holds its values exactly.
        """
        inv_diag = self.inv_diag
        if inv_diag is None or not native.widenable(inv_diag):
            return RefusalReason.NO_EXPORT
        return native.PcgJacobi(inv_diag.to(torch.float64))

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Apply diagonal scaling.

        Args:
            residual (torch.Tensor): Residual vector ``(n,)`` or block ``(n, k)``.
            context (PreconditionerContext | None): Ignored (Jacobi doesn't
                need context).

        Returns:
            torch.Tensor: Preconditioned residual z = D^{-1}r, same shape as
                ``residual``. A block is scaled row-wise (one column per
                right-hand side), never broadcast over its columns.
        """
        if residual.ndim == 1:
            return self.inv_diag * residual
        return self.inv_diag.unsqueeze(-1) * residual
