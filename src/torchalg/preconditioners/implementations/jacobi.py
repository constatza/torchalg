"""Jacobi (diagonal scaling) preconditioner."""

from __future__ import annotations

from typing import Self

import torch
from torch import nn

from torchalg.utils.numerics import ZERO_PIVOT_TOL

from ..base import LinearPreconditioner, PreconditionerContext


class JacobiPreconditioner(LinearPreconditioner[torch.Tensor], nn.Module):
    """Jacobi (diagonal scaling) preconditioner: z = D^{-1}r.

    Diagonal preconditioning using the inverse of the matrix diagonal. Fast
    to apply, effective for diagonally dominant matrices.

    This is the first buffer-holding preconditioner in the port, and
    establishes the pattern every later stage's stateful preconditioner
    (ILU, IC0, ICholesky, AMG, POD) reuses: multiply-inherit
    ``Preconditioner`` (via ``LinearPreconditioner``) and ``nn.Module``,
    call ``nn.Module.__init__()`` explicitly, then store the precomputed
    tensor via ``register_buffer`` rather than a plain attribute. A plain
    attribute would not move under ``.to(device=...)``/``.to(dtype=...)`` -
    ``register_buffer`` is what gets that propagation for free from
    ``nn.Module``'s already-trusted implementation, with
    ``register_parameter`` deliberately avoided since ``inv_diag`` is never
    learned or autograd-tracked.

    Because ``setup()`` builds and registers ``inv_diag`` directly, it does
    not call ``LinearPreconditioner.setup()`` (which would instead store
    the result as a plain ``self._operator`` attribute, invisible to
    ``nn.Module``'s buffer machinery); ``_compute_operator`` is still
    implemented to satisfy ``LinearPreconditioner``'s interface contract.
    ``__init__`` only registers the ``inv_diag`` buffer placeholder
    (``None``); ``setup(matrix)`` computes and assigns its real value.

    Mathematical Properties:
        - M = diag(A) (diagonal of system matrix).
        - z = D^{-1}r where D = diag(A).
        - O(n) storage, O(n) application cost.
        - SPD if A is SPD.

    Cost:
        Setup, dense ``(n, n)`` matrix, ``V = 8`` bytes per ``float64``:
            ``W = 3n`` (absolute value, reciprocal, the scale of ``1.0 / d``), ``Q = 2Vn`` (read
            the ``n`` diagonal entries, write ``inv_diag``), ``D = 5`` (five dependent elementwise
            kernels), ``L = 6`` (``abs``, ``lt``, ``ones_like``, ``where``, and ``1.0 / d``
            dispatched as a reciprocal and a scale) and ``S = 0``. Nothing touches the ``n^2``
            off-diagonal entries.

            Breakdown: executed, the six ``n``-vector kernels move about ``11 V n`` bytes.

            Complexity: O(n) time, O(n) memory (``inv_diag``).

            Roofline: W/Q = 3 / (2V) = 0.19 flop per byte at the minimum, 0.03 executed
            (memory-bound).

            Work-depth: W/D = 3n / 5, fully parallel.
        Apply, per call with ``k`` columns:
            ``W = nk``, ``Q = V(2nk + n)`` (read ``r`` and ``inv_diag``, write ``z``), ``D = 1``,
            ``L = 1`` and ``S = 0``.

            Complexity: O(n k) time, O(n k) memory (the output).

            Roofline: W/Q = 0.04 flop per byte at ``k = 1`` (memory-bound).

            Work-depth: W/D = nk, fully parallel; the preconditioner adds no depth to the
            PCG iteration.

    Example:
        >>> import torch
        >>> matrix = torch.diag(torch.tensor([2.0, 4.0, 1.0]))
        >>> precond = JacobiPreconditioner().setup(matrix)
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
        """Compute and register the inverse diagonal of ``matrix``.

        Args:
            matrix (torch.Tensor): System matrix A, shape ``(n, n)``.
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
        """Extract and invert the diagonal from matrix.

        Args:
            matrix (torch.Tensor): System matrix A, shape ``(n, n)``.

        Returns:
            torch.Tensor: Diagonal inverse for fast elementwise
                multiplication, shape ``(n,)``.
        """
        diag = torch.diagonal(matrix)
        safe_diag = torch.where(
            diag.abs() < ZERO_PIVOT_TOL,
            torch.ones_like(diag),
            diag,
        )
        return 1.0 / safe_diag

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
