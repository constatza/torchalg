"""Incomplete LU (ILU(0)) preconditioner.

Dense masked port of the reference's `scipy.sparse.linalg.spilu`-backed
factorization: a natural-ordering, no-pivoting ILU(0) (Saad Algorithm 10.4)
computed on a dense ``torch.Tensor`` clone of ``A``, restricted to ``A``'s
original non-zero pattern - see ``_masked_factorization.py``;
the dense tree stays dense-only; sparse CSR lives in the separate
``torchalg.sparse`` tree.

Capability reduction from the reference, disclosed explicitly: the
reference's `scipy.sparse.linalg.spilu` accepted `drop_tol`/`fill_factor`,
allowing configurable fill-in beyond `A`'s original sparsity pattern (a
general incomplete LU, not strictly ILU(0)). This port is strict ILU(0)
only - no fill-in beyond the original pattern, and no `drop_tol`/
`fill_factor` parameters at all. `ILUPreconditioner.__init__` takes only
`matrix`.

References:
    - Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed.
      SIAM. Sec. 10.3.2, Algorithm 10.4 (ILU(0)).
"""

from __future__ import annotations

from typing import Self

import torch
from torch import nn

from ..base import LinearPreconditioner, Placement, PreconditionerContext
from ._masked_factorization import dense_ilu0


class ILUPreconditioner(LinearPreconditioner[torch.Tensor], nn.Module):
    """Incomplete LU preconditioner: ``z = (LU)^{-1}r``.

    Incomplete LU factorization preconditioner. More effective than Jacobi,
    but more expensive to apply.

    Follows the ``Preconditioner`` + ``nn.Module`` pattern established by
    ``JacobiPreconditioner``: ``nn.Module.__init__()`` is called explicitly
    and the combined ``L``/``U`` factor is stored via ``register_buffer``
    (never ``register_parameter`` - it is never learned or
    autograd-tracked) so it participates in ``.to(device=..., dtype=...)``
    propagation.

    Mathematical Properties:
        - ``M ≈ A`` via incomplete LU factorization (no fill-in beyond
          ``A``'s original non-zero pattern - natural ordering, no
          pivoting).
        - ``z = (LU)^{-1}r`` via forward/backward triangular solves.
        - Not guaranteed SPD even if ``A`` is SPD.

    Storage: ``O(n^2)`` — the combined ``L``/``U`` factor is a dense ``(n, n)``
    buffer, not a sparse structure sized by ``nnz(A)``.

    Cost:
        Setup, once per matrix values:
            dense ``(n, n)`` matrix, ``z = nnz(A)``, ``lv_f`` the levels of the forward dependency
            DAG (rows of one level are independent; Anderson and Saad 1989), ``V = 8`` bytes per
            ``float64``: ``W = 2 sum_{(i,j)} |{k < min(i, j) : (i,k), (k,j) in pattern}| + nnz(L)``,
            ``Q = 2Vn^2`` (read the dense ``A``, write the packed factor), ``D = lv_f``, ``L = 1``
            and ``S = 0`` for a fused kernel.

            Breakdown: executed, float64 on the CPU runs one single-threaded Rust pass (depth
            ``n``, one launch). Otherwise ``_masked_factorization.dense_ilu0`` is a right-looking
            elimination with one masked rank-1 update of the ``r_k x c_k`` block per pivot, ``r_k``
            and ``c_k`` the stored entries of column ``k`` below and of row ``k`` right of the
            diagonal: work ``2n^2 + sum_k (r_k + 2 r_k c_k)`` (the two pattern splits' row counts,
            each a reduction over all ``n^2`` entries; then per pivot the column scale, outer
            product and subtraction), so the ``n^2`` scans dominate a sparse pattern and the sum
            reaches the dense LU's ``2n^3 / 3`` for a dense one; bytes about ``8Vn^2 + 6V sum_k
            r_k c_k``; depth ``8n`` (the ``n - 1`` pivots are a dependent chain of about eight
            kernels each); ``11n`` launches (one host-driven step per pivot); 4 host syncs (the
            row counts and the ``nonzero`` of each of the two pattern splits; there is no pivot
            check). Setup is launch-bound.

            Complexity: O(n^2 + sum_k r_k c_k) time, O(n^2) memory (the combined factor is a
            dense buffer, not sized by ``nnz(A)``).

            Roofline: W/Q = W / (2V n^2) flop per byte: far below 0.1 for a sparse pattern
            (memory-bound; the ``n^2`` traffic dominates).

            Work-depth: W/D = W / lv_f, level-limited; the executed paths run ``D = n`` or
            ``8n``.
        Apply, per call with ``k`` columns:
            two dense ``solve_triangular`` calls on the packed factor (each reads only its own
            triangle, the first with a unit diagonal), independent of the pattern: ``W = 2n^2 k``,
            ``Q = V(n^2 + 4nk)``, ``D = 2n`` (forward then backward substitution; the sparse twin
            has ``lv_f + lv_b``), ``L = 2`` and ``S = 0``.

            Complexity: O(n^2 k) time, O(n k) workspace (the intermediate ``y``).

            Roofline: W/Q = 0.25 flop per byte at ``k = 1`` (memory-bound).

            Work-depth: W/D = nk, depth-limited: the substitution chain keeps the solve on
            the CPU (``Placement.SEQUENTIAL_SWEEP``).

    Example:
        >>> import torch
        >>> matrix = torch.eye(3, dtype=torch.float64) * 2.0
        >>> precond = ILUPreconditioner()
        >>> precond.setup(matrix)
        >>> z = precond.apply(torch.ones(3, dtype=torch.float64))
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def __init__(self) -> None:
        """Register the (not yet computed) combined LU-factor buffer."""
        nn.Module.__init__(self)
        self._operator: torch.Tensor
        self.register_buffer("_operator", None)

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Compute and register the dense ILU(0) factorization of ``matrix``.

        Args:
            matrix (torch.Tensor): System matrix ``A``, shape ``(n, n)``.
            context (PreconditionerContext | None): Ignored.
        """
        self._operator = self._compute_operator(matrix)
        return self

    def _compute_operator(self, matrix: torch.Tensor) -> torch.Tensor:
        """Compute the dense ILU(0) factorization of the system matrix.

        Args:
            matrix (torch.Tensor): Dense system matrix ``A``.

        Returns:
            torch.Tensor: Combined ``L``/``U`` factor tensor.
        """
        return dense_ilu0(matrix)

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Solve ``(LU) z = r`` via forward/backward triangular solves.

        Args:
            residual (torch.Tensor): Residual vector(s) ``r``, shape
                ``(n,)`` or ``(n, k)``.
            context (PreconditionerContext | None): Ignored (ILU doesn't
                need context).

        Returns:
            torch.Tensor: Preconditioned residual ``z = (LU)^{-1}r``.
        """
        # ``solve_triangular`` reads only the triangle it is told about, and
        # ``unitriangular=True`` ignores the diagonal, so the packed factor
        # serves as both ``L`` (unit diagonal) and ``U`` without building
        # ``tril``/``triu``/identity copies on every application.
        residual_matrix = residual if residual.ndim > 1 else residual.unsqueeze(-1)
        intermediate = torch.linalg.solve_triangular(
            self._operator, residual_matrix, upper=False, unitriangular=True
        )
        solution = torch.linalg.solve_triangular(self._operator, intermediate, upper=True)
        return solution if residual.ndim > 1 else solution.squeeze(-1)
