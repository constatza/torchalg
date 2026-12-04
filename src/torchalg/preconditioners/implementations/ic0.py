"""Zero-level incomplete Cholesky (IC(0)) preconditioner.

Dense masked port of the reference's numba-JIT IC(0) kernel: computes
updates only on entries within the original sparsity pattern of the lower
triangle of ``A`` (the IC(0) property), using plain dense ``torch.Tensor``
operations instead of a sparse/JIT kernel - see ``_masked_factorization.py``;
the dense tree stays dense-only; sparse CSR lives in the separate
``torchalg.sparse`` tree.

References:
    - Meijerink, J. A., & van der Vorst, H. A. (1977). An iterative solution
      method for linear systems of which the coefficient matrix is a
      symmetric M-matrix. Math. Comp. 31(137), 148-162.
"""

from __future__ import annotations

from typing import Self

import torch
from torch import nn

from ..base import LinearPreconditioner, Placement, PreconditionerContext
from ._masked_factorization import dense_ic0
from ._triangular import cholesky_factor_solve


class IC0Preconditioner(LinearPreconditioner[torch.Tensor], nn.Module):
    """Zero-level incomplete Cholesky preconditioner for SPD systems.

    Computes IC(0) factorization: ``L @ L.T ≈ A`` where ``L`` maintains the
    sparsity pattern of the lower triangle of ``A``: every non-zero stored
    value is pattern, there is no drop tolerance.

    Best suited for:
    - Sparse symmetric positive definite matrices.
    - Problems where structure preservation is important.
    - Systems where ILU is too expensive but Jacobi insufficient.

    Follows the ``Preconditioner`` + ``nn.Module`` pattern established by
    ``JacobiPreconditioner``: ``nn.Module.__init__()`` is called explicitly
    and the factor ``L`` is stored via ``register_buffer`` (never
    ``register_parameter`` - it is never learned or autograd-tracked) so it
    participates in ``.to(device=..., dtype=...)`` propagation.

    Mathematical background:
        Preconditioner ``M = L @ L.T``. Solve ``M z = r`` with two
        triangular solves: forward ``L y = r``, backward ``L.T z = y``.

    Storage: ``O(n^2)`` — ``_masked_factorization.dense_ic0`` returns a full
    ``(n, n)`` buffer; entries outside the sparsity mask are zeroed, not omitted,
    so this is a dense masked port (see the module docstring), not a true sparse
    structure.

    Cost:
        Setup, once per matrix values:
            dense ``(n, n)`` matrix, ``c_ij`` the common earlier columns of rows ``i`` and ``j``,
            ``d_i`` the strictly-lower entries of row ``i``, ``lv_f`` the levels of the
            factorization's dependency DAG (rows of one level are independent; Anderson and Saad
            1989), ``V = 8`` bytes per ``float64``: ``W = sum_{(i,j)} (2 c_ij + 1) + sum_i (2 d_i +
            2)``, ``Q = 2Vn^2`` (read the dense ``A``, write the dense ``L``), ``D = lv_f``, ``L =
            1`` and ``S = 1`` (the breakdown flag) for a fused kernel.

            Breakdown: executed, float64 on the CPU runs one single-threaded Rust pass (depth
            ``n``, one launch, no host sync). Otherwise ``dense_ic0`` is a right-looking Cholesky
            that at pivot ``k`` scales the ``b_k`` stored rows of column ``k`` and applies one
            masked outer product to the ``b_k x b_k`` block they span: work ``2n^2 + sum_k
            (2 b_k^2 + b_k + 1)`` (the pattern scan, then per pivot the outer product, the
            subtraction, the column scale and the square root), so the ``n^2`` scan dominates a
            sparse pattern and the sum reaches the dense Cholesky's ``2n^3 / 3`` for a dense one;
            bytes about ``10Vn^2 + 6V sum_k b_k^2``; depth ``8n`` (the pivots are a dependent
            chain of about eight kernels each); ``13n`` launches (one host-driven step per pivot,
            three for a pivot with no stored rows below); 3 host syncs (the row counts and the
            ``nonzero`` of the pattern split, and the single positive-pivot read after the loop).
            Setup is launch-bound (launches and depth grow with ``n``, not with the pattern).

            Complexity: O(n^2 + sum_i d_i^2) time, O(n^2) memory (a dense masked buffer,
            entries outside the mask zeroed, not omitted; not a sparse structure).

            Roofline: W/Q = (2 c + 3) z_L / (2V n^2) flop per byte, ``c`` the mean ``c_ij``,
            ``z_L`` the lower pattern entries: far below 0.1 for a sparse pattern
            (memory-bound; the ``n^2`` traffic dominates).

            Work-depth: W/D = W / lv_f, level-limited; the executed paths run ``D = n`` or
            ``8n``.
        Apply, per call with ``k`` columns:
            two dense ``solve_triangular`` calls against the full factor, independent of the
            pattern: ``W = 2n^2 k``, ``Q = V(n^2 + 4nk)`` (each solve reads its triangle once), ``D
            = 2n`` (forward then backward substitution, each a recurrence; the sparse twin has
            ``lv_f + lv_b``), ``L = 2`` and ``S = 0``.

            Complexity: O(n^2 k) time, O(n k) workspace (the intermediate ``y``).

            Roofline: W/Q = 0.25 flop per byte at ``k = 1`` (memory-bound), growing with
            ``k``.

            Work-depth: W/D = nk, depth-limited: the substitution chain keeps the solve on
            the CPU (``Placement.SEQUENTIAL_SWEEP``).

    Breakdown:
        IC(0) is not guaranteed to exist for every SPD matrix (it can
        require a square root of a non-positive diagonal value).
        ``setup()`` raises ``ValueError`` naming the first non-positive
        pivot, instead of letting ``nan``/``inf`` propagate silently through
        ``apply()`` - a caller that wants to treat breakdown as a soft
        failure (e.g. mark one preconditioner in a sweep as broken rather
        than aborting) should catch ``ValueError`` around ``setup()``.

    Attributes:
        _operator (torch.Tensor): Lower triangular factor ``L``.

    Example:
        >>> import torch
        >>> matrix = torch.eye(3, dtype=torch.float64) * 2.0
        >>> precond = IC0Preconditioner()
        >>> precond.setup(matrix)
        >>> z = precond.apply(torch.ones(3, dtype=torch.float64))
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def __init__(self) -> None:
        """Configure IC(0) preconditioner; the factorization is built by ``setup()``."""
        nn.Module.__init__(self)
        self._operator: torch.Tensor
        self.register_buffer("_operator", None)

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Compute and register the dense IC(0) factorization of ``matrix``.

        Args:
            matrix (torch.Tensor): Symmetric positive-definite system
                matrix ``A``, shape ``(n, n)``.
            context (PreconditionerContext | None): Ignored.
        """
        self._operator = self._compute_operator(matrix)
        return self

    def _compute_operator(self, matrix: torch.Tensor) -> torch.Tensor:
        """Compute the dense IC(0) factorization of the system matrix.

        Args:
            matrix (torch.Tensor): Symmetric positive-definite dense system
                matrix ``A``.

        Returns:
            torch.Tensor: Lower triangular incomplete Cholesky factor ``L``.
        """
        return dense_ic0(matrix)

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: ``"IC0()"``.
        """
        return "IC0()"

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Solve ``(L @ L.T) z = r`` by two triangular solves.

        Args:
            residual (torch.Tensor): Residual vector(s) ``r``, shape
                ``(n,)`` or ``(n, k)``.
            context (PreconditionerContext | None): Ignored (IC(0) doesn't
                need context).

        Returns:
            torch.Tensor: Preconditioned residual ``z = M^{-1}r``.
        """
        return cholesky_factor_solve(self._operator, residual)
