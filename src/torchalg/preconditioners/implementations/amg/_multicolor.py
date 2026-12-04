"""Multicolour symmetric Gauss-Seidel relaxation on a dense matrix.

The dense sibling of the sparse tree's multicolour sweeps
(``torchalg.sparse.preconditioners.amg._gauss_seidel``): the same greedy colouring of the
pattern of ``A`` (``native.greedy_coloring``: rows in ascending order, each the smallest
colour its neighbours in ``A + A^T`` leave free) and the same update order. The rows of
one colour class never read each other, so a class updates at once; a forward sweep
visits the classes in ascending colour, the backward sweep in descending colour. Row
``i`` takes ``((b_i - after_i) - before_i) / a_ii`` forward and ``((b_i - before_i) -
after_i) / a_ii`` backward, ``before_i`` and ``after_i`` its products over the columns of
earlier and later colours. A zero diagonal freezes its row to the target, ``b_i -
after_i`` forward and ``b_i - before_i`` backward, as in the sparse tree (the natural
dense sweep instead leaves such rows unchanged).

References:
    - Adams, M. F. (2001). A distributed memory unstructured Gauss-Seidel algorithm for
      multigrid smoothers. In *Proceedings of the 2001 ACM/IEEE Conference on
      Supercomputing (SC '01)*. doi:10.1145/582034.582038.
    - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
      §3.3.3 Algorithm 3.6 (greedy multicolouring), §12.4 (multicolour orderings).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from torchalg.utils import native

_ZERO_PIVOT_TOL = 1e-14
"""A diagonal at most this in magnitude freezes its row, as the sparse tree's
``ZERO_PIVOT_TOL``."""


@dataclass(frozen=True, slots=True)
class _ColorClass:
    """The rows of one colour class and their split of ``A``.

    Attributes:
        rows (torch.Tensor): int64 rows of the class, ascending, shape ``(m,)``.
        before (torch.Tensor): Dense ``(m, n)``: the rows' entries in columns of an
            earlier colour, zero elsewhere.
        after (torch.Tensor): Dense ``(m, n)``: their entries in columns of a later colour.
        pivot (torch.Tensor): The rows' diagonal, ``1`` on frozen rows, shape ``(m,)``.
        frozen (torch.Tensor): Boolean mask of the zero-pivot rows, shape ``(m,)``.
    """

    rows: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    pivot: torch.Tensor
    frozen: torch.Tensor


def _as_column(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return values.unsqueeze(-1) if like.ndim == 2 else values


def _update_class(
    color: _ColorClass,
    first: torch.Tensor,
    fresh: torch.Tensor,
    rhs: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """``x`` with the rows of ``color`` updated, the ``first`` product subtracted first.

    Args:
        color (_ColorClass): The class to update.
        first (torch.Tensor): The class's product carried from the previous sweep.
        fresh (torch.Tensor): The class's product over the rows this sweep has updated.
        rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
        x (torch.Tensor): Current iterate, same shape.

    Returns:
        torch.Tensor: A new iterate; ``x`` is not modified.
    """
    target = rhs[color.rows] - first @ x
    value = torch.where(
        _as_column(color.frozen, x), target, (target - fresh @ x) / _as_column(color.pivot, x)
    )
    return x.index_copy(0, color.rows, value)


@dataclass(frozen=True, slots=True)
class PreparedMulticolorGaussSeidel:
    """Multicolour symmetric Gauss-Seidel bound to one dense matrix (``PreparedSmoother``).

    Cost:
        Apply, one symmetric iteration, dense ``(n, n)`` matrix, ``k`` columns, ``c``
        colours: per class and direction two dense products over the class's rows (the
        zero entries included), so ``W = 4n^2 k + O(nk)``, ``Q = V(2n^2 + O(cnk))``,
        ``D = 2c(ceil(log2 n) + 3)``, ``L = 12c`` and ``S = 0``.

    Attributes:
        matrix (torch.Tensor): The dense matrix ``A`` (for cycle residuals).
        classes (tuple[_ColorClass, ...]): The colour classes, ascending.
    """

    matrix: torch.Tensor
    classes: tuple[_ColorClass, ...]

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return ``rhs - A x`` with the bound level matrix.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape as ``rhs``.

        Returns:
            torch.Tensor: Residual, same shape as ``rhs``.
        """
        return rhs - self.matrix @ x

    def smooth(self, rhs: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` symmetric multicolour iterations from ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape; not modified.
            steps (int): Number of symmetric iterations.

        Returns:
            torch.Tensor: Updated iterate, same shape as ``x``.
        """
        if steps == 0:
            return x.clone()
        for _ in range(steps):
            for color in self.classes:
                x = _update_class(color, color.after, color.before, rhs, x)
            for color in reversed(self.classes):
                x = _update_class(color, color.before, color.after, rhs, x)
        return x

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` symmetric multicolour iterations from the zero guess.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            steps (int): Number of symmetric iterations.

        Returns:
            torch.Tensor: Iterate after ``steps`` iterations, same shape as ``rhs``.
        """
        return self.smooth(rhs, torch.zeros_like(rhs), steps)


def prepare_multicolor_gauss_seidel(A: torch.Tensor) -> PreparedMulticolorGaussSeidel:
    """Colour the pattern of the dense ``A`` and split each class's rows by column colour.

    Cost:
        Once per matrix, ``c`` colours: one sparse copy of the pattern for the greedy
        colouring (``W = O(n^2)``, an ``O(nnz)`` host pass), then per class two masked
        row copies, ``W = O(n^2)`` in all, ``D = O(nnz)`` (the serial
        colouring pass), ``L = O(c)`` and ``S = c + 1``.

    Args:
        A (torch.Tensor): Dense square matrix.

    Returns:
        PreparedMulticolorGaussSeidel: Reusable sweeps over ``A``.
    """
    color = native.greedy_coloring((A != 0).to_sparse_csr()).to(A.device)
    diagonal = torch.diagonal(A)
    frozen = diagonal.abs() <= _ZERO_PIVOT_TOL
    pivot = torch.where(frozen, torch.ones_like(diagonal), diagonal)
    zero = torch.zeros((), dtype=A.dtype, device=A.device)
    classes: list[_ColorClass] = []
    for c in range(int(color.max()) + 1 if color.numel() else 0):
        rows = torch.nonzero(color == c).squeeze(-1)
        block = A[rows]
        classes.append(
            _ColorClass(
                rows=rows,
                before=torch.where(color < c, block, zero),
                after=torch.where(color > c, block, zero),
                pivot=pivot[rows],
                frozen=frozen[rows],
            )
        )
    return PreparedMulticolorGaussSeidel(A, tuple(classes))
