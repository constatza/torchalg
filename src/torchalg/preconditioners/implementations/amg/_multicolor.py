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

from torchalg.multigrid.multicolor import ColorClass, multicolor_sweeps
from torchalg.multigrid.residual import level_residual
from torchalg.utils import native
from torchalg.utils.numerics import ZERO_PIVOT_TOL


@dataclass(frozen=True, slots=True)
class PreparedMulticolorGaussSeidel:
    """Multicolour symmetric Gauss-Seidel bound to one dense matrix (``PreparedSmoother``).

    Cost:
        Apply:
            one symmetric iteration, dense ``(n, n)`` matrix, ``k`` columns, ``c`` colours, ``V =
            8`` bytes: per class and direction two dense products over the class's rows (the zero
            entries included), so ``W = 8 n^2 k + O(nk)``, ``Q = V (4 n^2 + O(c n k))``, ``D =
            2c(ceil(log2 n) + 3)``, ``L = 12c`` and ``S = 0``.

            Complexity: ``O(n^2 k)`` time per iteration, ``O(n^2)`` memory (the ``before`` and
            ``after`` splits are two dense copies of the rows).

            Roofline: ``W/Q = k / 4`` flops per byte (memory-bound for small ``k``).

            Work-depth: ``W/D = 4 n^2 k / (c (ceil(log2 n) + 3))``; parallel inside a class,
            sequential across the ``2c`` class updates.

    Attributes:
        matrix (torch.Tensor): The dense matrix ``A`` (for cycle residuals).
        classes (tuple[ColorClass, ...]): The colour classes, ascending.
    """

    matrix: torch.Tensor
    classes: tuple[ColorClass, ...]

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
        """Apply ``steps`` symmetric multicolour iterations from ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape; not modified.
            steps (int): Number of symmetric iterations.

        Returns:
            torch.Tensor: Updated iterate, same shape as ``x``.
        """
        return multicolor_sweeps(self.classes, rhs, x, steps)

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
        Once per matrix, ``c`` colours, ``z = nnz``, ``V = 8`` bytes: ``W = 0``,
        ``I = O(n^2 + z)`` (the pattern scan and the greedy colouring, an ``O(z)`` host pass),
        ``Q = O(V n^2)`` (the pattern scan, then per class a row gather and two masked row
        copies, ``O(V n^2)`` over all classes), ``D = O(z)`` (the serial colouring pass),
        ``L = O(c)`` and ``S = c + 1``.

        Complexity: ``O(n^2)`` time, ``O(n^2)`` memory (two dense row splits).

        Roofline: integer-bound (``W = 0``, ``I = O(n^2 + z)``); not a flop roofline.

        Work-depth: ``W/D = 0``; the colouring is sequential, the row splits parallel.

    Args:
        A (torch.Tensor): Dense square matrix.

    Returns:
        PreparedMulticolorGaussSeidel: Reusable sweeps over ``A``.
    """
    color = native.greedy_coloring((A != 0).to_sparse_csr()).to(A.device)
    diagonal = torch.diagonal(A)
    frozen = diagonal.abs() <= ZERO_PIVOT_TOL
    pivot = torch.where(frozen, torch.ones_like(diagonal), diagonal)
    zero = torch.zeros((), dtype=A.dtype, device=A.device)
    classes: list[ColorClass] = []
    for c in range(int(color.max()) + 1 if color.numel() else 0):
        rows = torch.nonzero(color == c).squeeze(-1)
        block = A[rows]
        classes.append(
            ColorClass(
                rows=rows,
                before=torch.where(color < c, block, zero),
                after=torch.where(color > c, block, zero),
                pivot=pivot[rows],
                frozen=frozen[rows],
            )
        )
    return PreparedMulticolorGaussSeidel(A, tuple(classes))
