"""Multicolour symmetric Gauss-Seidel sweep shared by the dense and sparse trees.

The rows of one greedy colour class (``native.greedy_coloring``) never read each other,
so a class updates at once: a forward sweep visits the classes in ascending colour, the
backward sweep in descending colour. Row ``i`` takes ``((b_i - after_i) - before_i) /
a_ii`` forward and ``((b_i - before_i) - after_i) / a_ii`` backward, ``before_i`` and
``after_i`` its products over the columns of earlier and later colours; a zero pivot
takes ``b_i - after_i`` forward and ``b_i - before_i`` backward. The class split holds
the matrix in the tree's own layout (dense or sparse CSR) and the products are plain
``@``, so one sweep serves both; each tree keeps only its own colouring and split.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class ColorClass:
    """The rows of one colour class and their split of ``A``.

    Attributes:
        rows (torch.Tensor): int64 rows of the class, ascending, shape ``(m,)``.
        before (torch.Tensor): ``(m, n)``, dense or sparse CSR: the rows' entries in
            columns of an earlier colour.
        after (torch.Tensor): ``(m, n)``, same layout: their entries in columns of a
            later colour.
        pivot (torch.Tensor): The rows' diagonal, ``1`` on frozen rows, shape ``(m,)``.
        frozen (torch.Tensor): Boolean mask of the zero-pivot rows, which take their
            target unscaled, shape ``(m,)``.
    """

    rows: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    pivot: torch.Tensor
    frozen: torch.Tensor


def as_column(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """``values`` as a column when ``like`` is a block ``(n, k)``, else unchanged."""
    return values.unsqueeze(-1) if like.ndim == 2 else values


def update_class(
    color: ColorClass,
    first: torch.Tensor,
    fresh: torch.Tensor,
    rhs: torch.Tensor,
    x: torch.Tensor,
    active: torch.Tensor | None,
) -> torch.Tensor:
    """``x`` with the rows of ``color`` updated, the ``first`` product subtracted first.

    Args:
        color (ColorClass): The class to update.
        first (torch.Tensor): The class's product carried from the previous sweep.
        fresh (torch.Tensor): The class's product over the rows this sweep has updated.
        rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
        x (torch.Tensor): Current iterate, same shape.
        active (torch.Tensor | None): Boolean ``(n,)`` mask of the updatable rows, or
            ``None`` when every row updates.

    Returns:
        torch.Tensor: A new iterate; ``x`` is not modified.
    """
    target = rhs[color.rows] - first @ x
    value = torch.where(
        as_column(color.frozen, x), target, (target - fresh @ x) / as_column(color.pivot, x)
    )
    if active is not None:
        value = torch.where(as_column(active[color.rows], x), value, x[color.rows])
    return x.index_copy(0, color.rows, value)


def multicolor_sweeps(
    classes: tuple[ColorClass, ...],
    rhs: torch.Tensor,
    x: torch.Tensor,
    steps: int,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ``steps`` symmetric multicolour iterations from ``x``.

    Cost:
        Symbols: ``C`` colour classes, ``n`` rows, ``z_o`` stored off-diagonal entries (the
        class split holds them in ``before`` and ``after``), ``k`` columns, ``s = steps``,
        ``V = 8`` bytes per ``float64``, ``w`` the index width, ``m`` the longest class row.
        One iteration is a forward and a backward pass over the classes, each class paying
        two products (``first @ x`` and ``fresh @ x``) and a few elementwise kernels, so
        each pass touches every off-diagonal entry once.
        ``W = s (4 z_o + 10 n) k``, ``Q = s (2 z_o (V + w) + O(V n k) + 2 C V n k)``,
        ``D = 2 s C (ceil(log2 m) + 4)`` (the classes are a dependent chain, the rows of one
        class are independent), ``L = 2 s C c_u`` with ``c_u`` about 10 kernels per class
        update (unverified), ``S = 0``. Executed: each class update ``index_copy`` rebuilds
        all of ``x``, an ``O(V n k)`` copy per class, which the algorithmic minimum (an
        in-place write of the class rows) does not pay; this is the ``2 C V n k`` term.

        Complexity: O(s (z_o + C n) k) time, O(n k) workspace.

        Roofline: W/Q is below 0.3 flop per byte (memory-bound), lower still from the
        per-class copies.

        Work-depth: W/D = (4 z_o + 10 n) k / (2 C (ceil(log2 m) + 4)): parallel within a
        class, sequential across the ``C`` classes, so it beats a level-scheduled sweep
        when ``C`` is much smaller than the triangular depth.

    Args:
        classes (tuple[ColorClass, ...]): The colour classes, ascending.
        rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
        x (torch.Tensor): Current iterate, same shape; not modified.
        steps (int): Number of symmetric iterations.
        active (torch.Tensor | None): Boolean ``(n,)`` mask of the updatable rows, or
            ``None`` when every row updates.

    Returns:
        torch.Tensor: Updated iterate, same shape as ``x``.
    """
    if steps == 0:
        return x.clone()
    for _ in range(steps):
        for color in classes:
            x = update_class(color, color.after, color.before, rhs, x, active)
        for color in reversed(classes):
            x = update_class(color, color.before, color.after, rhs, x, active)
    return x
