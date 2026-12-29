"""What a set-up multigrid hierarchy looks like: per-level sizes and the complexities.

``HierarchyFacts`` is the immutable record a caller reads instead of the prepared levels
themselves: rows and stored entries of every level matrix, finest first, and why the
coarsening ended on the last of them (``stop``). The operator and
grid complexities are derived from them on every read, never stored, so they cannot
disagree with the levels they summarize.

A level's ``nnz`` counts the entries a level product touches: the stored entries of a
sparse CSR matrix (explicit zeros included, as PyAMG's ``A.nnz``), and every entry of a
dense one, whose matvec reads all ``rows * cols`` of them whatever their values.

Every level of a hierarchy checks its matrix through ``level_facts`` when it is built, so a
hierarchy that exists has facts: reading them from a set-up preconditioner cannot fail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .depth import CoarseningStop
    from .hierarchy import PreparedLevels


class DegenerateLevelError(ValueError):
    """A level matrix has no row or touches no entry, so there is nothing to solve on it.

    A sparse level with fewer entries than rows is not refused: adaptive smoothed
    aggregation gives an aggregate one coarse row per candidate, and the candidates beyond
    the aggregate's local rank leave rows without an entry, whose restricted residual is
    zero and which the pseudo-inverse coarse solve leaves at zero.

    Attributes:
        rows (int): Rows of the level matrix.
        nnz (int): Entries a product with it touches.
    """

    def __init__(self, rows: int, nnz: int) -> None:
        """Record the two counts.

        Args:
            rows (int): Rows of the level matrix.
            nnz (int): Entries a product with it touches.
        """
        self.rows = rows
        self.nnz = nnz
        super().__init__(
            f"a level matrix has at least 1 row and 1 entry, got {rows} rows and {nnz} entries"
        )


@dataclass(frozen=True, slots=True)
class LevelFacts:
    """Size of one level matrix.

    Attributes:
        rows (int): Rows of the level matrix.
        nnz (int): Entries a product with it touches: stored entries when sparse CSR,
            ``rows * cols`` when dense.

    Raises:
        DegenerateLevelError: If ``rows`` or ``nnz`` is below 1.
    """

    rows: int
    nnz: int

    def __post_init__(self) -> None:
        """Validate both counts once."""
        if self.rows < 1 or self.nnz < 1:
            raise DegenerateLevelError(self.rows, self.nnz)


@dataclass(frozen=True, slots=True)
class HierarchyFacts:
    """Sizes of every level of a set-up hierarchy, finest first.

    Attributes:
        levels (tuple[LevelFacts, ...]): One entry per level, the finest at index 0 and
            the coarsest (the dense direct solve) last.
        stop (CoarseningStop): Why coarsening ended on the coarsest level. Anything but
            ``SIZE_LIMIT`` under a ``CoarseSizeLimit`` means the coarsest level, whose
            direct solve costs ``O(rows^3)``, may be far above ``max_coarse``.

    Raises:
        ValueError: If ``levels`` is empty.
    """

    levels: tuple[LevelFacts, ...]
    stop: CoarseningStop

    def __post_init__(self) -> None:
        """Require the finest level once; both complexities divide by it."""
        if not self.levels:
            raise ValueError("a hierarchy has at least its finest level")

    @property
    def operator_complexity(self) -> float:
        """Entries of all level matrices over those of the finest, ``sum_l nnz_l / nnz_0``.

        Returns:
            float: At least 1; the cost of one smoothing sweep over the whole hierarchy in
                units of a sweep on the finest level.
        """
        return sum(level.nnz for level in self.levels) / self.levels[0].nnz

    @property
    def grid_complexity(self) -> float:
        """Rows of all levels over those of the finest, ``sum_l rows_l / rows_0``.

        Returns:
            float: At least 1; the vector storage of a cycle in units of one fine vector.
        """
        return sum(level.rows for level in self.levels) / self.levels[0].rows


def level_facts(matrix: torch.Tensor) -> LevelFacts:
    """Rows and touched entries of one level matrix, sparse CSR or dense.

    Reads shapes and index sizes only, no matrix value.

    Args:
        matrix (torch.Tensor): A level matrix.

    Returns:
        LevelFacts: Its rows and entries.

    Raises:
        DegenerateLevelError: If the matrix has no row or no entry.
    """
    rows, cols = matrix.shape
    nnz = matrix.values().numel() if matrix.layout == torch.sparse_csr else rows * cols
    return LevelFacts(rows=rows, nnz=nnz)


def hierarchy_facts(levels: PreparedLevels) -> HierarchyFacts:
    """The facts of prepared levels, read from the level matrices' shapes and index sizes.

    No matrix value is read and nothing is copied or synchronized, so it is safe inside a
    timed region. It does not raise: every level was checked when its hierarchy was built.

    Args:
        levels (PreparedLevels): The prepared levels of a set-up hierarchy.

    Returns:
        HierarchyFacts: Rows and entries per level, finest first, and the stop reason.
    """
    return HierarchyFacts(tuple(level_facts(level.matrix) for level in levels.levels), levels.stop)
