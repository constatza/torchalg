"""What a set-up multigrid hierarchy looks like: per-level sizes and the complexities.

``HierarchyFacts`` is the immutable record a caller reads instead of the prepared levels
themselves: rows and stored entries of every level matrix, finest first, and why the
coarsening ended on the last of them (``stop``). The operator and
grid complexities are derived from them on every read, never stored, so they cannot
disagree with the levels they summarize.

A level's ``nnz`` counts the entries a level product touches: the stored entries of a
sparse CSR matrix (explicit zeros included, as PyAMG's ``A.nnz``), and every entry of a
dense one, whose matvec reads all ``rows * cols`` of them whatever their values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .depth import CoarseningStop
    from .hierarchy import PreparedLevels


@dataclass(frozen=True, slots=True)
class LevelFacts:
    """Size of one level matrix.

    Attributes:
        rows (int): Rows of the level matrix.
        nnz (int): Entries a product with it touches: stored entries when sparse CSR,
            ``rows * cols`` when dense.

    Raises:
        ValueError: If ``rows`` is below 1 or ``nnz`` is below ``rows`` (a level matrix
            is nonsingular, so every row stores an entry).
    """

    rows: int
    nnz: int

    def __post_init__(self) -> None:
        """Validate both counts once."""
        if self.rows < 1:
            raise ValueError(f"a level has at least 1 row, got {self.rows}")
        if self.nnz < self.rows:
            raise ValueError(
                f"a level of {self.rows} rows stores at least {self.rows} entries, got {self.nnz}"
            )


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


def _level_facts(matrix: torch.Tensor) -> LevelFacts:
    """Rows and touched entries of one level matrix, sparse CSR or dense."""
    rows, cols = matrix.shape
    nnz = matrix.values().numel() if matrix.layout == torch.sparse_csr else rows * cols
    return LevelFacts(rows=rows, nnz=nnz)


def hierarchy_facts(levels: PreparedLevels) -> HierarchyFacts:
    """The facts of prepared levels, read from the level matrices' shapes and index sizes.

    No matrix value is read and nothing is copied or synchronized, so it is safe inside a
    timed region.

    Args:
        levels (PreparedLevels): The prepared levels of a set-up hierarchy.

    Returns:
        HierarchyFacts: Rows and entries per level, finest first, and the stop reason.
    """
    return HierarchyFacts(tuple(_level_facts(level.matrix) for level in levels.levels), levels.stop)
