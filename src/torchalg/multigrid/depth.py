"""How deep a multigrid hierarchy is built: the closed set of depth rules.

A hierarchy's depth is either prescribed (``LevelCount``: a two-grid method, a transfer
whose coarse dimension is fixed by construction, a level-by-level comparison against a
reference) or follows from the problem size (``CoarseSizeLimit``: coarsen until the
coarsest matrix is small enough for its dense direct solve). A fixed count makes the
coarsest solve grow as ``O(c^3)`` with the fine dimension, so every size-dependent setup
(smoothed aggregation, the learned local prolongator, adaptive SA) takes a
``CoarseSizeLimit``.

``coarsens_further``, ``is_stalled`` and ``ends_without_coarse_node`` are the only questions
a coarsening loop asks, and every loop records which of them ended it as a
``CoarseningStop``: a size limit names the intended coarsest size, not the realized one, so
a hierarchy that ended for another reason has a dense coarsest solve above the limit.
The limit counts rows of the level matrix, never nodes or aggregates, so one limit means
the same dense coarsest solve for every method.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

DEFAULT_MAX_COARSE = 10
"""Coarsest-level row bound of ``CoarseSizeLimit()`` (PyAMG's ``max_coarse`` default)."""

DEFAULT_MAX_LEVELS = 10
"""Level cap of ``CoarseSizeLimit()`` (PyAMG's ``max_levels`` default)."""

_MIN_LEVELS_WITH_COARSE_GRID = 2


@dataclass(frozen=True, slots=True)
class LevelCount:
    """Exactly ``levels`` levels, whatever the coarsest dimension turns out to be.

    Attributes:
        levels (int): Total number of levels including the finest; 1 is a direct solve.

    Raises:
        ValueError: If ``levels`` is below 1.
    """

    levels: int

    def __post_init__(self) -> None:
        """Validate the count once."""
        if self.levels < 1:
            raise ValueError(f"levels must be at least 1, got {self.levels}")

    def __str__(self) -> str:
        """Structural summary.

        Returns:
            str: ``"n_levels=<levels>"``.
        """
        return f"n_levels={self.levels}"


@dataclass(frozen=True, slots=True)
class CoarseSizeLimit:
    """Coarsen until the coarsest matrix has at most ``max_coarse`` rows.

    ``max_levels`` is a safety cap, not the intended stop: a hierarchy that reaches it has a
    coarsest level above ``max_coarse``. A level that is not smaller than the one it was
    built from (in nodes, for an aggregation) is dropped and ends the hierarchy
    (``is_stalled``).

    Attributes:
        max_coarse (int): Largest accepted row count of the coarsest matrix (rows, so a
            level with several dofs per node counts each of them).
        max_levels (int): Largest total number of levels including the finest.

    Raises:
        ValueError: If ``max_coarse`` is below 1 or ``max_levels`` below 2.
    """

    max_coarse: int = DEFAULT_MAX_COARSE
    max_levels: int = DEFAULT_MAX_LEVELS

    def __post_init__(self) -> None:
        """Validate both bounds once."""
        if self.max_coarse < 1:
            raise ValueError(f"max_coarse must be at least 1 row, got {self.max_coarse}")
        if self.max_levels < _MIN_LEVELS_WITH_COARSE_GRID:
            raise ValueError(
                f"max_levels must be at least {_MIN_LEVELS_WITH_COARSE_GRID}, got {self.max_levels}"
            )

    def __str__(self) -> str:
        """Structural summary.

        Returns:
            str: ``"max_coarse=<rows>, max_levels=<levels>"``.
        """
        return f"max_coarse={self.max_coarse}, max_levels={self.max_levels}"


type HierarchyDepth = LevelCount | CoarseSizeLimit
"""The closed set of depth rules; a coarsening loop handles both through the two functions below."""

TWO_GRID = LevelCount(2)
"""One fine and one coarse level."""

DEFAULT_COARSE_LIMIT = CoarseSizeLimit()
"""``DEFAULT_MAX_COARSE`` rows, ``DEFAULT_MAX_LEVELS`` levels: the presets' default depth."""


class CoarseningStop(StrEnum):
    """Why a hierarchy has no level below its coarsest one.

    Only ``SIZE_LIMIT`` and ``LEVEL_COUNT`` are the stop the depth rule asked for. After
    any other one a ``CoarseSizeLimit`` hierarchy's coarsest matrix may be far above
    ``max_coarse``, and its dense direct solve costs ``O(c^3)`` in that realized size.
    """

    SIZE_LIMIT = "size_limit"
    """The coarsest matrix has at most ``max_coarse`` rows."""
    LEVEL_CAP = "level_cap"
    """``max_levels`` levels were built and the coarsest is still above ``max_coarse``."""
    STALLED = "stalled"
    """The next coarse level was empty or no smaller than its fine level and was dropped."""
    NO_STRONG_CONNECTION = "no_strong_connection"
    """The coarsest level has no strong connection, so no aggregate forms on it."""
    LEVEL_COUNT = "level_count"
    """A ``LevelCount`` prescribed this many levels."""


def coarsens_further(depth: HierarchyDepth, levels: int, rows: int) -> bool:
    """Whether a hierarchy of ``levels`` levels whose coarsest has ``rows`` rows gets another.

    Args:
        depth (HierarchyDepth): The depth rule.
        levels (int): Levels built so far, the finest included.
        rows (int): Rows of the current coarsest matrix.

    Returns:
        bool: ``True`` when the rule asks for one more coarse level.
    """
    match depth:
        case LevelCount(levels=count):
            return levels < count
        case CoarseSizeLimit(max_coarse=max_coarse, max_levels=max_levels):
            return levels < max_levels and rows > max_coarse
        case _:
            assert_never(depth)


def depth_met(depth: HierarchyDepth, levels: int, rows: int) -> CoarseningStop:
    """Why ``depth`` asks for no level below the current coarsest one.

    The answer for a hierarchy ``coarsens_further`` is ``False`` for. A level cap that is
    reached on a level within the row limit is a ``SIZE_LIMIT``: the limit was met.

    Args:
        depth (HierarchyDepth): The depth rule.
        levels (int): Levels built, the finest included.
        rows (int): Rows of the coarsest matrix.

    Returns:
        CoarseningStop: ``LEVEL_COUNT``, ``SIZE_LIMIT`` or ``LEVEL_CAP``.
    """
    match depth:
        case LevelCount():
            return CoarseningStop.LEVEL_COUNT
        case CoarseSizeLimit(max_coarse=max_coarse):
            return CoarseningStop.SIZE_LIMIT if rows <= max_coarse else CoarseningStop.LEVEL_CAP
        case _:
            assert_never(depth)


def ends_without_coarse_node(depth: HierarchyDepth, levels: int) -> bool:
    """Whether a level that no aggregate can be formed on ends the hierarchy quietly.

    Under a ``CoarseSizeLimit`` a coarse level without a strong connection is the coarsest
    one there can be, so the hierarchy ends on it, above the limit. The finest matrix is
    not excused (nothing was coarsened: the method would be a direct solve of the whole
    system), nor is a ``LevelCount``, which asked for that level.

    Args:
        depth (HierarchyDepth): The depth rule.
        levels (int): Levels built so far, the finest included.

    Returns:
        bool: ``True`` when the failed coarsening is the end of the hierarchy, ``False``
            when it is an error.
    """
    match depth:
        case LevelCount():
            return False
        case CoarseSizeLimit():
            return levels > 1
        case _:
            assert_never(depth)


def is_stalled(depth: HierarchyDepth, fine_size: int, coarse_size: int) -> bool:
    """Whether a newly built coarse level must be dropped and the hierarchy ended.

    Under a ``CoarseSizeLimit`` a level that is not smaller than its fine level brings the
    limit no closer and would only repeat up to the level cap, each repeat a full cycle
    level of the same size. A ``LevelCount`` is kept exactly, so it never stalls.

    The two sizes are in the coarsening's own unit of progress: nodes for an aggregation
    (its first level may legitimately have more rows than the fine one, several candidates
    per aggregate against one dof per node, while every later level shrinks with the node
    count), rows for a strategy that knows no nodes.

    Args:
        depth (HierarchyDepth): The depth rule.
        fine_size (int): Size of the level that was coarsened.
        coarse_size (int): Size of the level built from it, in the same unit.

    Returns:
        bool: ``True`` when the coarse level is to be discarded.
    """
    match depth:
        case LevelCount():
            return False
        case CoarseSizeLimit():
            return coarse_size >= fine_size
        case _:
            assert_never(depth)
