"""Depth rules for tests that need a known level count from a size-driven preset."""

from __future__ import annotations

from typing import Any

from torchalg.multigrid.depth import DEFAULT_MAX_COARSE, DEFAULT_MAX_LEVELS, CoarseSizeLimit


def capped_at(levels: int) -> CoarseSizeLimit:
    """A limit no test matrix reaches before ``levels`` levels, so the cap decides the depth.

    Smoothed-aggregation presets take only a ``CoarseSizeLimit``; a test that compares level
    by level, or needs a hierarchy of a given depth, asks for one row and lets ``max_levels``
    stop the coarsening.
    """
    return CoarseSizeLimit(max_coarse=1, max_levels=levels)


def from_pyamg_adaptive(options: dict[str, Any]) -> dict[str, Any]:
    """PyAMG ``adaptive_sa_solver`` options as ``adaptive_sa_hierarchy`` takes them.

    PyAMG's ``max_coarse`` counts the nodes of the one-candidate hierarchy; the finished
    coarsest level has ``num_candidates`` rows per node, which is what ``CoarseSizeLimit``
    counts, so the same stop is ``max_coarse * num_candidates`` rows.
    """
    ours = dict(options)
    max_coarse_nodes = ours.pop("max_coarse", DEFAULT_MAX_COARSE)
    ours["depth"] = CoarseSizeLimit(
        max_coarse=max_coarse_nodes * ours.get("num_candidates", 1),
        max_levels=ours.pop("max_levels", DEFAULT_MAX_LEVELS),
    )
    return ours
