"""Exact operation-count deltas, as ``benchmarks.compare`` reports them."""

from __future__ import annotations

from pathlib import Path

from benchmarks.cost.recorder import OpCounts

from benchmarks.compare import count_deltas, format_count_delta, load_measurements


def test_count_deltas_cover_cells_counted_in_both_files(
    counted_before: Path, counted_after: Path, counted_setup_key: str, counted_solve_key: str
) -> None:
    deltas = count_deltas(load_measurements(counted_before), load_measurements(counted_after))
    assert deltas == {
        counted_setup_key: (OpCounts(100, 800, 10, 2), OpCounts(100, 640, 7, 0)),
        counted_solve_key: (OpCounts(50, 400, 5, 1), OpCounts(50, 400, 5, 1)),
    }


def test_format_count_delta_lists_only_changed_counts() -> None:
    assert (
        format_count_delta(OpCounts(100, 800, 10, 2), OpCounts(100, 640, 7, 0))
        == "bytes 800->640 (-160)  launches 10->7 (-3)  syncs 2->0 (-2)"
    )


def test_format_count_delta_of_identical_counts_is_empty() -> None:
    assert format_count_delta(OpCounts(1, 2, 3, 4), OpCounts(1, 2, 3, 4)) == ""
