"""Aggregation and verdicts of the commit-versus-commit gate ``benchmarks.ab``."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from benchmarks.cost.recorder import OpCounts
from benchmarks.harness import time_callable

from benchmarks.ab import (
    Comparison,
    Failed,
    Gate,
    NothingCompared,
    Passed,
    RunFailure,
    Selection,
    Side,
    Suite,
    SuiteNotImportable,
    Timing,
    Tolerance,
    _merge,
    aggregate,
    chunks_measuring,
    compare,
    decide,
    flagged,
    schedule,
    select,
)
from benchmarks.compare import RawMeasurement


@pytest.fixture
def comparison(
    base_runs: list[list[RawMeasurement]],
    head_runs: list[list[RawMeasurement]],
    tolerance: Tolerance,
) -> Comparison:
    return compare(aggregate(base_runs), aggregate(head_runs), tolerance)


@pytest.fixture
def confirmation(
    confirm_base_runs: list[list[RawMeasurement]],
    confirm_head_runs: list[list[RawMeasurement]],
    tolerance: Tolerance,
) -> Comparison:
    return compare(aggregate(confirm_base_runs), aggregate(confirm_head_runs), tolerance)


@pytest.fixture
def no_confirmation() -> Comparison:
    return Comparison(cells={}, only_base=(), only_head=())


def _timing_only(comparison: Comparison, *names: str, cell_key) -> Comparison:
    """``comparison`` restricted to ``names``: cells without result or count changes."""
    keys = {cell_key(name) for name in names}
    cells = {key: cell for key, cell in comparison.cells.items() if key in keys}
    return Comparison(cells=cells, only_base=(), only_head=())


def test_aggregate_takes_the_median_over_rounds(base_runs, cell_key) -> None:
    cell = aggregate(base_runs)[cell_key("amg.setup")]
    assert cell.medians == (1.0, 1.2)
    assert cell.median == pytest.approx(1.1)


def test_aggregate_keeps_only_exactly_compared_results(head_runs, cell_key) -> None:
    assert aggregate(head_runs)[cell_key("ic0.solve")].results == {
        "iterations": 11,
        "converged": 1,
    }


def test_aggregate_parses_counts(base_runs, cell_key) -> None:
    cells = aggregate(base_runs)
    assert cells[cell_key("jacobi.setup")].counts == OpCounts(10, 80, 3, 0)
    assert cells[cell_key("amg.setup")].counts is None


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("amg.setup", Timing.IMPROVED),
        ("amg.solve", Timing.REGRESSED),
        # 5.9 % slower in the median, but the rounds overlap: noise, not a regression.
        ("amg.apply", Timing.NEUTRAL),
        # 5x slower, but both sides run faster than the time floor, where noise dominates.
        ("jacobi.apply", Timing.NEUTRAL),
        # Medians 6.9 % apart and every head round slower, but only 2 % separate the rounds.
        ("amg_gs.solve", Timing.NEUTRAL),
        # Head clears base by 15 %, but base's own rounds differ by 100 %: unresolved.
        ("amg_gs.setup", Timing.NEUTRAL),
        ("ic0.solve", Timing.NEUTRAL),
        ("jacobi.setup", Timing.NEUTRAL),
    ],
)
def test_timing_verdicts(comparison: Comparison, cell_key, name: str, expected: Timing) -> None:
    assert comparison.cells[cell_key(name)].timing is expected


def test_changed_results_are_reported_separately(comparison: Comparison, cell_key) -> None:
    assert [cell.key for cell in comparison.changed] == [cell_key("ic0.solve")]
    assert comparison.cells[cell_key("ic0.solve")].result_changes == {"iterations": (10, 11)}


def test_count_increases_are_reported(comparison: Comparison, cell_key) -> None:
    assert [cell.key for cell in comparison.count_increased] == [cell_key("jacobi.setup")]
    assert comparison.cells[cell_key("jacobi.setup")].count_delta == OpCounts(0, 0, 1, 0)


def test_cells_of_one_side_are_missing(comparison: Comparison, cell_key) -> None:
    assert comparison.only_base == (cell_key("old.setup"),)
    assert comparison.only_head == (cell_key("pod2g.setup"),)


def test_screen_flags_the_improved_and_regressed_cells(comparison: Comparison, cell_key) -> None:
    assert flagged(comparison) == (cell_key("amg.setup"), cell_key("amg.solve"))


def test_confirmation_overrides_the_screen_verdict(
    comparison: Comparison, confirmation: Comparison, cell_key
) -> None:
    gate = Gate(screen=comparison, confirmation=confirmation)
    assert gate.timing(cell_key("amg.setup")) is Timing.IMPROVED
    # The screen's 2x slow-down did not reproduce over the confirmation rounds.
    assert gate.timing(cell_key("amg.solve")) is Timing.NEUTRAL
    assert gate.with_timing(Timing.REGRESSED) == []


def test_unflagged_cells_keep_their_neutral_screen_verdict(
    comparison: Comparison, confirmation: Comparison, cell_key
) -> None:
    gate = Gate(screen=comparison, confirmation=confirmation)
    assert gate.timing(cell_key("amg.apply")) is Timing.NEUTRAL


def test_a_flagged_cell_the_confirmation_lacks_keeps_its_screen_verdict(
    comparison: Comparison, no_confirmation: Comparison, cell_key
) -> None:
    gate = Gate(screen=comparison, confirmation=no_confirmation)
    assert gate.timing(cell_key("amg.solve")) is Timing.REGRESSED


def test_an_unconfirmed_regression_passes_the_gate(
    comparison: Comparison, confirmation: Comparison, cell_key
) -> None:
    screen = _timing_only(comparison, "amg.setup", "amg.solve", cell_key=cell_key)
    assert decide(Gate(screen=screen, confirmation=confirmation), ()) == Passed(cells=2)


def test_a_confirmed_regression_fails_the_gate(
    comparison: Comparison, no_confirmation: Comparison, cell_key
) -> None:
    screen = _timing_only(comparison, "amg.solve", cell_key=cell_key)
    assert decide(Gate(screen=screen, confirmation=no_confirmation), ()) == Failed(
        regressed=(cell_key("amg.solve"),), changed=(), count_increased=(), head_failures=()
    )


def test_gate_fails_on_result_change_or_count_increase_whatever_the_timing(
    comparison: Comparison, confirmation: Comparison, cell_key
) -> None:
    assert decide(Gate(screen=comparison, confirmation=confirmation), ()) == Failed(
        regressed=(),
        changed=(cell_key("ic0.solve"),),
        count_increased=(cell_key("jacobi.setup"),),
        head_failures=(),
    )


def test_identical_sides_pass(base_runs, tolerance: Tolerance, no_confirmation) -> None:
    cells = aggregate(base_runs)
    same = compare(cells, cells, tolerance)
    gate = Gate(screen=same, confirmation=no_confirmation)
    assert decide(gate, ()) == Passed(cells=len(cells))
    assert flagged(same) == ()


def test_only_a_failed_head_run_fails_the_gate(
    base_runs, tolerance: Tolerance, no_confirmation, failed_runs: dict[Side, RunFailure]
) -> None:
    cells = aggregate(base_runs)
    gate = Gate(screen=compare(cells, cells, tolerance), confirmation=no_confirmation)
    assert decide(gate, failed_runs.values()) == Failed(
        regressed=(), changed=(), count_increased=(), head_failures=(failed_runs[Side.HEAD],)
    )


def test_a_run_without_a_shared_cell_does_not_pass(
    head_runs, tolerance: Tolerance, no_confirmation
) -> None:
    head = aggregate(head_runs)
    gate = Gate(screen=compare({}, head, tolerance), confirmation=no_confirmation)
    assert decide(gate, ()) == NothingCompared(only_base=(), only_head=tuple(sorted(head)))


def test_a_side_that_cannot_import_the_suite_is_named_with_its_error(toy_suite: Suite) -> None:
    assert select(toy_suite) == SuiteNotImportable(
        side=Side.BASE,
        ref=toy_suite.refs[Side.BASE],
        error="ModuleNotFoundError: No module named 'toylib.depth'",
    )


def test_the_head_selection_is_used_when_both_sides_import_it(
    toy_suite: Suite, toy_depth_on_base: None
) -> None:
    assert select(toy_suite) == Selection(nodes=("benchmarks/bench_toy.py::test_toy",))


def test_chunks_measuring_maps_keys_to_the_chunks_that_recorded_them(
    base_runs: list[list[RawMeasurement]], cell_key
) -> None:
    first, second = base_runs[0][:3], base_runs[0][3:]
    chunk_runs = {0: first, 1: second}
    keys = (cell_key("amg.solve"), cell_key("jacobi.apply"), cell_key("amg.setup"))
    assert chunks_measuring(keys, chunk_runs) == [0, 1]
    assert chunks_measuring((), chunk_runs) == []


def test_phase_speedups_are_geometric_means(comparison: Comparison) -> None:
    assert comparison.phase_speedups() == pytest.approx(
        {
            "setup": (2.0 * 1.0 * 0.45 / 0.255) ** (1 / 3),
            "solve": (0.1 / 0.205 * 1.0 * 0.101 / 0.108) ** (1 / 3),
            "apply": math.sqrt(0.011 / 0.01165 * 0.2),
        }
    )


def test_schedule_runs_each_chunk_abba_before_the_next() -> None:
    assert schedule(chunks=2, rounds=3) == [
        (0, 0, Side.BASE),
        (0, 0, Side.HEAD),
        (0, 1, Side.HEAD),
        (0, 1, Side.BASE),
        (0, 2, Side.BASE),
        (0, 2, Side.HEAD),
        (1, 0, Side.BASE),
        (1, 0, Side.HEAD),
        (1, 1, Side.HEAD),
        (1, 1, Side.BASE),
        (1, 2, Side.BASE),
        (1, 2, Side.HEAD),
    ]


@pytest.fixture
def chunk_files(tmp_path: Path) -> list[Path]:
    paths = []
    for index in range(2):
        path = tmp_path / f"head-r0-c{index:04d}.json"
        path.write_text(json.dumps({"environment": {"chunk": index}, "measurements": []}))
        paths.append(path)
    return paths


def test_merge_keeps_every_chunk_environment(chunk_files: list[Path], tmp_path: Path) -> None:
    merged = tmp_path / "head-r0.json"
    _merge(chunk_files, merged)
    environments = json.loads(merged.read_text())["environments"]
    assert [env["chunk"] for env in environments] == [0, 1]


def test_timing_refuses_debug_build(monkeypatch: pytest.MonkeyPatch) -> None:
    from torchalg import _rust

    monkeypatch.setattr(_rust, "build_profile", lambda: "debug")
    with pytest.raises(RuntimeError):
        time_callable(lambda: None, device=torch.device("cpu"))
