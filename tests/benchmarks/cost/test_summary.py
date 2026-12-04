"""``benchmarks.cost.summary`` parses Cost sections into rows and renders table rows."""

from __future__ import annotations

from benchmarks.cost.documented import APPLY_ONLY, SETUP_AND_APPLY, WHOLE_SECTION, Documented, Group
from benchmarks.cost.summary import ABSENT, SourceRef, parse_rows, render_row

SOURCE = SourceRef("src/torchalg/x.py")


def test_phased_block_gives_one_row_per_phase(phased_docstring: str) -> None:
    entry = Documented("m", "Thing", SETUP_AND_APPLY, Group.PRECONDITIONER)
    setup, apply = parse_rows(entry, phased_docstring, SOURCE)
    assert setup.quantities == ("z + 4n", "3Vz", "m", "15", "0")
    assert apply.quantities == ("nk", "3Vnk", "1", "1", "0")
    assert setup.complexity == ABSENT
    assert apply.complexity == "``O(nk)`` apply."
    assert apply.roofline == "apply is memory-bound | 0.04 flop per byte."


def test_whole_section_gives_one_row_with_absent_fields(whole_docstring: str) -> None:
    entry = Documented("m", "Thing", WHOLE_SECTION, Group.KERNEL)
    (row,) = parse_rows(entry, whole_docstring, SOURCE)
    assert row.phase == "whole"
    assert row.quantities == ("2zk", ABSENT, "log n", "3", ABSENT)
    assert row.work_depth == ABSENT


def test_render_row_links_source_and_escapes_pipes(phased_docstring: str) -> None:
    entry = Documented("m", "Thing", APPLY_ONLY, Group.PRECONDITIONER)
    (row,) = parse_rows(entry, phased_docstring, SOURCE)
    line = render_row(row, "../..")
    assert line.startswith("| [`Thing`](../../src/torchalg/x.py) | Apply | nk | 3Vnk | 1 | 1 | 0 |")
    assert "memory-bound \\| 0.04" in line


def test_labels_are_parsed_per_phase(two_phase_docstring: str) -> None:
    entry = Documented("m", "Thing", SETUP_AND_APPLY, Group.PRECONDITIONER)
    setup, apply = parse_rows(entry, two_phase_docstring, SOURCE)
    assert (setup.complexity, setup.roofline, setup.work_depth) == (
        "``O(z)``.",
        "setup is compute-bound.",
        ABSENT,
    )
    assert (apply.complexity, apply.roofline, apply.work_depth) == (
        "``O(nk)``.",
        ABSENT,
        "``W/D = nk``.",
    )


def test_lone_label_before_phases_applies_to_every_phase(shared_label_docstring: str) -> None:
    entry = Documented("m", "Thing", SETUP_AND_APPLY, Group.PRECONDITIONER)
    rows = parse_rows(entry, shared_label_docstring, SOURCE)
    assert [row.roofline for row in rows] == ["memory-bound.", "memory-bound."]
