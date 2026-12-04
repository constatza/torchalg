"""Render the ``Cost:`` docstring sections as summary pages under ``docs/implementations``.

Run ``python -m benchmarks.cost.summary --write`` to regenerate the pages, or ``--check`` to
fail (exit 1, unified diff) when they are stale. Parsing and rendering are pure; only
``main`` touches the filesystem and imports the documented symbols.
"""

from __future__ import annotations

import argparse
import difflib
import inspect
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from benchmarks.cost.documented import (
    DOCUMENTED,
    PHASE_START,
    Documented,
    Group,
    cost_section,
    docstring_of,
    phase_text,
    quantity_text,
    resolve,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs" / "implementations"
ABSENT = "—"
WHOLE_PHASE = "whole"
QUANTITIES = ("W", "Q", "D", "L", "S")
LABELS = ("Complexity", "Roofline", "Work-depth")
# A quantity is written ``W = 2zk`` (single or double backticks) inside the paragraph.
_QUANTITY = r"`{{1,2}}\s*{symbol}\s*=\s*([^`]+?)\s*`{{1,2}}"
_LABEL = re.compile(r"^\s*(Complexity|Roofline|Work-depth):")

PAGES: dict[str, tuple[Group, ...]] = {
    "cost-kernels.md": (Group.KERNEL, Group.SMOOTHER, Group.COARSENING, Group.COARSE_SOLVE),
    "cost-preconditioners.md": (Group.PRECONDITIONER, Group.SOLVER),
}
_TITLES = {
    "cost-kernels.md": "Cost of kernels, smoothers, coarsenings and coarse solves",
    "cost-preconditioners.md": "Cost of preconditioners and solvers",
}
_COLUMNS = ("symbol", "phase", *QUANTITIES, "complexity", "roofline", "work-depth")


@dataclass(slots=True, frozen=True)
class SourceRef:
    """Location of a symbol's definition, relative to the repository root."""

    path: str


@dataclass(slots=True, frozen=True)
class CostRow:
    """One table row: a symbol's cost in one phase."""

    qualname: str
    source: SourceRef
    phase: str
    quantities: tuple[str, ...]
    complexity: str
    roofline: str
    work_depth: str


def _squash(text: str) -> str:
    return " ".join(text.split())


def parse_quantities(text: str) -> tuple[str, ...]:
    """Return the ``W``, ``Q``, ``D``, ``L``, ``S`` expressions in ``text`` (``—`` if absent)."""
    found: list[str] = []
    for symbol in QUANTITIES:
        match = re.search(_QUANTITY.format(symbol=symbol), text)
        found.append(_squash(match.group(1)) if match else ABSENT)
    return tuple(found)


def parse_label(section: str, label: str) -> str:
    """Return the text of a ``label:`` paragraph of the Cost section, or ``—``."""
    collected: list[str] = []
    inside = False
    for line in section.splitlines():
        if inside and (_LABEL.match(line) or PHASE_START.match(line)):
            break
        if line.strip().startswith(f"{label}:"):
            inside = True
            line = line.strip()[len(label) + 1 :]
        elif not inside or not line.strip():
            if inside:
                break
            continue
        collected.append(line)
    return _squash(" ".join(collected)) or ABSENT


def parse_rows(entry: Documented, docstring: str, source: SourceRef) -> list[CostRow]:
    """Parse the Cost section of ``docstring`` into one row per phase of ``entry``."""
    section = cost_section(docstring)
    preamble = _preamble(section)
    phases = entry.phases or (WHOLE_PHASE,)
    rows: list[CostRow] = []
    for phase in phases:
        whole = phase == WHOLE_PHASE
        text = section if whole else phase_text(section, phase)
        complexity, roofline, work_depth = (
            _label_of(text, None if whole else preamble, label) for label in LABELS
        )
        rows.append(
            CostRow(
                qualname=entry.qualname,
                source=source,
                phase=phase,
                quantities=parse_quantities(quantity_text(text)),
                complexity=complexity,
                roofline=roofline,
                work_depth=work_depth,
            )
        )
    return rows


def _preamble(section: str) -> str:
    """Return the lines of ``section`` before its first Setup/Apply paragraph."""
    lines: list[str] = []
    for line in section.splitlines():
        if PHASE_START.match(line):
            break
        lines.append(line)
    return "\n".join(lines)


def _label_of(text: str, preamble: str | None, label: str) -> str:
    """Return ``label`` from ``text``, else the lone shared occurrence in ``preamble``."""
    own = parse_label(text, label)
    if own != ABSENT or preamble is None or preamble.count(f"{label}:") != 1:
        return own
    return parse_label(preamble, label)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def render_row(row: CostRow, relative_to_root: str) -> str:
    """Render ``row`` as a markdown table row; ``relative_to_root`` reaches the repo root."""
    link = f"[`{row.qualname}`]({relative_to_root}/{row.source.path})"
    cells = (link, row.phase, *row.quantities, row.complexity, row.roofline, row.work_depth)
    return "| " + " | ".join(_cell(c) if i else c for i, c in enumerate(cells)) + " |"


def render_page(
    title: str,
    sections: Iterable[tuple[Group, Sequence[CostRow]]],
    relative_to_root: str,
) -> str:
    """Render a summary page: header, then one table per group with at least one row."""
    lines = [
        f"# {title}",
        "",
        (
            "Generated by `python -m benchmarks.cost.summary --write` from the `Cost:` "
            "docstring sections; do not edit."
        ),
        "The symbols `W`, `Q`, `D`, `L`, `S` are defined in [cost-model.md](cost-model.md).",
    ]
    for group, rows in sections:
        if not rows:
            continue
        lines += ["", f"## {group.value}", ""]
        lines.append("| " + " | ".join(_COLUMNS) + " |")
        lines.append("|" + "---|" * len(_COLUMNS))
        lines += [render_row(row, relative_to_root) for row in rows]
    return "\n".join(lines) + "\n"


def render_pages(rows_by_group: dict[Group, list[CostRow]]) -> dict[str, str]:
    """Render every page, keyed by file name."""
    relative_to_root = str(Path("../..")).replace("\\", "/")
    return {
        name: render_page(
            _TITLES[name], [(g, rows_by_group.get(g, [])) for g in groups], relative_to_root
        )
        for name, groups in PAGES.items()
    }


def source_ref_of(entry: Documented) -> SourceRef:
    """Locate the definition of the symbol of ``entry`` (imports it)."""
    symbol = inspect.unwrap(resolve(entry.module, entry.qualname))
    path = Path(inspect.getsourcefile(symbol) or "").resolve()
    # No line anchor: it would make `--check` fail on every unrelated edit above the symbol.
    return SourceRef(path.relative_to(REPO_ROOT).as_posix())


def collect_rows() -> dict[Group, list[CostRow]]:
    """Import every registered symbol and parse its rows, in registry order."""
    rows: dict[Group, list[CostRow]] = {}
    for entry in DOCUMENTED:
        rows.setdefault(entry.group, []).extend(
            parse_rows(entry, docstring_of(entry.module, entry.qualname), source_ref_of(entry))
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Write or check the summary pages."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="regenerate the pages")
    mode.add_argument("--check", action="store_true", help="fail when the pages are stale")
    args = parser.parse_args(argv)
    pages = render_pages(collect_rows())
    if args.write:
        for name, text in pages.items():
            (DOCS_DIR / name).write_text(text, encoding="utf-8")
        return 0
    stale = False
    for name, text in pages.items():
        path = DOCS_DIR / name
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if current != text:
            stale = True
            sys.stdout.writelines(
                difflib.unified_diff(
                    current.splitlines(keepends=True),
                    text.splitlines(keepends=True),
                    f"a/{name}",
                    f"b/{name}",
                )
            )
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
