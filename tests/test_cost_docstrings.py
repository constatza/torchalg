"""Every symbol whose cost drives a placement or algorithm choice documents it.

The convention puts a ``Cost:`` section before ``Args:`` in the docstring, stating flops,
bytes moved, depth, kernel launches and host synchronisations as formulas; this test keeps
the documented symbols from losing it. Every public preconditioner, smoother and coarsening
of the dense and sparse trees (and the factories that build them) must state the work
``W``, the bytes ``Q``, the depth ``D``, the launch count ``L`` and the host syncs ``S`` of
each phase it has, followed by ``Complexity:``, ``Roofline:`` and ``Work-depth:``
paragraphs. The quantity paragraph states each of the five exactly once, as the phase total;
per-stage values go in a following ``Breakdown:`` paragraph. A ``Setup`` head marks the
matrix-dependent one-off work, an ``Apply`` head a single application (one sweep for a smoother), an ``Iteration`` head for a solver's loop
step, or the whole section for a symbol that only sets up (a coarsening's
``build_transfer``, a hierarchy builder).
"""

from __future__ import annotations

import re

from benchmarks.cost.documented import (
    DOCUMENTED,
    cost_section,
    docstring_of,
    phase_text,
    quantity_text,
)

# A quantity is stated as ``W = ...`` inside a literal, e.g. ``W = 4 nnz(L) k``.
REQUIRED_TOKENS = ("W", "Q", "D", "L", "S")
REQUIRED_LABELS = ("Complexity", "Roofline", "Work-depth")


def _count(symbol: str, text: str) -> int:
    return len(re.findall(rf"``{symbol}\s*=", text))


def _missing_quantities(text: str) -> list[str]:
    """Quantities absent from the paragraphs before the first labelled paragraph."""
    stated = quantity_text(text)
    missing = [s for s in REQUIRED_TOKENS if _count(s, stated) == 0]
    repeated = [f"{s} x{_count(s, stated)}" for s in REQUIRED_TOKENS if _count(s, stated) > 1]
    labels = [
        f"{label}:"
        for label in REQUIRED_LABELS
        if re.search(rf"^\s*{label}:", text, re.MULTILINE) is None
    ]
    return missing + labels + [f"repeated {r} (stage values go in Breakdown:)" for r in repeated]


def test_docstring_has_cost_section() -> None:
    offenders = [
        f"{entry.module}.{entry.qualname} lacks a Cost: section"
        for entry in DOCUMENTED
        if "Cost:" not in docstring_of(entry.module, entry.qualname)
    ]
    assert not offenders, "\n".join(offenders)


def test_cost_section_states_every_quantity_and_label() -> None:
    offenders: list[str] = []
    for entry in DOCUMENTED:
        symbol = f"{entry.module}.{entry.qualname}"
        section = cost_section(docstring_of(entry.module, entry.qualname))
        if not section:
            offenders.append(f"{symbol} lacks a Cost: section")
            continue
        texts = {phase: phase_text(section, phase) for phase in entry.phases} or {"Cost": section}
        for phase, text in texts.items():
            if not text:
                offenders.append(f"{symbol}: Cost: has no {phase} paragraph")
                continue
            missing = _missing_quantities(text)
            if missing:
                offenders.append(f"{symbol}: {phase} cost lacks {missing}")
    assert not offenders, "\n".join(offenders)
