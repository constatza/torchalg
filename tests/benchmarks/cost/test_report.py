"""``benchmarks.cost.report``: case parsing, per-phase counts and the printed table."""

from __future__ import annotations

from dataclasses import replace

import pytest
from benchmarks.algorithms.registry import REGISTRY, PreconditionerSpec, Tree
from benchmarks.cost.recorder import OpCounts
from benchmarks.cost.report import (
    Phase,
    Row,
    format_table,
    make_problem,
    parse_case,
    phase_counts,
    report_rows,
)

from torchalg import _native_pcg

F64 = 8


@pytest.fixture
def jacobi_csr() -> PreconditionerSpec:
    return next(spec for spec in REGISTRY if spec.name == "jacobi" and spec.tree is Tree.CSR)


def test_parse_case_round_trips_the_id(report_case_id: str) -> None:
    assert parse_case(report_case_id).id == report_case_id


@pytest.mark.parametrize("text", ["lap2d-n17", "cube-n16", "lap2d16"])
def test_parse_case_rejects_ids_no_case_has(text: str) -> None:
    with pytest.raises(ValueError):
        parse_case(text)


@pytest.fixture
def torch_pcg_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the torch PCG loop: the native loop dispatches no torch op to count."""
    monkeypatch.setattr(_native_pcg, "NATIVE_PCG_BY_DEVICE", {})


@pytest.mark.usefixtures("torch_pcg_loop")
def test_jacobi_apply_is_one_scaled_copy(jacobi_csr: PreconditionerSpec, report_case_id) -> None:
    case = parse_case(report_case_id)
    counts = phase_counts(jacobi_csr, make_problem(jacobi_csr, case))
    # z = r * d^-1: one multiply per row, two vectors read and one written.
    assert counts[Phase.APPLY] == OpCounts(
        flops=case.n, bytes=3 * case.n * F64, launches=1, syncs=0
    )
    iteration = counts[Phase.PCG_ITERATION]
    # One PCG step contains the apply, the matvec and one convergence read.
    assert iteration.flops > counts[Phase.APPLY].flops + 2 * case.nnz
    assert iteration.syncs == 1


def test_report_rows_cover_every_phase_and_skip_capped_specs(
    jacobi_csr: PreconditionerSpec, report_case_id: str
) -> None:
    capped = replace(jacobi_csr, name="capped", max_n=1)
    rows = report_rows([parse_case(report_case_id)], [jacobi_csr, capped])
    assert [(row.spec, row.phase) for row in rows] == [(jacobi_csr.id, phase) for phase in Phase]


def test_format_table_prints_one_line_per_row() -> None:
    rows = [Row("jacobi-csr", "lap2d-n16", Phase.APPLY, OpCounts(16, 384, 1, 0))]
    assert (
        format_table(rows).splitlines()[-1]
        == "| lap2d-n16 | jacobi-csr | apply | 16 | 384 | 1 | 0 |"
    )
