"""``benchmarks.cost.report``: case parsing, per-phase counts and the printed table."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from benchmarks.algorithms.registry import REGISTRY, PreconditionerSpec, Tree
from benchmarks.cost.recorder import OpCounts
from benchmarks.cost.report import (
    CaseReport,
    KernelRow,
    Phase,
    Row,
    format_kernel_table,
    format_wide_table,
    make_problem,
    parse_case,
    phase_counts,
    render_page,
    report_rows,
    torch_path,
)

from torchalg import _native_pcg
from torchalg.utils.native import predicates

F64 = 8


@pytest.fixture
def jacobi_csr() -> PreconditionerSpec:
    return next(spec for spec in REGISTRY if spec.name == "jacobi" and spec.tree is Tree.CSR)


def test_parse_case_round_trips_the_id(report_case_id: str) -> None:
    assert parse_case(report_case_id).id == report_case_id


@pytest.mark.parametrize("text", ["lap2d-n17"])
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


@pytest.fixture
def wide_rows() -> list[Row]:
    """One spec with all three phases; its apply moves no bytes, so it has no intensity."""
    counts = {
        Phase.SETUP: OpCounts(flops=1000, bytes=2000, launches=3, syncs=4),
        Phase.APPLY: OpCounts(flops=5, bytes=0, launches=1, syncs=0),
        Phase.PCG_ITERATION: OpCounts(flops=1234567, bytes=2469134, launches=9, syncs=1),
    }
    return [Row(spec="toy.csr", case="c", phase=phase, counts=c) for phase, c in counts.items()]


@pytest.fixture
def kernel_fixture_rows() -> list[KernelRow]:
    return [KernelRow("dot", OpCounts(flops=2048, bytes=16392, launches=1, syncs=0))]


def test_wide_table_is_one_line_per_spec_with_intensities(wide_rows: list[Row]) -> None:
    header, rule, line = format_wide_table(wide_rows).splitlines()
    assert header.count("|") == rule.count("|") == line.count("|")
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    thin = "\u202f"
    assert cells == [
        "toy.csr",
        f"1{thin}000", f"2{thin}000", "3", "4", "0.500",
        "5", "0", "1", "\u2014",
        f"1{thin}234{thin}567", f"2{thin}469{thin}134", "9", "0.500",
    ]  # fmt: skip


def test_kernel_table_has_w_q_l_s_and_ratio(kernel_fixture_rows: list[KernelRow]) -> None:
    assert format_kernel_table(kernel_fixture_rows).splitlines()[-1] == (
        "| dot | 2\u202f048 | 16\u202f392 | 1 | 0 | 0.125 |"
    )


def test_page_carries_title_stamp_and_every_case(
    wide_rows: list[Row], kernel_fixture_rows: list[KernelRow]
) -> None:
    reports = [CaseReport("c", kernel_fixture_rows, wide_rows)]
    page = render_page(reports, "abc1234")
    assert page.startswith("# Measured cost (recorder counts)\n")
    assert "`abc1234`" in page
    assert "## `c`" in page


def test_torch_path_refuses_native_and_restores_every_binding(
    vector: torch.Tensor,
) -> None:
    original = predicates.eligible
    with torch_path():
        assert predicates.eligible(vector) is False
        assert predicates.host_operand(vector) is False
    assert predicates.eligible is original
    assert predicates.eligible(vector) is True
