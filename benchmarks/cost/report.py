"""Exact cost of every registered preconditioner: ``python -m benchmarks.cost.report``.

For each :data:`benchmarks.algorithms.registry.REGISTRY` spec (dense and CSR trees) on each
requested seeded case of :mod:`benchmarks.cases`, prints the recorder's W (flops), Q
(bytes), L (launches) and S (host syncs, accelerator convention) of three phases:

- ``setup``: ``spec.fresh(problem).setup(operand)``, what the ``setup`` benchmark times.
- ``apply``: one steady-state ``apply()`` after a first, untimed one.
- ``pcg_iteration``: one PCG iteration with the set-up preconditioner (its apply included),
  the count of ``maxiter = k + 1`` minus that of ``maxiter = k`` with no tolerance, so the
  start-up residual and the final result assembly cancel.

The run is on CPU in float64; the counts depend only on the ops dispatched and the shapes
seen, so they are the same on any machine.

``--markdown`` prints the wide layout (one row per preconditioner, W | Q | L | S and the
arithmetic intensity W/Q per phase) plus the cost of the building-block kernels on the same
case; ``--output PATH`` writes that layout as a full page.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import torch

from benchmarks.algorithms.registry import (
    REGISTRY,
    PreconditionerSpec,
    Problem,
    Tree,
    make_rhs_block,
    pod_snapshots,
)
from benchmarks.cases import MatrixCase, MatrixFamily, box3d_case, lap2d_case
from benchmarks.cost.recorder import OpCounts, count_ops
from torchalg import LoopPolicy, pcg
from torchalg.multigrid.coarse_solve import lu_coarse_solver
from torchalg.preconditioners.base import MatrixSetupPreconditioner
from torchalg.preconditioners.implementations.amg._jacobi_omega import _seeded_draw
from torchalg.sparse.preconditioners.amg._gauss_seidel import SweepProducts, _prepare_torch
from torchalg.sparse.preconditioners.amg._jacobi_omega import scaled_by_inverse_diagonal
from torchalg.sparse.preconditioners.amg.smoothers import JacobiSmoother
from torchalg.utils.native import predicates
from torchalg.utils.numerics import stable_dot_product
from torchalg.utils.spectral import approximate_spectral_radius

DEFAULT_CASES = ("lap2d-n484", "lap2d-n1024")
"""The smallest ladder case and the next square lattice: two sizes of one family separate a
formula's terms, and every dense spec sets up on both in seconds (bootstrap AMG coarsens
small box3d cases to a single level and refuses them)."""

PAGE_CASES = ("lap2d-n1024", "lap2d-n484")
"""Cases of the ``--output`` page: the larger first, as the kernel rows read best there."""

COARSE_SIZE = 24
"""Dimension ``c`` of the dense LU coarse-solve kernel row."""

SPMM_COLUMNS = 8
"""Right-hand sides of the CSR SpMM kernel row."""

JACOBI_OMEGA = 0.7
"""Fixed damping of the Jacobi sweep row, so no spectral estimate enters it."""

KERNEL_SEED = 0
"""Seed of the random operands of the kernel rows."""

AXPY_ALPHA = 0.5
THIN_SPACE = "\u202f"
NO_RATIO = "\u2014"
"""Shown in a W/Q cell when Q = 0: the phase moves no bytes, so no intensity exists."""

PCG_WARM_ITERATIONS = 2
"""Iterations before the measured one, so neither the first step nor its start-up is in it."""

NO_TOLERANCE = 0.0
DTYPE = torch.float64
DEVICE = torch.device("cpu")

_CASE_ID = re.compile(r"^(?P<family>[a-z0-9]+)-n(?P<n>\d+)$")
_CASE_BUILDERS: dict[MatrixFamily, Callable[[int], MatrixCase]] = {
    MatrixFamily.LAP2D: lap2d_case,
    MatrixFamily.BOX3D: box3d_case,
}


class Phase(StrEnum):
    """What one row counts."""

    SETUP = "setup"
    APPLY = "apply"
    PCG_ITERATION = "pcg_iteration"


@dataclass(frozen=True, slots=True)
class Row:
    """The counts of one phase of one spec on one case."""

    spec: str
    case: str
    phase: Phase
    counts: OpCounts


_NATIVE_REFUSALS: dict[str, Callable[..., object]] = {
    "eligible": lambda *_: False,
    "host_operand": lambda *_: False,
    "host_column": lambda *_: False,
    "widenable": lambda *_: False,
    "native_contract": lambda *_, **__: False,
    "csr_fits": lambda *_: False,
    "csr_operand": lambda *_: None,
}
"""Every operand predicate, each refusing: a refusing predicate sends a caller to its torch path."""


@contextmanager
def torch_path() -> Iterator[None]:
    """Run the block with every native-eligibility predicate refusing.

    The recorder sees only torch ops and the native path computes the same W and Q, so the
    counts are taken on the torch path. Callers import the predicates by name, so each
    loaded module's binding is replaced, not just the ``predicates`` attribute; the
    originals return on exit.
    """
    originals = {name: getattr(predicates, name) for name in _NATIVE_REFUSALS}
    patched: list[tuple[object, str, object]] = []
    for module in list(sys.modules.values()):
        for name, original in originals.items():
            if module is not None and getattr(module, name, None) is original:
                patched.append((module, name, original))
    try:
        for module, name, _ in patched:
            setattr(module, name, _NATIVE_REFUSALS[name])
        yield
    finally:
        for module, name, original in patched:
            setattr(module, name, original)


def parse_case(text: str) -> MatrixCase:
    """The case whose id is ``text`` (``lap2d-n484``, ``box3d-n512``); exact ids only."""
    match = _CASE_ID.match(text)
    if match is None or match["family"] not in set(MatrixFamily):
        raise ValueError(
            f"case id {text!r} is not <family>-n<n> with a family in {list(MatrixFamily)}"
        )
    case = _CASE_BUILDERS[MatrixFamily(match["family"])](int(match["n"]))
    if case.id != text:
        raise ValueError(f"no case has id {text!r}; the nearest is {case.id!r}")
    return case


def make_problem(spec: PreconditionerSpec, case: MatrixCase) -> Problem:
    """The spec's system in its tree's format, as the algorithm benchmarks build it."""
    matrix = case.dense(DTYPE, DEVICE) if spec.tree is Tree.DENSE else case.csr(DTYPE, DEVICE)
    return Problem(
        case=case,
        matrix=matrix,
        rhs=case.rhs(DTYPE, DEVICE),
        snapshots=pod_snapshots(case, DTYPE, DEVICE),
        rhs_block=make_rhs_block(case, DTYPE, DEVICE),
    )


def _pcg_counts(
    problem: Problem, preconditioner: MatrixSetupPreconditioner, iterations: int
) -> OpCounts:
    return count_ops(
        lambda: pcg(
            problem.matrix,
            problem.rhs,
            preconditioner=preconditioner,
            rtol=NO_TOLERANCE,
            atol=NO_TOLERANCE,
            maxiter=iterations,
            # The counts are torch ops; the native loop issues none.
            loop=LoopPolicy.TORCH,
        )
    )


def phase_counts(spec: PreconditionerSpec, problem: Problem) -> dict[Phase, OpCounts]:
    """Setup, steady-state apply and one PCG iteration of ``spec`` on the torch path."""
    with torch_path():
        return _phase_counts(spec, problem)


def _phase_counts(spec: PreconditionerSpec, problem: Problem) -> dict[Phase, OpCounts]:
    operand = spec.operand(problem)
    setup = count_ops(lambda: spec.fresh(problem).setup(operand))
    prepared = spec.fresh(problem)
    prepared.setup(operand)
    prepared.apply(problem.rhs)
    apply = count_ops(lambda: prepared.apply(problem.rhs))
    iteration = _pcg_counts(problem, prepared, PCG_WARM_ITERATIONS + 1) - _pcg_counts(
        problem, prepared, PCG_WARM_ITERATIONS
    )
    return {Phase.SETUP: setup, Phase.APPLY: apply, Phase.PCG_ITERATION: iteration}


def report_rows(
    cases: Sequence[MatrixCase], specs: Sequence[PreconditionerSpec] = REGISTRY
) -> list[Row]:
    """Every phase of every spec on every case within the spec's size cap."""
    rows: list[Row] = []
    for case in cases:
        for spec in specs:
            if case.n > spec.max_n:
                continue
            for phase, counts in phase_counts(spec, make_problem(spec, case)).items():
                rows.append(Row(spec=spec.id, case=case.id, phase=phase, counts=counts))
    return rows


def format_table(rows: Sequence[Row]) -> str:
    """A Markdown table, one line per row, counts as exact integers."""
    lines = [
        "| case | preconditioner | phase | W (flops) | Q (bytes) | L | S |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {row.case} | {row.spec} | {row.phase} | {row.counts.flops} | {row.counts.bytes}"
        f" | {row.counts.launches} | {row.counts.syncs} |"
        for row in rows
    ]
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class KernelRow:
    """The counts of one building-block kernel on one case."""

    name: str
    counts: OpCounts


@dataclass(frozen=True, slots=True)
class CaseReport:
    """Everything one case contributes to the page: its kernels and its preconditioner rows."""

    case: str
    kernels: Sequence[KernelRow]
    rows: Sequence[Row]


@dataclass(frozen=True, slots=True)
class _KernelOperands:
    """The seeded inputs of the kernel rows: a CSR system and vectors on its size."""

    matrix: torch.Tensor
    vector: torch.Tensor
    other: torch.Tensor
    columns: torch.Tensor
    coarse: torch.Tensor
    coarse_rhs: torch.Tensor


def _kernel_operands(case: MatrixCase) -> _KernelOperands:
    generator = torch.Generator().manual_seed(KERNEL_SEED)
    factor = torch.randn(COARSE_SIZE, COARSE_SIZE, dtype=DTYPE, generator=generator)
    vector = case.rhs(DTYPE, DEVICE)
    return _KernelOperands(
        matrix=case.csr(DTYPE, DEVICE),
        vector=vector,
        other=vector.flip(0),
        columns=torch.randn(case.n, SPMM_COLUMNS, dtype=DTYPE, generator=generator),
        # A shifted Gram matrix: SPD, so the LU never meets a zero pivot.
        coarse=factor @ factor.T + COARSE_SIZE * torch.eye(COARSE_SIZE, dtype=DTYPE),
        coarse_rhs=torch.randn(COARSE_SIZE, dtype=DTYPE, generator=generator),
    )


def kernel_rows(case: MatrixCase) -> list[KernelRow]:
    """Recorder counts of one call of each building block on ``case``.

    Run under ``torch.inference_mode``, as inside PCG. Setup-time work (the Jacobi
    prepare, the Gauss-Seidel prepare, the LU factorization) is outside the counted call.

    Args:
        case (MatrixCase): The seeded system the kernels run on.

    Returns:
        list[KernelRow]: One row per kernel, in the order of the page.
    """
    ops = _kernel_operands(case)
    matrix, x, other = ops.matrix, ops.vector, ops.other
    with torch.inference_mode(), torch_path():
        narrow = JacobiSmoother(omega=JACOBI_OMEGA).prepare(matrix)
        gauss_seidel = _prepare_torch(matrix, SweepProducts.FROM_SOLVES)
        coarse_solve = lu_coarse_solver(ops.coarse)
        guess = other.clone()
        target = x.clone()
        measured = {
            "CSR SpMV, `int64` indices": lambda: matrix @ x,
            "CSR SpMV, `int32` indices": lambda: narrow.matrix @ x,
            f"CSR SpMM, {SPMM_COLUMNS} columns": lambda: matrix @ ops.columns,
            "dot": lambda: torch.dot(x, other),
            "norm (`linalg.norm`)": lambda: torch.linalg.norm(x),
            "`stable_dot_product`": lambda: stable_dot_product(x, other),
            "axpy, fused `add_`": lambda: target.add_(x, alpha=AXPY_ALPHA),
            "weighted Jacobi sweep, prepared": lambda: narrow.smooth(x, guess, 1),
            "symmetric Gauss-Seidel pair, vendor triangles": lambda: gauss_seidel.smooth(
                x, guess, 1
            ),
            f"dense LU coarse solve, `c = {COARSE_SIZE}`": lambda: coarse_solve(ops.coarse_rhs),
            "Arnoldi `\u03c1(A)`, restarted": lambda: approximate_spectral_radius(
                scaled_by_inverse_diagonal(matrix), _seeded_draw
            ),
        }
        return [KernelRow(name, count_ops(call)) for name, call in measured.items()]


def _grouped(value: int) -> str:
    return f"{value:,}".replace(",", THIN_SPACE)


def _intensity(counts: OpCounts) -> str:
    return NO_RATIO if counts.bytes == 0 else f"{counts.flops / counts.bytes:.3f}"


def _cells(counts: OpCounts, *, syncs: bool) -> list[str]:
    cells = [_grouped(counts.flops), _grouped(counts.bytes), _grouped(counts.launches)]
    if syncs:
        cells.append(_grouped(counts.syncs))
    return [*cells, _intensity(counts)]


def _table(header: Sequence[str], body: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" if index == 0 else "---:" for index in range(len(header))) + "|",
    ]
    return "\n".join(lines + ["| " + " | ".join(cells) + " |" for cells in body])


def format_kernel_table(kernels: Sequence[KernelRow]) -> str:
    """A Markdown table of kernel counts: W, Q [B], L, S and the intensity W/Q."""
    header = ["operation", "W", "Q [B]", "L", "S", "W/Q"]
    return _table(header, [[row.name, *_cells(row.counts, syncs=True)] for row in kernels])


def format_wide_table(rows: Sequence[Row]) -> str:
    """A Markdown table with one line per preconditioner and one column group per phase.

    Setup carries W, Q, L, S and W/Q; apply and iteration carry W, Q, L and W/Q, because
    their S is constant (0 and 1) and stated beside the table.

    Args:
        rows: Long-form rows of one case, as :func:`report_rows` returns them.

    Returns:
        str: The table. Every spec in ``rows`` must carry all three phases.
    """
    by_spec: dict[str, dict[Phase, OpCounts]] = {}
    for row in rows:
        by_spec.setdefault(row.spec, {})[row.phase] = row.counts
    header = [
        "preconditioner",
        *(f"setup {c}" for c in ("W", "Q [B]", "L", "S", "W/Q")),
        *(f"apply {c}" for c in ("W", "Q [B]", "L", "W/Q")),
        *(f"iteration {c}" for c in ("W", "Q [B]", "L", "W/Q")),
    ]
    body = [
        [
            spec,
            *_cells(phases[Phase.SETUP], syncs=True),
            *_cells(phases[Phase.APPLY], syncs=False),
            *_cells(phases[Phase.PCG_ITERATION], syncs=False),
        ]
        for spec, phases in by_spec.items()
    ]
    return _table(header, body)


def render_case(report: CaseReport) -> str:
    """The two tables of one case under their headings."""
    return "\n\n".join(
        [
            f"## `{report.case}`",
            "### Kernels",
            format_kernel_table(report.kernels),
            "### Preconditioners",
            format_wide_table(report.rows),
        ]
    )


PAGE_TITLE = "Measured cost (recorder counts)"
PAGE_NOTE = (
    "Counts are exact and machine-independent: they depend only on the ops dispatched and"
    " the shapes seen. The depth D is analytic and lives in the docstrings (see"
    " [cost-kernels.md](cost-kernels.md) and [cost-preconditioners.md]"
    "(cost-preconditioners.md)); the definitions of W, Q, L and S are in"
    " [cost-model.md](cost-model.md). Every apply has S = 0 and every PCG iteration S = 1."
    " Counts are of the torch path: the recorder sees only torch ops, and the native CPU"
    " kernels compute the same W and Q, so every native predicate is made to refuse while"
    " counting (`torch_path`). The Gauss-Seidel kernel row is the torch sweep on vendor"
    " triangular solves."
    " Regenerate with `uv run python -m benchmarks.cost.report --markdown --output"
    " docs/implementations/cost-measured.md`."
)


def render_page(reports: Sequence[CaseReport], revision: str) -> str:
    """The full Markdown page: title, stamp, note and every case's tables.

    Args:
        reports: One entry per case, in page order.
        revision: Short git revision the counts were taken at.

    Returns:
        str: Markdown ending in a newline.
    """
    stamp = f"Revision `{revision}`, {DTYPE}, {DEVICE.type.upper()}, cases: " + ", ".join(
        f"`{report.case}`" for report in reports
    )
    parts = [f"# {PAGE_TITLE}", stamp, PAGE_NOTE, *(render_case(report) for report in reports)]
    return "\n\n".join(parts) + "\n"


def case_report(case: MatrixCase) -> CaseReport:
    """Measure the kernels and every preconditioner on ``case``."""
    return CaseReport(case=case.id, kernels=kernel_rows(case), rows=report_rows([case]))


def git_revision() -> str:
    """The short hash of ``HEAD``."""
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--case",
        nargs="+",
        default=None,
        help=(
            f"case ids, <family>-n<n> (default: {' '.join(DEFAULT_CASES)}; "
            f"with --output: {' '.join(PAGE_CASES)})"
        ),
    )
    parser.add_argument(
        "--markdown", action="store_true", help="print the wide per-case tables, kernels included"
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="write the full page to this path"
    )
    args = parser.parse_args()
    default = PAGE_CASES if args.output is not None else DEFAULT_CASES
    cases = [parse_case(text) for text in args.case or default]
    if args.output is not None:
        args.output.write_text(render_page([case_report(case) for case in cases], git_revision()))
    elif args.markdown:
        print("\n\n".join(render_case(case_report(case)) for case in cases))
    else:
        print(format_table(report_rows(cases)))


if __name__ == "__main__":
    main()
