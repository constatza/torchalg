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
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum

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
from torchalg.preconditioners.base import MatrixSetupPreconditioner

DEFAULT_CASES = ("lap2d-n484", "lap2d-n1024")
"""The smallest ladder case and the next square lattice: two sizes of one family separate a
formula's terms, and every dense spec sets up on both in seconds (bootstrap AMG coarsens
small box3d cases to a single level and refuses them)."""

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
    """Setup, steady-state apply and one PCG iteration of ``spec`` on ``problem``."""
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--case",
        nargs="+",
        default=list(DEFAULT_CASES),
        help=f"case ids, <family>-n<n> (default: {' '.join(DEFAULT_CASES)})",
    )
    args = parser.parse_args()
    print(format_table(report_rows([parse_case(text) for text in args.case])))


if __name__ == "__main__":
    main()
