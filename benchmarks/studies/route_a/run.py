"""A4 gate study: does ``B_TL = smoothed_pod_preconditioner(M, basis)`` keep PCG flat in ``n``?

Ladders: clamped plane-stress elasticity and, as control, the 7-point 3-D Poisson lattice. Per
smoothed-aggregation ``M`` the arms are SA-PCG (``M``), ``MM`` (``M`` twice per iteration, the
cost twin of ``B_TL``) and ``B_TL`` at several ranks. The training matrix is the solved matrix;
the right-hand side seed differs from the probe seeds. Every solve runs the default
``LoopPolicy.AUTO``, so a native refusal is recorded, never replaced by the torch loop.

Setup, generation and selection are timed once; the solve is the median of ``SOLVE_REPEATS``.
``B_TL`` setup includes the composite's own second setup of ``M``.

Run with ``TORCHALG_BENCH_THREADS`` set:
``python -m benchmarks.studies.route_a.run [--smoke]``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import torch

from benchmarks import execution
from benchmarks.harness import time_callable
from benchmarks.sparse_dense.matrices import lattice_laplacian, to_torch_sparse_csr
from benchmarks.studies.route_a.elasticity import elasticity_problem
from torchalg import pcg
from torchalg.models.execution import NativeLoopUnavailable
from torchalg.multigrid import AMGPreconditioner
from torchalg.multigrid.multiplicative import CompositeOrder, MultiplicativeComposite
from torchalg.preconditioners.base import Preconditioner
from torchalg.preconditioners.implementations.pod.generators import (
    SmoothedOperator,
    damped_subspace_iteration,
    pcg_error_snapshots,
)
from torchalg.preconditioners.implementations.pod.variants import smoothed_pod_preconditioner
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.utils.pod_basis import FixedRank, RouteFloor, TrialRoute, span_of
from torchalg.utils.span_selection import Preconditioned, select_ritz
from torchalg.utils.spans import CoarseBasis, TrialSpan

ELASTICITY_SIDES = (15, 50, 84, 118, 167)
"""Square meshes, ``n = 2 s (s + 1)``: 480, 5100, 14280, 28084, 56112."""
POISSON_SIDES = (16, 24, 32, 40)
THETA = 0.0
COARSEST_MAX_ROWS = 800
RANKS = (4, 8, 16)
ERROR_SOURCE_RANK = 16
OVERSAMPLE = 10
SWEEPS = 20
QR_EVERY = 5
ERROR_COUNT = 128
ERROR_STEPS = 10
DAMPED_SEED = 0
ERROR_SEED = 1000
RHS_SEED = 424242
RTOL = 1e-8
SOLVE_REPEATS = 3
OUTPUT_DIR = Path(__file__).with_name("data")


@dataclass(frozen=True, slots=True)
class Problem:
    """One rung of a ladder."""

    family: str
    matrix: torch.Tensor
    make_m: Callable[[int], AMGPreconditioner]
    """A not-yet-set-up ``M`` with the given number of levels."""


@dataclass(frozen=True, slots=True)
class Fit:
    """Costs of building a basis."""

    source: str
    rank: int
    generation_ms: float
    selection_ms: float


@dataclass(frozen=True, slots=True)
class Cell:
    """What every record of one ``M`` shares."""

    family: str
    n: int
    levels: list[int]
    m_setup_ms: float


def _timed[T](build: Callable[[], T]) -> tuple[T, float]:
    start = perf_counter()
    value = build()
    return value, (perf_counter() - start) * 1e3


def _problems(smoke: bool) -> Iterator[Problem]:
    for side in ELASTICITY_SIDES[: 1 if smoke else None]:
        elastic = elasticity_problem(side, side)
        yield Problem(
            "elast-rbm",
            elastic.matrix,
            partial(_elasticity_m, elastic.candidates, elastic.dofs_per_node),
        )
        yield Problem("elast-plain", elastic.matrix, _plain_m)
    for side in POISSON_SIDES[: 1 if smoke else None]:
        yield Problem("poisson3d", to_torch_sparse_csr(lattice_laplacian(side, 3)), _plain_m)


def _plain_m(n_levels: int) -> AMGPreconditioner:
    return vcycle_amg(theta=THETA, n_levels=n_levels)


def _elasticity_m(candidates: torch.Tensor, dofs_per_node: int, n_levels: int) -> AMGPreconditioner:
    return vcycle_amg(
        theta=THETA, n_levels=n_levels, candidates=candidates, dofs_per_node=dofs_per_node
    )


def _level_sizes(m: AMGPreconditioner) -> list[int]:
    hierarchy = m._hierarchy
    assert hierarchy is not None
    return [int(level.matrix.shape[0]) for level in hierarchy.levels.levels]


def _choose_levels(problem: Problem) -> int:
    """The fewest levels (at least two) whose coarsest has at most ``COARSEST_MAX_ROWS``."""
    levels = 2
    while True:
        sizes = _level_sizes(problem.make_m(levels).setup(problem.matrix))
        if sizes[-1] <= COARSEST_MAX_ROWS or len(sizes) < levels:
            return levels
        levels += 1


def _solve(matrix: torch.Tensor, preconditioner: Preconditioner) -> dict[str, object]:
    """Median-timed PCG, or the native loop's refusal."""
    generator = torch.Generator().manual_seed(RHS_SEED)
    b = torch.randn(matrix.shape[0], dtype=matrix.dtype, generator=generator)
    run = partial(pcg, matrix, b, preconditioner=preconditioner, rtol=RTOL, atol=0.0)
    try:
        x, result = run()
    except NativeLoopUnavailable as error:
        return {"status": "refused", "error": str(error)}
    median_s, _, _ = time_callable(run, device=matrix.device, repeats=SOLVE_REPEATS, warmups=0)
    true_residual = torch.linalg.vector_norm(b - matrix @ x) / torch.linalg.vector_norm(b)
    return {
        "status": "converged" if result.converged else "not-converged",
        "iterations": int(result.iterations),
        "true_relres": float(true_residual),
        "solve_ms": median_s * 1e3,
        "loop": str(result.execution),
    }


def _damped_span(operator: SmoothedOperator, rank: int) -> TrialSpan:
    return damped_subspace_iteration(
        [operator], rank + OVERSAMPLE, SWEEPS, QR_EVERY, seed=DAMPED_SEED
    )


def _fit(
    operator: SmoothedOperator, source: str, rank: int
) -> tuple[CoarseBasis, Fit] | dict[str, object]:
    """The Ritz basis of one snapshot source, or why it could not be built."""
    metric = Preconditioned(operator.preconditioner)
    select = partial(select_ritz, matrix=operator.matrix, rank=FixedRank(rank), metric=metric)
    try:
        match source:
            case "damped":
                span, generation_ms = _timed(partial(_damped_span, operator, rank))
                basis, selection_ms = _timed(lambda: select(span))
            case "pcg-error":
                snapshots, generation_ms = _timed(
                    partial(pcg_error_snapshots, [operator], ERROR_COUNT, ERROR_STEPS, ERROR_SEED)
                )
                basis, selection_ms = _timed(
                    lambda: select(span_of(snapshots, TrialRoute.SVD, RouteFloor()))
                )
            case _:
                raise ValueError(f"unknown source {source!r}")
    except (NativeLoopUnavailable, ValueError) as error:
        return {"status": "refused", "error": f"{type(error).__name__}: {error}"}
    return basis, Fit(source, rank, generation_ms, selection_ms)


def _records(problem: Problem) -> Iterator[dict[str, object]]:
    matrix = problem.matrix
    levels = _choose_levels(problem)
    m, m_setup_ms = _timed(lambda: problem.make_m(levels).setup(matrix))
    cell = asdict(Cell(problem.family, matrix.shape[0], _level_sizes(m), m_setup_ms))
    yield cell | {"arm": "SA"} | _solve(matrix, m)

    component = problem.make_m(levels)
    twice = MultiplicativeComposite((component, component), CompositeOrder.MULTIPLICATIVE)
    twice.setup(matrix)
    yield cell | {"arm": "MM"} | _solve(matrix, twice)

    operator = SmoothedOperator(matrix, m)
    arms = [("damped", rank) for rank in RANKS] + [("pcg-error", ERROR_SOURCE_RANK)]
    for source, rank in arms:
        label = f"TL{rank}" if source == "damped" else f"TL{rank}-pcgerr"
        fitted = _fit(operator, source, rank)
        if isinstance(fitted, dict):
            yield cell | {"arm": label} | fitted
            continue
        basis, fit = fitted
        two_level = smoothed_pod_preconditioner(problem.make_m(levels), basis)
        _, setup_ms = _timed(partial(two_level.setup, matrix))
        yield (
            cell
            | {"arm": label}
            | asdict(fit)
            | {"tl_setup_ms": setup_ms}
            | _solve(matrix, two_level)
        )


def _markdown(records: list[dict[str, object]]) -> str:
    """One row per record; ``total`` is every one-off cost plus one solve."""
    header = (
        "| family | n | levels | arm | its | relres | M ms | gen ms | select ms | TL ms "
        "| solve ms | total ms | rhs to amortise |"
    )
    lines = [header, "|" + "---|" * 13]
    sa: dict[tuple[object, object], float] = {}
    for r in records:
        key = (r["family"], r["n"])
        head = f"| {r['family']} | {r['n']} | {r['levels']} | {r['arm']} |"
        if r["status"] == "refused":
            lines.append(f"{head} refused: {r['error']} |" + " |" * 8)
            continue
        solve = float(str(r["solve_ms"]))
        if r["arm"] == "SA":
            sa[key] = solve
        extra = [float(str(r.get(k, 0.0))) for k in ("generation_ms", "selection_ms")]
        setup = float(str(r.get("tl_setup_ms", 0.0)))
        total = float(str(r["m_setup_ms"])) + sum(extra) + setup + solve
        amortise = "-"
        if "tl_setup_ms" in r and key in sa:
            saved = sa[key] - solve
            amortise = str(math.ceil((sum(extra) + setup) / saved)) if saved > 0 else "never"
        flag = "" if r["status"] == "converged" else " (not converged)"
        lines.append(
            f"{head} {r['iterations']}{flag} | {float(str(r['true_relres'])):.1e} "
            f"| {float(str(r['m_setup_ms'])):.0f} | {extra[0]:.0f} | {extra[1]:.0f} "
            f"| {setup:.0f} | {solve:.1f} | {total:.0f} | {amortise} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the ladders and write the jsonl, the table and the machine record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="smallest rung of each ladder only")
    smoke = parser.parse_args().smoke
    session = execution.start(execution.profile_from_env(os.environ))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = "smoke" if smoke else "ladder"
    records: list[dict[str, object]] = []
    with (OUTPUT_DIR / f"{stem}.jsonl").open("w") as sink:
        for problem in _problems(smoke):
            for record in _records(problem):
                records.append(record)
                line = json.dumps(record)
                sink.write(line + "\n")
                sink.flush()
                print(line, flush=True)
    (OUTPUT_DIR / f"{stem}.md").write_text(_markdown(records))
    (OUTPUT_DIR / f"{stem}-machine.json").write_text(json.dumps(session.finish(), default=str))


if __name__ == "__main__":
    main()
