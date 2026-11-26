"""Commit-versus-commit benchmark gate: ``python -m benchmarks.ab BASE HEAD``.

Decides whether ``HEAD`` improves on ``BASE``. The *current checkout's* ``benchmarks/``
suite runs against each ref's ``src/``: each ref is checked out with
``git worktree add --detach`` into a temporary directory and its ``src`` is put first on
``PYTHONPATH`` for the current environment's interpreter (no ``uv sync``, no new venv).
One suite against both sources means both sides time exactly the same cells; a cell whose
API a ref lacks fails or skips there and is listed as missing, and a failing pytest run of
either ref is reported without aborting the comparison.

The selection is collected once (against the head source) and split into chunks of
``--chunk`` benchmarks; each chunk runs all its rounds back to back, interleaving the refs
``ABBA``, so drift (thermal, background load) hits both sides of a cell alike. Every
pytest process writes one file under ``artifacts/benchmarks/ab/<base>-<head>/chunks/``;
they are merged into one ``<side>-r<round>.json`` per (ref, round), which
``benchmarks.compare`` also reads. A cell's time is the median over its rounds.

Verdict per cell:

- time: ``improved`` (``regressed``) when the slowest (fastest) head round beats (trails)
  the fastest (slowest) base round by more than ``threshold``, and by more than either
  side's own round-to-round scatter; else ``neutral``. Separate
  pytest processes running identical code scatter by about 10 % on this kind of machine
  (CPU, 20 ms cells, with or without core pinning), so a median shift alone flips by chance. Cells faster than ``--min-time`` on both sides are always ``neutral``:
  separate processes running identical code differ there by more than any useful margin,
  so only their counts can gate them.
- results: the solver outputs in :data:`EXACT_RESULT_FIELDS` must agree exactly. Any
  difference is a ``changed result``: performance work must not change what is computed.
- counts (``--count``): operation counts are exact; any increase fails, a decrease is a
  structural improvement.

The run exits 1 on any time regression, changed result, count increase or failing head
run, unless ``--no-fail``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import IO

from benchmarks.compare import (
    RawMeasurement,
    counts_of,
    format_count_delta,
    measurement_key,
    median_seconds,
)
from benchmarks.cost.recorder import OpCounts
from benchmarks.harness import COUNT_ENV, OUTPUT_ENV, RESULTS_DIR

EXACT_RESULT_FIELDS = ("iterations", "max_iterations", "converged")
"""Measurement outputs compared exactly; residuals are floats and may move with rounding."""

DEFAULT_ROUNDS = 3
DEFAULT_CHUNK = 1
"""Benchmarks per pytest process. One costs ~2 s of start-up per run but measures both refs
of a cell within seconds of each other: whole-suite runs of identical code drifted 7-15 %
apart on a shared, loaded machine, which per-run interleaving cannot cancel."""
DEFAULT_THRESHOLD = 0.05
DEFAULT_MIN_TIME_S = 1e-3
"""Time floor of a verdict. Identical code measured in separate processes differs by 10-30 %
on 2 us - 100 us cells (CPU, lap2d n = 484), against about 2 % above a millisecond."""
SUITE_MARKER = "benchmark"
AB_DIR = RESULTS_DIR / "ab"
LOG_TAIL_LINES = 15
"""Lines of a failing run's log echoed to the terminal (the full log is kept on disk)."""


class Side(StrEnum):
    """Which ref of the comparison a run belongs to."""

    BASE = "base"
    HEAD = "head"


class Timing(StrEnum):
    """Time verdict of one cell."""

    IMPROVED = "improved"
    REGRESSED = "regressed"
    NEUTRAL = "neutral"


@dataclass(frozen=True, slots=True)
class Tolerance:
    """How far apart two timings must be before a cell is called improved or regressed.

    ``threshold`` is the relative speed-up margin; cells whose median is below
    ``min_time_s`` on both sides are always neutral, their noise exceeds any sane margin.
    """

    threshold: float
    min_time_s: float


@dataclass(frozen=True, slots=True)
class Cell:
    """One measurement key on one side, aggregated over the rounds that measured it.

    ``results`` and ``counts`` come from the first such round; both are deterministic.
    """

    name: str
    medians: tuple[float, ...]
    results: Mapping[str, object]
    counts: OpCounts | None

    @property
    def median(self) -> float:
        return statistics.median(self.medians)

    @property
    def phase(self) -> str:
        return self.name.rpartition(".")[2]

    @property
    def scatter(self) -> float:
        """Relative spread of the rounds, ``max / min - 1``."""
        return max(self.medians) / min(self.medians) - 1 if min(self.medians) > 0 else math.inf


@dataclass(frozen=True, slots=True)
class CellComparison:
    """One measurement key measured by both sides."""

    key: str
    base: Cell
    head: Cell
    tolerance: Tolerance

    @property
    def speedup(self) -> float:
        """``base / head`` median time; above 1 means head is faster."""
        return self.base.median / self.head.median if self.head.median > 0 else math.inf

    @property
    def timing(self) -> Timing:
        """Non-neutral only when every head round clears every base round by the margin.

        The margin is the threshold, or either side's own round-to-round scatter if larger.
        """
        if max(self.base.median, self.head.median) < self.tolerance.min_time_s:
            return Timing.NEUTRAL
        margin = 1 + max(self.tolerance.threshold, self.base.scatter, self.head.scatter)
        if max(self.head.medians) * margin < min(self.base.medians):
            return Timing.IMPROVED
        if min(self.head.medians) > max(self.base.medians) * margin:
            return Timing.REGRESSED
        return Timing.NEUTRAL

    @property
    def result_changes(self) -> dict[str, tuple[object, object]]:
        """``field -> (base, head)`` of every exactly compared output that differs."""
        fields = self.base.results.keys() | self.head.results.keys()
        return {
            name: (self.base.results.get(name), self.head.results.get(name))
            for name in sorted(fields)
            if self.base.results.get(name) != self.head.results.get(name)
        }

    @property
    def count_delta(self) -> OpCounts | None:
        """``head - base`` counts when both sides recorded them."""
        if self.base.counts is None or self.head.counts is None:
            return None
        return self.head.counts - self.base.counts

    @property
    def count_increased(self) -> bool:
        delta = self.count_delta
        return delta is not None and any(value > 0 for value in delta.values())


@dataclass(frozen=True, slots=True)
class Comparison:
    """Every cell of a base and a head aggregate, with the keys only one side measured."""

    cells: Mapping[str, CellComparison]
    only_base: tuple[str, ...]
    only_head: tuple[str, ...]

    def with_timing(self, timing: Timing) -> list[CellComparison]:
        return [cell for cell in self.cells.values() if cell.timing is timing]

    @property
    def changed(self) -> list[CellComparison]:
        return [cell for cell in self.cells.values() if cell.result_changes]

    @property
    def count_increased(self) -> list[CellComparison]:
        return [cell for cell in self.cells.values() if cell.count_increased]

    @property
    def fails(self) -> bool:
        return bool(self.with_timing(Timing.REGRESSED) or self.changed or self.count_increased)

    def phase_speedups(self) -> dict[str, float]:
        """Geometric-mean speed-up of every phase (``setup``, ``solve``, ...)."""
        by_phase: dict[str, list[float]] = defaultdict(list)
        for cell in self.cells.values():
            if 0 < cell.speedup < math.inf:
                by_phase[cell.head.phase].append(cell.speedup)
        return {phase: statistics.geometric_mean(values) for phase, values in by_phase.items()}


def _cell(measurements: Sequence[RawMeasurement]) -> Cell:
    first = measurements[0]
    extra = first.get("extra") or {}
    assert isinstance(extra, dict)
    return Cell(
        name=str(first["name"]),
        medians=tuple(median_seconds(m) for m in measurements),
        results={name: extra[name] for name in EXACT_RESULT_FIELDS if name in extra},
        counts=counts_of(first),
    )


def aggregate(runs: Sequence[Sequence[RawMeasurement]]) -> dict[str, Cell]:
    """One :class:`Cell` per measurement key over the rounds of one side."""
    grouped: dict[str, list[RawMeasurement]] = defaultdict(list)
    for run in runs:
        for measurement in run:
            grouped[measurement_key(measurement)].append(measurement)
    return {key: _cell(measurements) for key, measurements in grouped.items()}


def compare(base: Mapping[str, Cell], head: Mapping[str, Cell], tolerance: Tolerance) -> Comparison:
    return Comparison(
        cells={
            key: CellComparison(key, base[key], head[key], tolerance)
            for key in sorted(base.keys() & head.keys())
        },
        only_base=tuple(sorted(base.keys() - head.keys())),
        only_head=tuple(sorted(head.keys() - base.keys())),
    )


def schedule(chunks: int, rounds: int) -> list[tuple[int, int, Side]]:
    """``(chunk, round, side)`` runs: every round of a chunk back to back, ``ABBA`` within it.

    Keeping a chunk's rounds together puts both sides of a cell minutes apart at most, so
    load that changes over a whole suite run (other jobs, thermal state) hits both alike.
    """
    order = (Side.BASE, Side.HEAD)
    return [
        (chunk, index, side)
        for chunk in range(chunks)
        for index in range(rounds)
        for side in (order if index % 2 == 0 else order[::-1])
    ]


@dataclass(frozen=True, slots=True)
class RunFailure:
    """A pytest run that exited non-zero (failed cells, collection errors, no tests)."""

    side: Side
    round_index: int
    chunk_index: int
    exit_code: int
    log: Path


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@contextmanager
def _checkouts(repo: Path, refs: Mapping[Side, str]) -> Iterator[dict[Side, Path]]:
    """Detached worktrees of ``refs``, removed on exit whatever happens inside."""
    root = Path(tempfile.mkdtemp(prefix="torchalg-ab-"))
    trees: dict[Side, Path] = {}
    try:
        for side, sha in refs.items():
            tree = root / side
            _git(repo, "worktree", "add", "--detach", str(tree), sha)
            trees[side] = tree
        yield trees
    finally:
        for tree in trees.values():
            _git(repo, "worktree", "remove", "--force", str(tree))
        shutil.rmtree(root, ignore_errors=True)


def _suite_env(tree: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(tree / "src"), *filter(None, [env.get("PYTHONPATH")])])
    env.pop(COUNT_ENV, None)
    return env


def _verify_import(repo: Path, tree: Path) -> None:
    """Abort unless ``torchalg`` imports from ``tree/src`` under the suite's environment."""
    located = subprocess.run(
        [sys.executable, "-c", "import torchalg; print(torchalg.__file__)"],
        cwd=repo,
        env=_suite_env(tree),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    source = (tree / "src").resolve()
    if not Path(located).resolve().is_relative_to(source):
        raise SystemExit(f"torchalg imports from {located}, not from {source}; aborting")


def _pytest(
    repo: Path, env: Mapping[str, str], args: Sequence[str], stdout: IO[str] | int
) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args]
    # A failing ref is reported, not fatal, so the exit code is checked by the caller.
    return subprocess.run(
        command, cwd=repo, env=env, check=False, stdout=stdout, stderr=subprocess.STDOUT, text=True
    )


def _collect(repo: Path, tree: Path, pytest_args: Sequence[str]) -> list[str]:
    """Node ids the selection picks from the current suite, collected against ``tree``."""
    listing = _pytest(
        repo,
        _suite_env(tree),
        ["benchmarks", "--collect-only", *pytest_args],
        subprocess.PIPE,
    )
    nodes = [line for line in listing.stdout.splitlines() if line.startswith("benchmarks/")]
    if not nodes:
        tail = "\n".join(listing.stdout.splitlines()[-LOG_TAIL_LINES:])
        raise SystemExit(f"no benchmark selected (pytest exit {listing.returncode}):\n{tail}")
    return nodes


def _run_chunk(
    repo: Path,
    tree: Path,
    result: Path,
    nodes: Sequence[str],
    pytest_args: Sequence[str],
    count: bool,
) -> int:
    env = _suite_env(tree)
    env[OUTPUT_ENV] = str(result)
    if count:
        env[COUNT_ENV] = "1"
    with result.with_suffix(".log").open("w") as log:
        return _pytest(repo, env, [*nodes, *pytest_args], log).returncode


def _merge(chunks: Sequence[Path], merged: Path) -> list[RawMeasurement]:
    """Join one (side, round)'s chunk files into one result file ``compare`` can read."""
    payloads = [json.loads(path.read_text()) for path in chunks if path.exists()]
    measurements = [m for payload in payloads for m in payload["measurements"]]
    environment = payloads[0]["environment"] if payloads else {}
    merged.write_text(
        json.dumps({"environment": environment, "measurements": measurements}, indent=2)
    )
    return measurements


def _print_report(comparison: Comparison, failures: Sequence[RunFailure], rounds: int) -> None:
    cells = list(comparison.cells.values())
    width = max((len(cell.key) for cell in cells), default=0)
    print(f"\n{'measurement':<{width}}  {'base':>10}  {'head':>10}  {'speed-up':>8}  verdict")
    for cell in cells:
        print(
            f"{cell.key:<{width}}  {cell.base.median:>10.6f}  {cell.head.median:>10.6f}"
            f"  {cell.speedup:>7.2f}x  {cell.timing}"
        )

    counted = [cell for cell in cells if cell.count_delta is not None]
    if counted:
        print("\noperation counts (head vs base)")
        for cell in counted:
            assert cell.base.counts is not None and cell.head.counts is not None
            text = format_count_delta(cell.base.counts, cell.head.counts)
            if text:
                print(f"{cell.key}  {text}")
        unchanged = sum(cell.count_delta == OpCounts(0, 0, 0, 0) for cell in counted)
        print(f"{unchanged} of {len(counted)} counted cells with identical counts")

    for cell in comparison.changed:
        print(f"changed result: {cell.key}  {cell.result_changes}")
    for label, keys in (("only base", comparison.only_base), ("only head", comparison.only_head)):
        for key in keys:
            print(f"missing ({label}): {key}")
    for failure in failures:
        print(
            f"pytest failed: {failure.side} round {failure.round_index}"
            f" exit {failure.exit_code} (log {failure.log})"
        )

    print(f"\nsummary over {rounds} rounds, {len(cells)} shared cells")
    for phase, speedup in sorted(comparison.phase_speedups().items()):
        print(f"  geo-mean speed-up {phase}: {speedup:.3f}x")
    for timing in Timing:
        print(f"  {timing}: {len(comparison.with_timing(timing))}")
    for label, group in (
        ("regressed", comparison.with_timing(Timing.REGRESSED)),
        ("changed results", comparison.changed),
        ("count increases", comparison.count_increased),
    ):
        print(f"  {label}: {len(group)}")
        for cell in group:
            print(f"    {cell.key}")
    missing = len(comparison.only_base) + len(comparison.only_head)
    print(f"  missing: {missing}  pytest failures: {len(failures)}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("base", help="baseline git ref")
    parser.add_argument("head", help="candidate git ref")
    parser.add_argument("-k", dest="keyword", help="pytest -k expression selecting cells")
    parser.add_argument("-m", dest="markers", help=f"marker expression, ANDed with {SUITE_MARKER}")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument(
        "--chunk",
        type=int,
        default=DEFAULT_CHUNK,
        help="benchmarks per pytest process; smaller interleaves the refs more finely",
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--min-time",
        type=float,
        default=DEFAULT_MIN_TIME_S,
        help="seconds; cells faster than this on both sides are timing-neutral",
    )
    parser.add_argument("--no-fail", action="store_true", help="always exit 0")
    parser.add_argument("--count", action="store_true", help=f"record counts ({COUNT_ENV}=1)")
    return parser


def _exit_on_sigterm(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def main() -> None:
    # SIGTERM would otherwise skip the ``finally`` that removes the temporary worktrees.
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    args = _parser().parse_args()
    if args.rounds < 1 or args.chunk < 1:
        raise SystemExit("--rounds and --chunk must be at least 1")
    repo = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel"))
    refs = {
        Side.BASE: _git(repo, "rev-parse", "--short", f"{args.base}^{{commit}}"),
        Side.HEAD: _git(repo, "rev-parse", "--short", f"{args.head}^{{commit}}"),
    }
    out_dir = repo / AB_DIR / f"{refs[Side.BASE]}-{refs[Side.HEAD]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    markers = SUITE_MARKER if args.markers is None else f"{SUITE_MARKER} and ({args.markers})"
    pytest_args = ["-m", markers, *(["-k", args.keyword] if args.keyword else [])]

    chunk_dir = out_dir / "chunks"
    shutil.rmtree(chunk_dir, ignore_errors=True)
    chunk_dir.mkdir()
    failures: list[RunFailure] = []
    with _checkouts(repo, refs) as trees:
        for tree in trees.values():
            _verify_import(repo, tree)
        nodes = _collect(repo, trees[Side.HEAD], pytest_args)
        chunks = [nodes[i : i + args.chunk] for i in range(0, len(nodes), args.chunk)]
        print(f"{len(nodes)} benchmarks in {len(chunks)} chunks x {args.rounds} rounds x 2 refs")
        for chunk_index, round_index, side in schedule(len(chunks), args.rounds):
            if round_index == 0 and side is Side.BASE:
                print(f"[{chunk_index + 1}/{len(chunks)}] {chunks[chunk_index][0]}", flush=True)
            result = chunk_dir / f"{side}-r{round_index}-c{chunk_index:04d}.json"
            exit_code = _run_chunk(
                repo, trees[side], result, chunks[chunk_index], pytest_args, args.count
            )
            if exit_code != 0:
                log = result.with_suffix(".log")
                failures.append(RunFailure(side, round_index, chunk_index, exit_code, log))
                print(f"[{side} {refs[side]}] pytest exit {exit_code}: {log}", flush=True)

    runs: dict[Side, list[list[RawMeasurement]]] = {Side.BASE: [], Side.HEAD: []}
    for side, side_runs in runs.items():
        for round_index in range(args.rounds):
            parts = sorted(chunk_dir.glob(f"{side}-r{round_index}-c*.json"))
            side_runs.append(_merge(parts, out_dir / f"{side}-r{round_index}.json"))
    comparison = compare(
        aggregate(runs[Side.BASE]),
        aggregate(runs[Side.HEAD]),
        Tolerance(args.threshold, args.min_time),
    )
    _print_report(comparison, failures, args.rounds)
    failed = comparison.fails or any(failure.side is Side.HEAD for failure in failures)
    print(f"\nresults in {out_dir}\ngate: {'FAIL' if failed else 'PASS'}")
    sys.exit(1 if failed and not args.no_fail else 0)


if __name__ == "__main__":
    main()
