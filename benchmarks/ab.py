"""Commit-versus-commit benchmark gate: ``python -m benchmarks.ab BASE HEAD``.

Decides whether ``HEAD`` improves on ``BASE``. The *current checkout's* ``benchmarks/``
suite runs against each ref's ``src/``: each ref is checked out with
``git worktree add --detach`` into a temporary directory and its ``src`` is put first on
``PYTHONPATH`` for the current environment's interpreter (no ``uv sync``, no new venv).
One suite against both sources means both sides time exactly the same cells; a cell whose
API a ref lacks fails or skips there and is listed as missing, and a failing pytest run of
either ref is reported without aborting the comparison. A ref whose source lacks a name the
suite imports has no cell at all: that is found before anything is timed and reported as
:class:`SuiteNotImportable`, and the base must then be a later commit.

The selection is collected against the head source, the files that hold it are collected
against the base source too, and it is split into chunks of ``--chunk`` benchmarks; each chunk runs all its rounds back to back, interleaving the refs
``ABBA``, so drift (thermal, background load) hits both sides of a cell alike. Every
pytest process writes one file under ``artifacts/benchmarks/ab/<base>-<head>/<stage>/chunks/``;
they are merged into one ``<stage>/<side>-r<round>.json`` per (ref, round), which
``benchmarks.compare`` also reads, keeping every chunk's environment. A cell's time is the
median over its rounds. Every pytest process runs under the execution profile of
``--threads`` and ``--cpus`` (:mod:`benchmarks.execution`), and fails rather than record a
cell that broke it.

The gate has two stages. The ``screen`` times every chunk ``--rounds`` times per ref; every
chunk holding a cell the screen calls improved or regressed is rerun ``--confirm-rounds``
times per ref (the ``confirm`` stage), and only that rerun's verdict counts. A pure-noise
cell passes a separation test of ``r`` rounds with probability ``2 / C(2r, r)``, so the
screen alone flips one cell in ten, both stages one in thousands.

Verdict per cell:

- time: ``improved`` (``regressed``) when the slowest (fastest) head round beats (trails)
  the fastest (slowest) base round by more than ``threshold``, and by more than either
  side's own round-to-round scatter; else ``neutral``. Separate pytest processes running
  identical code scatter by about 10 % on this kind of machine (CPU, 20 ms cells, with or
  without core pinning), so a median shift alone flips by chance. Cells faster than
  ``--min-time`` on both sides are always ``neutral``: separate processes running
  identical code differ there by more than any useful margin, so only their counts can
  gate them.
- results: the solver outputs in :data:`EXACT_RESULT_FIELDS` must agree exactly. Any
  difference is a ``changed result``: performance work must not change what is computed.
- counts (``--count``): operation counts are exact; any increase fails, a decrease is a
  structural improvement.

The run ends in one :data:`Outcome` and exits 1 on every one but :class:`Passed`, unless
``--no-fail``: a confirmed time regression, changed result, count increase or failing head
run (:class:`Failed`), no cell measured on both sides (:class:`NothingCompared`), or a ref
that cannot import the suite (:class:`SuiteNotImportable`). Results and counts come from the screen: both are
deterministic, so the rerun only re-times.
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
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import IO, assert_never

import pytest

from benchmarks.compare import (
    RawMeasurement,
    counts_of,
    format_count_delta,
    measurement_key,
    median_seconds,
)
from benchmarks.cost.recorder import OpCounts
from benchmarks.execution import (
    NO_CPUS_REQUESTED,
    ExecutionProfile,
    Pinned,
    Unpinned,
    profile_env,
)
from benchmarks.harness import COUNT_ENV, OUTPUT_ENV, RESULTS_DIR
from benchmarks.machine import parse_cpu_list

EXACT_RESULT_FIELDS = ("iterations", "max_iterations", "converged")
"""Measurement outputs compared exactly; residuals are floats and may move with rounding."""

DEFAULT_ROUNDS = 2
DEFAULT_CONFIRM_ROUNDS = 3
"""Rounds of the rerun of every flagged cell. A pure-noise cell separates with probability
``2 / C(2r, r)``: 1/3 at the 2 screen rounds, 1/10 at 3, so it passes both 1 in 30. Sized for
a proof-of-concept gate of a few minutes; raise both for a release gate."""
SCREEN_DIR = "screen"
CONFIRM_DIR = "confirm"
DEFAULT_CHUNK = 8
"""Benchmarks per pytest process. Eight amortize the ~2 s start-up per run. ``--chunk 1``
measures both refs of a cell within seconds of each other, which matters on a shared,
loaded machine: whole-suite runs of identical code drifted 7-15 % apart there."""
DEFAULT_THRESHOLD = 0.05
DEFAULT_MIN_TIME_S = 1e-3
"""Time floor of a verdict. Identical code measured in separate processes differs by 10-30 %
on 2 us - 100 us cells (CPU, lap2d n = 484), against about 2 % above a millisecond."""
SUITE_DIR = "benchmarks"
SUITE_MARKER = "benchmark"
PYTEST_ERROR_PREFIX = "E  "
"""How pytest starts each line of a raised exception in its report."""
NATIVE_MANIFEST = Path("native") / "Cargo.toml"
NATIVE_MEMBER_PREFIX = "torchalg/_rust"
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

    def phase_speedups(self) -> dict[str, float]:
        """Geometric-mean speed-up of every phase (``setup``, ``solve``, ...)."""
        by_phase: dict[str, list[float]] = defaultdict(list)
        for cell in self.cells.values():
            if 0 < cell.speedup < math.inf:
                by_phase[cell.head.phase].append(cell.speedup)
        return {phase: statistics.geometric_mean(values) for phase, values in by_phase.items()}


def flagged(comparison: Comparison) -> tuple[str, ...]:
    """Keys of the cells the screen calls improved or regressed, the ones to confirm."""
    return tuple(key for key, cell in comparison.cells.items() if cell.timing is not Timing.NEUTRAL)


@dataclass(frozen=True, slots=True)
class Gate:
    """Two-stage verdict: the screen, with each flagged cell's timing taken from its rerun.

    ``confirmation`` compares fresh rounds of the flagged cells only. Results and counts are
    deterministic, so they come from the screen alone.
    """

    screen: Comparison
    confirmation: Comparison

    def timing(self, key: str) -> Timing:
        screened = self.screen.cells[key].timing
        if screened is Timing.NEUTRAL:
            return screened
        confirmed = self.confirmation.cells.get(key)
        # A flagged cell the rerun could not measure keeps its screen verdict.
        return screened if confirmed is None else confirmed.timing

    def with_timing(self, timing: Timing) -> list[CellComparison]:
        return [cell for key, cell in self.screen.cells.items() if self.timing(key) is timing]


def chunks_measuring(
    keys: Iterable[str], chunk_runs: Mapping[int, Sequence[RawMeasurement]]
) -> list[int]:
    """Indices of the chunks whose measurements include any of ``keys``, ascending."""
    wanted = set(keys)
    return sorted(
        index
        for index, measurements in chunk_runs.items()
        if wanted.intersection(measurement_key(m) for m in measurements)
    )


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


@dataclass(frozen=True, slots=True)
class Passed:
    """No shared cell regressed or changed, over at least one shared cell."""

    cells: int


@dataclass(frozen=True, slots=True)
class Failed:
    """Keys of the shared cells that fail the gate, and the head runs that failed."""

    regressed: tuple[str, ...]
    changed: tuple[str, ...]
    count_increased: tuple[str, ...]
    head_failures: tuple[RunFailure, ...]


@dataclass(frozen=True, slots=True)
class NothingCompared:
    """No cell was measured on both sides, so the run says nothing about ``HEAD``."""

    only_base: tuple[str, ...]
    only_head: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SuiteNotImportable:
    """``ref``'s source lacks something the suite imports; ``error`` is what pytest raised."""

    side: Side
    ref: str
    error: str


type Outcome = Passed | Failed | NothingCompared | SuiteNotImportable
"""What a gate run ends in; only :class:`Passed` is a pass."""


def decide(gate: Gate, failures: Iterable[RunFailure]) -> Passed | Failed | NothingCompared:
    """The outcome of a measured gate; ``failures`` are the failed runs of every stage."""
    screen = gate.screen
    if not screen.cells:
        return NothingCompared(screen.only_base, screen.only_head)
    failed = Failed(
        regressed=tuple(cell.key for cell in gate.with_timing(Timing.REGRESSED)),
        changed=tuple(cell.key for cell in screen.changed),
        count_increased=tuple(cell.key for cell in screen.count_increased),
        head_failures=tuple(failure for failure in failures if failure.side is Side.HEAD),
    )
    if failed.regressed or failed.changed or failed.count_increased or failed.head_failures:
        return failed
    return Passed(len(screen.cells))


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


def _install_native(repo: Path, tree: Path) -> None:
    """Build ``tree`` as a wheel and unpack its ``torchalg/_rust*`` into ``tree/src/torchalg``.

    Trees without ``native/Cargo.toml`` are pure torch and left alone. The cargo target
    directory is shared with the current checkout so each side reuses compiled dependencies.
    """
    if not (tree / NATIVE_MANIFEST).is_file():
        return
    env = dict(os.environ, CARGO_TARGET_DIR=str(repo / "native" / "target"))
    # Cargo's fingerprint is mtime-based and path-independent in the shared target
    # directory: sources checked out before the other side's build would look fresh and
    # reuse its stale library. Touching them forces this side's own build.
    for source in (tree / "native").rglob("*"):
        if source.is_file() and "target" not in source.parts:
            source.touch()
    wheels = tree / "dist"
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(wheels), str(tree)],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
    )
    for wheel in wheels.glob("*.whl"):
        _extract_native(wheel, tree / "src")


def _extract_native(wheel: Path, src: Path) -> None:
    """Copy the wheel's ``torchalg/_rust*`` members (the compiled module) under ``src``."""
    with zipfile.ZipFile(wheel) as archive:
        members = [name for name in archive.namelist() if name.startswith(NATIVE_MEMBER_PREFIX)]
        archive.extractall(src, members)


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


def _run_chunk(
    repo: Path,
    tree: Path,
    result: Path,
    nodes: Sequence[str],
    pytest_args: Sequence[str],
    count: bool,
    profile: ExecutionProfile,
) -> int:
    env = _suite_env(tree) | profile_env(profile)
    env[OUTPUT_ENV] = str(result)
    if count:
        env[COUNT_ENV] = "1"
    with result.with_suffix(".log").open("w") as log:
        return _pytest(repo, env, [*nodes, *pytest_args], log).returncode


def _merge(chunks: Sequence[Path], merged: Path) -> list[RawMeasurement]:
    """Join one (side, round)'s chunk files into one result file ``compare`` can read."""
    payloads = [json.loads(path.read_text()) for path in chunks if path.exists()]
    measurements = [m for payload in payloads for m in payload["measurements"]]
    # Each chunk is its own process: its load, placement and thread peaks differ.
    environments = [payload["environment"] for payload in payloads]
    merged.write_text(
        json.dumps({"environments": environments, "measurements": measurements}, indent=2)
    )
    return measurements


@dataclass(frozen=True, slots=True)
class StageRun:
    """What one stage measured: per-side rounds, per-chunk measurements and failed runs."""

    runs: Mapping[Side, Sequence[Sequence[RawMeasurement]]]
    chunk_runs: Mapping[int, Sequence[RawMeasurement]]
    failures: Sequence[RunFailure]


NOTHING_RUN = StageRun(runs={side: [] for side in Side}, chunk_runs={}, failures=())


@dataclass(frozen=True, slots=True)
class Suite:
    """The checked-out refs and the pytest selection every stage runs against them."""

    repo: Path
    refs: Mapping[Side, str]
    trees: Mapping[Side, Path]
    pytest_args: Sequence[str]
    profile: ExecutionProfile


@dataclass(frozen=True, slots=True)
class Selection:
    """Node ids the pytest selection picks from the suite; empty when it matches none."""

    nodes: tuple[str, ...]


def _collect(suite: Suite, side: Side, paths: Sequence[str]) -> Selection | SuiteNotImportable:
    """Collect the selection from ``paths`` of the current suite against ``side``'s source."""
    listing = _pytest(
        suite.repo,
        _suite_env(suite.trees[side]),
        [*paths, "--collect-only", *suite.pytest_args],
        subprocess.PIPE,
    )
    lines = listing.stdout.splitlines()
    if listing.returncode not in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
        raised = [
            line.removeprefix(PYTEST_ERROR_PREFIX).strip()
            for line in lines
            if line.startswith(PYTEST_ERROR_PREFIX)
        ]
        error = "\n".join(raised or lines[-LOG_TAIL_LINES:])
        return SuiteNotImportable(side, suite.refs[side], error)
    return Selection(tuple(line for line in lines if line.startswith(f"{SUITE_DIR}/")))


def select(suite: Suite) -> Selection | SuiteNotImportable:
    """The head's selection, once both sources import every file that holds it."""
    head = _collect(suite, Side.HEAD, [SUITE_DIR])
    if isinstance(head, SuiteNotImportable) or not head.nodes:
        return head
    files = sorted({node.partition("::")[0] for node in head.nodes})
    base = _collect(suite, Side.BASE, files)
    return base if isinstance(base, SuiteNotImportable) else head


def _measure(
    suite: Suite, chunks: Sequence[Sequence[str]], rounds: int, directory: Path, count: bool
) -> StageRun:
    """Run every chunk ``rounds`` times per ref (``ABBA``) and merge the rounds per side."""
    chunk_dir = directory / "chunks"
    shutil.rmtree(chunk_dir, ignore_errors=True)
    chunk_dir.mkdir(parents=True)
    failures: list[RunFailure] = []
    for chunk_index, round_index, side in schedule(len(chunks), rounds):
        if round_index == 0 and side is Side.BASE:
            print(f"[{chunk_index + 1}/{len(chunks)}] {chunks[chunk_index][0]}", flush=True)
        result = chunk_dir / f"{side}-r{round_index}-c{chunk_index:04d}.json"
        exit_code = _run_chunk(
            suite.repo,
            suite.trees[side],
            result,
            chunks[chunk_index],
            suite.pytest_args,
            count,
            suite.profile,
        )
        if exit_code != 0:
            log = result.with_suffix(".log")
            failures.append(RunFailure(side, round_index, chunk_index, exit_code, log))
            print(f"[{side} {suite.refs[side]}] pytest exit {exit_code}: {log}", flush=True)

    runs = {
        side: [
            _merge(
                sorted(chunk_dir.glob(f"{side}-r{round_index}-c*.json")),
                directory / f"{side}-r{round_index}.json",
            )
            for round_index in range(rounds)
        ]
        for side in Side
    }
    chunk_runs = {
        index: [
            measurement
            for path in sorted(chunk_dir.glob(f"*-c{index:04d}.json"))
            for measurement in json.loads(path.read_text())["measurements"]
        ]
        for index in range(len(chunks))
    }
    return StageRun(runs=runs, chunk_runs=chunk_runs, failures=failures)


def _comparison(stage: StageRun, tolerance: Tolerance) -> Comparison:
    return compare(aggregate(stage.runs[Side.BASE]), aggregate(stage.runs[Side.HEAD]), tolerance)


def _print_table(title: str, cells: Sequence[CellComparison], verdicts: Sequence[str]) -> None:
    width = max((len(cell.key) for cell in cells), default=len(title))
    print(f"\n{title:<{width}}  {'base':>10}  {'head':>10}  {'speed-up':>8}  verdict")
    for cell, verdict in zip(cells, verdicts, strict=True):
        print(
            f"{cell.key:<{width}}  {cell.base.median:>10.6f}  {cell.head.median:>10.6f}"
            f"  {cell.speedup:>7.2f}x  {verdict}"
        )


def _print_report(gate: Gate, failures: Mapping[str, Sequence[RunFailure]], rounds: int) -> None:
    comparison = gate.screen
    cells = list(comparison.cells.values())
    _print_table("screen", cells, [cell.timing for cell in cells])
    rerun = [
        gate.confirmation.cells[key]
        for key in flagged(comparison)
        if key in gate.confirmation.cells
    ]
    if rerun:
        _print_table(
            "confirmation",
            rerun,
            [f"{comparison.cells[cell.key].timing} -> {cell.timing}" for cell in rerun],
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
    for stage, stage_failures in failures.items():
        for failure in stage_failures:
            print(
                f"pytest failed ({stage}): {failure.side} round {failure.round_index}"
                f" exit {failure.exit_code} (log {failure.log})"
            )

    print(f"\nsummary over {rounds} screen rounds, {len(cells)} shared cells")
    for phase, speedup in sorted(comparison.phase_speedups().items()):
        print(f"  geo-mean speed-up {phase}: {speedup:.3f}x")
    print(f"  flagged by the screen: {len(flagged(comparison))}, rerun: {len(rerun)}")
    for timing in Timing:
        print(f"  {timing} (confirmed): {len(gate.with_timing(timing))}")
    for label, group in (
        ("regressed", gate.with_timing(Timing.REGRESSED)),
        ("changed results", comparison.changed),
        ("count increases", comparison.count_increased),
    ):
        print(f"  {label}: {len(group)}")
        for cell in group:
            print(f"    {cell.key}")
    missing = len(comparison.only_base) + len(comparison.only_head)
    failed_runs = sum(len(stage_failures) for stage_failures in failures.values())
    print(f"  missing: {missing}  pytest failures: {failed_runs}")


def _verdict_line(outcome: Outcome) -> str:
    match outcome:
        case Passed(cells):
            return f"gate: PASS ({cells} shared cells)"
        case Failed(regressed, changed, count_increased, head_failures):
            return (
                f"gate: FAIL ({len(regressed)} regressed, {len(changed)} changed results,"
                f" {len(count_increased)} count increases, {len(head_failures)} failed head runs)"
            )
        case NothingCompared(only_base, only_head):
            return (
                "gate: FAIL (nothing compared: no cell was measured on both sides,"
                f" {len(only_base)} only on base, {len(only_head)} only on head)"
            )
        case SuiteNotImportable(side, ref, error):
            return f"gate: FAIL ({side} {ref} cannot import the suite)\n{error}"
        case _:
            assert_never(outcome)


@dataclass(frozen=True, slots=True)
class Rounds:
    """Rounds per ref of each stage."""

    screen: int
    confirm: int


def _run_gate(
    suite: Suite,
    chunks: Sequence[Sequence[str]],
    rounds: Rounds,
    tolerance: Tolerance,
    out_dir: Path,
    count: bool,
) -> Passed | Failed | NothingCompared:
    """Time the screen, rerun what it flags, print the report and decide."""
    benchmarks = sum(len(chunk) for chunk in chunks)
    print(f"{benchmarks} benchmarks in {len(chunks)} chunks x {rounds.screen} rounds x 2 refs")
    screen_run = _measure(suite, chunks, rounds.screen, out_dir / SCREEN_DIR, count)
    screen = _comparison(screen_run, tolerance)
    rerun = chunks_measuring(flagged(screen), screen_run.chunk_runs)
    confirm_run = NOTHING_RUN
    if rerun:
        print(
            f"confirming {len(flagged(screen))} flagged cells: {len(rerun)} chunks"
            f" x {rounds.confirm} rounds x 2 refs"
        )
        # Counts and results are deterministic, so the rerun only re-times.
        confirm_run = _measure(
            suite,
            [chunks[index] for index in rerun],
            rounds.confirm,
            out_dir / CONFIRM_DIR,
            count=False,
        )
    gate = Gate(screen=screen, confirmation=_comparison(confirm_run, tolerance))
    failures = {SCREEN_DIR: screen_run.failures, CONFIRM_DIR: confirm_run.failures}
    _print_report(gate, failures, rounds.screen)
    return decide(gate, [*screen_run.failures, *confirm_run.failures])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("base", help="baseline git ref")
    parser.add_argument("head", help="candidate git ref")
    parser.add_argument("-k", dest="keyword", help="pytest -k expression selecting cells")
    parser.add_argument("-m", dest="markers", help=f"marker expression, ANDed with {SUITE_MARKER}")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="screen rounds per ref")
    parser.add_argument(
        "--confirm-rounds",
        type=int,
        default=DEFAULT_CONFIRM_ROUNDS,
        help="rounds per ref rerun for every cell the screen calls improved or regressed",
    )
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
    parser.add_argument(
        "--threads",
        type=int,
        required=True,
        help="threads per pytest process: torch, rayon, OpenMP and every BLAS pool",
    )
    parser.add_argument(
        "--cpus",
        type=parse_cpu_list,
        help="cpu list to pin each process to (0-3,8); refused if it does not read back",
    )
    return parser


def _exit_on_sigterm(signum: int, _frame: object) -> None:
    raise SystemExit(128 + signum)


def main() -> None:
    # SIGTERM would otherwise skip the ``finally`` that removes the temporary worktrees.
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    args = _parser().parse_args()
    if min(args.rounds, args.confirm_rounds, args.chunk) < 1:
        raise SystemExit("--rounds, --confirm-rounds and --chunk must be at least 1")
    repo = Path(_git(Path.cwd(), "rev-parse", "--show-toplevel"))
    refs = {
        Side.BASE: _git(repo, "rev-parse", "--short", f"{args.base}^{{commit}}"),
        Side.HEAD: _git(repo, "rev-parse", "--short", f"{args.head}^{{commit}}"),
    }
    out_dir = repo / AB_DIR / f"{refs[Side.BASE]}-{refs[Side.HEAD]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    markers = SUITE_MARKER if args.markers is None else f"{SUITE_MARKER} and ({args.markers})"
    pytest_args = ["-m", markers, *(["-k", args.keyword] if args.keyword else [])]

    tolerance = Tolerance(args.threshold, args.min_time)
    try:
        placement = Unpinned(NO_CPUS_REQUESTED) if args.cpus is None else Pinned(args.cpus)
        profile = ExecutionProfile(threads=args.threads, placement=placement)
    except ValueError as error:
        raise SystemExit(f"--threads/--cpus: {error}") from error
    with _checkouts(repo, refs) as trees:
        for tree in trees.values():
            _install_native(repo, tree)
            _verify_import(repo, tree)
        suite = Suite(repo=repo, refs=refs, trees=trees, pytest_args=pytest_args, profile=profile)
        selection = select(suite)
        match selection:
            case SuiteNotImportable():
                outcome: Outcome = selection
            case Selection(nodes=()):
                raise SystemExit(f"no benchmark selected by {pytest_args}")
            case Selection(nodes=nodes):
                chunks = [nodes[i : i + args.chunk] for i in range(0, len(nodes), args.chunk)]
                rounds = Rounds(screen=args.rounds, confirm=args.confirm_rounds)
                outcome = _run_gate(suite, chunks, rounds, tolerance, out_dir, args.count)
            case _:
                assert_never(selection)

    print(f"\nresults in {out_dir}\n{_verdict_line(outcome)}")
    sys.exit(0 if args.no_fail or isinstance(outcome, Passed) else 1)


if __name__ == "__main__":
    main()
