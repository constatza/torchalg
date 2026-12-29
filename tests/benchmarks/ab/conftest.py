"""Two rounds per side of recorded result files, written and reloaded as ``benchmarks.ab`` does.

Each cell exercises one verdict: a clear speed-up, a clear slow-down, a slow-down inside the
round-to-round noise, a slow-down whose separated rounds are closer than the threshold, a 5x
slow-down below the time floor, a 15 % gap smaller than the base side's own scatter, a changed iteration count, a launch-count increase, and cells that only
one side measured.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from benchmarks.cost.recorder import OpCounts
from benchmarks.execution import ExecutionProfile
from benchmarks.harness import Level, Measurement, Params, ParamValue, ResultSink

from benchmarks.ab import RunFailure, Side, Suite, Tolerance
from benchmarks.compare import RawMeasurement, load_measurements

CELL: Params = {"n": 100, "nnz": 460, "format": "csr", "matrix": "lap2d-n100"}
TOLERANCE = Tolerance(threshold=0.05, min_time_s=1e-3)


@dataclass(frozen=True, slots=True)
class Series:
    """One cell's per-round medians on one side plus the outputs every round reports."""

    name: str
    medians: tuple[float, ...]
    extra: Mapping[str, ParamValue] = field(default_factory=dict)
    counts: OpCounts | None = None


BASE = (
    Series("amg.setup", (1.0, 1.2)),
    Series("amg.solve", (0.1, 0.1)),
    Series("amg.apply", (0.010, 0.012)),
    Series("jacobi.apply", (1e-5, 1e-5)),
    Series("amg_gs.solve", (0.100, 0.102)),
    Series("amg_gs.setup", (0.30, 0.60)),
    Series("ic0.solve", (0.05, 0.05), extra={"iterations": 10, "converged": 1}),
    Series("jacobi.setup", (0.01, 0.01), counts=OpCounts(10, 80, 3, 0)),
    Series("old.setup", (0.3, 0.3)),
)
HEAD = (
    Series("amg.setup", (0.5, 0.6)),
    Series("amg.solve", (0.2, 0.21)),
    Series("amg.apply", (0.0108, 0.0125)),
    Series("jacobi.apply", (5e-5, 5e-5)),
    Series("amg_gs.solve", (0.104, 0.112)),
    Series("amg_gs.setup", (0.25, 0.26)),
    Series(
        "ic0.solve",
        (0.05, 0.05),
        extra={"iterations": 11, "converged": 1, "residual_true": 1e-9},
    ),
    Series("jacobi.setup", (0.01, 0.01), counts=OpCounts(10, 80, 4, 0)),
    Series("pod2g.setup", (0.4, 0.4)),
)

# Confirmation rounds of the two cells the screen flags: the speed-up holds, the slow-down
# was noise (the rounds overlap).
CONFIRM_BASE = (
    Series("amg.setup", (1.0, 1.05, 1.1)),
    Series("amg.solve", (0.10, 0.11, 0.12)),
)
CONFIRM_HEAD = (
    Series("amg.setup", (0.5, 0.52, 0.55)),
    Series("amg.solve", (0.105, 0.11, 0.115)),
)


@pytest.fixture
def tolerance() -> Tolerance:
    return TOLERANCE


@pytest.fixture
def cell_key() -> Callable[[str], str]:
    """The measurement key of a measurement name on :data:`CELL`."""
    return lambda name: f"algorithm:{name}[format=csr,matrix=lap2d-n100,n=100,nnz=460]@cpu/float64"


def _rounds(series: tuple[Series, ...], directory: Path) -> list[list[RawMeasurement]]:
    rounds = len(series[0].medians)
    runs: list[list[RawMeasurement]] = []
    for index in range(rounds):
        sink = ResultSink()
        for cell in series:
            sink.add(
                Measurement(
                    level=Level.ALGORITHM,
                    name=cell.name,
                    params=CELL,
                    device="cpu",
                    dtype="float64",
                    median_s=cell.medians[index],
                    min_s=cell.medians[index],
                    runs=1,
                    extra=cell.extra,
                    counts=cell.counts,
                )
            )
        path = directory / f"r{index}.json"
        sink.write(path)
        runs.append(load_measurements(path))
    return runs


@pytest.fixture
def base_runs(tmp_path: Path) -> list[list[RawMeasurement]]:
    directory = tmp_path / "base"
    directory.mkdir()
    return _rounds(BASE, directory)


@pytest.fixture
def head_runs(tmp_path: Path) -> list[list[RawMeasurement]]:
    directory = tmp_path / "head"
    directory.mkdir()
    return _rounds(HEAD, directory)


@pytest.fixture
def confirm_base_runs(tmp_path: Path) -> list[list[RawMeasurement]]:
    directory = tmp_path / "confirm-base"
    directory.mkdir()
    return _rounds(CONFIRM_BASE, directory)


@pytest.fixture
def confirm_head_runs(tmp_path: Path) -> list[list[RawMeasurement]]:
    directory = tmp_path / "confirm-head"
    directory.mkdir()
    return _rounds(CONFIRM_HEAD, directory)


@pytest.fixture
def failed_runs() -> dict[Side, RunFailure]:
    """One failed pytest run per side."""
    return {
        side: RunFailure(side, round_index=0, chunk_index=0, exit_code=1, log=Path(f"{side}.log"))
        for side in Side
    }


TOY_BENCHMARK = """
import pytest
from toylib.depth import LEVELS

@pytest.mark.benchmark
def test_toy():
    assert LEVELS
"""


@pytest.fixture
def toy_suite(tmp_path: Path, unpinned_profile: ExecutionProfile) -> Suite:
    """A one-benchmark suite importing ``toylib.depth``, which only the head source has."""
    trees = {side: tmp_path / side for side in Side}
    for tree in trees.values():
        package = tree / "src" / "toylib"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
    _write_toy_depth(trees[Side.HEAD])
    repo = tmp_path / "repo"
    (repo / "benchmarks").mkdir(parents=True)
    (repo / "benchmarks" / "bench_toy.py").write_text(TOY_BENCHMARK, encoding="utf-8")
    (repo / "pytest.ini").write_text(
        "[pytest]\npython_files = bench_*.py\nmarkers = benchmark: timed\n", encoding="utf-8"
    )
    return Suite(
        repo=repo,
        refs={Side.BASE: "aaaaaaa", Side.HEAD: "bbbbbbb"},
        trees=trees,
        pytest_args=("-m", "benchmark"),
        profile=unpinned_profile,
    )


@pytest.fixture
def toy_depth_on_base(toy_suite: Suite) -> None:
    """Give the base source the module the toy suite imports."""
    _write_toy_depth(toy_suite.trees[Side.BASE])


def _write_toy_depth(tree: Path) -> None:
    (tree / "src" / "toylib" / "depth.py").write_text("LEVELS = 3\n", encoding="utf-8")
