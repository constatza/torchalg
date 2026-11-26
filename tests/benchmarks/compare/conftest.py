"""Fixtures for the break-even report of ``benchmarks.compare``: a small recorded result file."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from benchmarks.cost.recorder import OpCounts
from benchmarks.harness import Level, Measurement, Params, ResultSink

CELL: Params = {"n": 100, "nnz": 460, "format": "csr", "matrix": "lap2d-n100"}
UNBASELINED_CELL: Params = {"n": 64, "nnz": 1000, "format": "csr", "matrix": "box3d-n64"}


def _measurement(name: str, params: Params, median_s: float) -> Measurement:
    return Measurement(
        level=Level.ALGORITHM,
        name=name,
        params=params,
        device="cpu",
        dtype="float64",
        median_s=median_s,
        min_s=median_s,
        runs=1,
    )


@pytest.fixture
def result_file(tmp_path: Path) -> Path:
    """One run: Jacobi and AMG with both phases, IC(0) without a solve, a cell with no Jacobi."""
    sink = ResultSink()
    for name, params, median_s in (
        ("jacobi.setup", CELL, 0.0),
        ("jacobi.solve", CELL, 0.1),
        ("amg.setup", CELL, 0.25),
        ("amg.apply", CELL, 0.001),
        ("amg.solve", CELL, 0.02),
        ("ic0.setup", CELL, 0.05),
        ("amg.setup", UNBASELINED_CELL, 0.25),
        ("amg.solve", UNBASELINED_CELL, 0.02),
    ):
        sink.add(_measurement(name, params, median_s))
    path = tmp_path / "run.json"
    sink.write(path)
    return path


@pytest.fixture
def amg_cell_label() -> str:
    """Break-even label of the baselined AMG cell: its key with the phase dropped."""
    return "algorithm:amg[format=csr,matrix=lap2d-n100,n=100,nnz=460]@cpu/float64"


def _write(path: Path, measurements: list[Measurement]) -> Path:
    sink = ResultSink()
    for measurement in measurements:
        sink.add(measurement)
    sink.write(path)
    return path


@pytest.fixture
def counted_before(tmp_path: Path) -> Path:
    """A run whose setup and solve carry counts and whose apply does not."""
    return _write(
        tmp_path / "before.json",
        [
            replace(_measurement("amg.setup", CELL, 0.2), counts=OpCounts(100, 800, 10, 2)),
            replace(_measurement("amg.solve", CELL, 0.1), counts=OpCounts(50, 400, 5, 1)),
            _measurement("amg.apply", CELL, 0.01),
        ],
    )


@pytest.fixture
def counted_after(tmp_path: Path) -> Path:
    """The same cells: setup does less work, solve is unchanged, apply now carries counts."""
    return _write(
        tmp_path / "after.json",
        [
            replace(_measurement("amg.setup", CELL, 0.1), counts=OpCounts(100, 640, 7, 0)),
            replace(_measurement("amg.solve", CELL, 0.1), counts=OpCounts(50, 400, 5, 1)),
            replace(_measurement("amg.apply", CELL, 0.01), counts=OpCounts(5, 40, 1, 0)),
        ],
    )


@pytest.fixture
def counted_setup_key() -> str:
    return "algorithm:amg.setup[format=csr,matrix=lap2d-n100,n=100,nnz=460]@cpu/float64"


@pytest.fixture
def counted_solve_key() -> str:
    return "algorithm:amg.solve[format=csr,matrix=lap2d-n100,n=100,nnz=460]@cpu/float64"
