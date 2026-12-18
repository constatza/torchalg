"""POD fit data reaches every benchmark through ``registry.pod_snapshots`` alone."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from benchmarks.algorithms import registry
from benchmarks.algorithms import snapshots as snapshots_module
from benchmarks.algorithms.snapshots import make_snapshots
from benchmarks.cases import MatrixCase

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCHMARKS = REPO_ROOT / "benchmarks"
SNAPSHOTS_MODULE = "benchmarks.algorithms.snapshots"
SNAPSHOTS_NAME = "snapshots"
"""Final segment of the recipes' module, as a relative import or a package attribute names it."""
ALGORITHMS_PACKAGE = "benchmarks.algorithms"
ALLOWED = {BENCHMARKS / "algorithms" / "registry.py", BENCHMARKS / "algorithms" / "snapshots.py"}
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def fresh_cache() -> Iterator[None]:
    """Each test starts and leaves the process-wide POD cache empty."""
    registry.POD_SNAPSHOT_CACHE.clear()
    yield
    registry.POD_SNAPSHOT_CACHE.clear()


@pytest.fixture
def import_scan_cases() -> list[tuple[str, bool, str]]:
    """``(source, imports_snapshots, label)`` for the scanner, in memory, no files."""
    return [
        ("from benchmarks.algorithms.snapshots import make_snapshots\n", True, "absolute from"),
        ("import benchmarks.algorithms.snapshots\n", True, "absolute import"),
        ("from .snapshots import make_snapshots\n", True, "relative from module"),
        ("from . import snapshots\n", True, "relative from package"),
        ("from benchmarks import algorithms\nx = algorithms.snapshots\n", True, "package attr"),
        ("from benchmarks import algorithms as algo\nx = algo.snapshots\n", True, "renamed pkg"),
        ("import benchmarks.algorithms as algo\nx = algo.snapshots\n", True, "module alias attr"),
        ("x = benchmarks.algorithms.snapshots\n", True, "qualified attribute"),
        ("from benchmarks import algorithms\nx = algorithms.registry\n", False, "other module"),
        ("from benchmarks.algorithms import registry\n", False, "registry only"),
        ("from benchmarks.cases import MatrixCase\nsnapshots = 1\n", False, "unrelated name"),
    ]


def _dotted(node: ast.expr) -> str | None:
    """``a.b.c`` for a chain of names and attributes, else ``None``."""
    match node:
        case ast.Name(id=name):
            return name
        case ast.Attribute(value=value, attr=attr):
            prefix = _dotted(value)
            return None if prefix is None else f"{prefix}.{attr}"
        case _:
            return None


def _imports_snapshots(source: str) -> bool:
    """Whether ``source`` reaches the recipes module through any import or attribute spelling."""
    tree = ast.parse(source)
    package_names = {ALGORITHMS_PACKAGE}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module == SNAPSHOTS_MODULE:
                return True
            if node.level >= 1 and node.module == SNAPSHOTS_NAME:
                return True
            if (
                node.level >= 1
                and node.module is None
                and any(alias.name == SNAPSHOTS_NAME for alias in node.names)
            ):
                return True
            if node.level == 0 and node.module == "benchmarks":
                package_names.update(
                    alias.asname or alias.name for alias in node.names if alias.name == "algorithms"
                )
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == SNAPSHOTS_MODULE:
                    return True
                if alias.name == ALGORITHMS_PACKAGE and alias.asname:
                    package_names.add(alias.asname)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == SNAPSHOTS_NAME
            and _dotted(node.value) in package_names | {"benchmarks"}
        ):
            return True
    return False


def test_scanner_recognises_each_spelling(import_scan_cases: list[tuple[str, bool, str]]) -> None:
    """The scanner flags every import and attribute spelling of the recipes, and no other."""
    mismatches = [
        label
        for source, expected, label in import_scan_cases
        if _imports_snapshots(source) != expected
    ]
    assert mismatches == []


def test_only_registry_imports_snapshots() -> None:
    """Benchmark modules other than the registry and the recipes never import the recipes."""
    scanned = [p for p in BENCHMARKS.rglob("*.py") if "tmp" not in p.relative_to(BENCHMARKS).parts]
    offenders = sorted(
        str(p.relative_to(REPO_ROOT))
        for p in scanned
        if p not in ALLOWED and _imports_snapshots(p.read_text(encoding="utf-8"))
    )
    assert offenders == []


def test_pod_snapshots_equals_make_snapshots(solution_case: MatrixCase) -> None:
    expected = make_snapshots(solution_case, torch.float64, CPU).snapshots
    torch.testing.assert_close(
        registry.pod_snapshots(solution_case, torch.float64, CPU), expected, rtol=0, atol=0
    )


def test_pod_snapshots_is_memoized(solution_case: MatrixCase) -> None:
    first = registry.pod_snapshots(solution_case, torch.float64, CPU)
    assert registry.pod_snapshots(solution_case, torch.float64, CPU) is first


def test_dropped_rows_raise(monkeypatch: pytest.MonkeyPatch, solution_case: MatrixCase) -> None:
    """A short snapshot block would silently shrink the POD basis, so it is refused."""
    monkeypatch.setattr(snapshots_module, "SOLUTION_KEEP_RESIDUAL", 1e-30)
    with pytest.raises(RuntimeError, match=rf"{solution_case.id}.*dropped"):
        registry.pod_snapshots(solution_case, torch.float64, CPU)
