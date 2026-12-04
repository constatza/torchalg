"""Fixtures for ``benchmarks.execution``: execution profiles and a child-process runner.

Applying a profile changes process-wide state that cannot be undone
(``torch.set_num_interop_threads`` is allowed once, the CPU affinity mask), so every test
that applies one runs it in a fresh child interpreter, as ``benchmarks.ab`` does.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from benchmarks.execution import ExecutionProfile, Unpinned, profile_env

REPO_ROOT = Path(__file__).resolve().parents[2]
CHILD_TIMEOUT_S = 120
SINGLE_THREAD = 1

type ChildResult = subprocess.CompletedProcess[str]
type RunChild = Callable[[ExecutionProfile, str], ChildResult]


@pytest.fixture
def unpinned_profile() -> ExecutionProfile:
    return ExecutionProfile(threads=SINGLE_THREAD, placement=Unpinned("no --cpus requested"))


def _child_env(profile: ExecutionProfile) -> Mapping[str, str]:
    base = {key: value for key, value in os.environ.items() if not key.startswith("TORCHALG_")}
    base["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), *filter(None, [base.get("PYTHONPATH")])])
    return {**base, **profile_env(profile)}


@pytest.fixture
def run_child() -> RunChild:
    """Run ``body`` (Python source) in a child launched with ``profile``'s environment."""

    def _run(profile: ExecutionProfile, body: str) -> ChildResult:
        return subprocess.run(
            [sys.executable, "-c", body],
            env=_child_env(profile),
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=CHILD_TIMEOUT_S,
            check=False,
        )

    return _run


START_AND_REPORT = """
import json, os
from benchmarks.execution import profile_from_env, start
session = start(profile_from_env(os.environ))
print(json.dumps(session.finish(), default=str))
"""

ESCAPE_THE_CAP = """
import os, torch
from benchmarks.execution import ExecutionMismatch, profile_from_env, start
session = start(profile_from_env(os.environ))
matrix = torch.rand(1500, 1500, dtype=torch.float64)
try:
    with session.monitor():
        torch.set_num_threads(os.cpu_count())
        for _ in range(40):
            matrix @ matrix
except ExecutionMismatch as error:
    print("refused:", error)
"""

REJECT_CHANGED_THREADS = """
import os, torch
from benchmarks.execution import ExecutionMismatch, profile_from_env, start
session = start(profile_from_env(os.environ))
torch.set_num_threads(2)
try:
    session.finish()
except ExecutionMismatch as error:
    print("refused:", error)
"""


@pytest.fixture
def manifest_of() -> Callable[[ChildResult], Mapping[str, object]]:
    def _parse(result: ChildResult) -> Mapping[str, object]:
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout.strip().splitlines()[-1])

    return _parse
