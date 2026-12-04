"""Execution control: the thread cap holds or the run fails; placement is recorded as applied."""

from __future__ import annotations

import json
import os
import struct
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from benchmarks.execution import (
    CPUS_ENV,
    PARALLELISM_SLACK,
    THREAD_ENV_VARS,
    THREADS_ENV,
    ExecutionMismatch,
    ExecutionProfile,
    Pinned,
    ThreadPool,
    ThreadState,
    Unpinned,
    check_core_kinds,
    check_parallelism,
    check_threads,
    is_contended,
    profile_env,
    profile_from_env,
)
from benchmarks.machine import (
    CPU_SET_ENTRY_SIZE,
    Hybrid,
    Uniform,
    UnknownCoreKinds,
    core_kinds_from_classes,
    efficiency_classes,
    parse_cpu_list,
)

from benchmarks.ab import _merge
from tests.benchmarks.conftest import (
    ESCAPE_THE_CAP,
    REJECT_CHANGED_THREADS,
    START_AND_REPORT,
    ChildResult,
    RunChild,
)

FOUR = 4


@pytest.fixture
def pinned_four() -> ExecutionProfile:
    return ExecutionProfile(threads=FOUR, placement=Pinned((0, 1, 2, 3)))


@pytest.fixture
def capped_state() -> ThreadState:
    return ThreadState(
        intra=FOUR, interop=1, pools=(ThreadPool("openblas", FOUR), ThreadPool("openmp", FOUR))
    )


# Profile values


@pytest.mark.parametrize("threads", [0, -1])
def test_profile_refuses_a_non_positive_thread_count(threads: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        ExecutionProfile(threads=threads, placement=Unpinned("none"))


def test_profile_refuses_fewer_cpus_than_threads() -> None:
    with pytest.raises(ValueError, match="cpus"):
        ExecutionProfile(threads=FOUR, placement=Pinned((0, 1)))


@pytest.mark.parametrize("cpus", [(), (1, 1), (2, 1), (-1,)])
def test_pinned_refuses_an_empty_unsorted_or_negative_cpu_set(cpus: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="cpus"):
        Pinned(cpus)


@pytest.mark.parametrize(
    ("text", "cpus"), [("0", (0,)), ("0-3", (0, 1, 2, 3)), ("4,0-1,8", (0, 1, 4, 8))]
)
def test_parse_cpu_list_reads_the_linux_cpu_list_format(text: str, cpus: tuple[int, ...]) -> None:
    assert parse_cpu_list(text) == cpus


@pytest.mark.parametrize("text", ["", "a", "3-1", "1,1"])
def test_parse_cpu_list_refuses_malformed_lists(text: str) -> None:
    with pytest.raises(ValueError):
        parse_cpu_list(text)


def test_profile_env_caps_every_blas_and_openmp_pool(pinned_four: ExecutionProfile) -> None:
    env = profile_env(pinned_four)
    assert all(env[name] == str(FOUR) for name in THREAD_ENV_VARS)
    assert env[THREADS_ENV] == str(FOUR)
    assert env[CPUS_ENV] == "0,1,2,3"


def test_profile_round_trips_through_the_child_environment(
    pinned_four: ExecutionProfile, unpinned_profile: ExecutionProfile
) -> None:
    assert profile_from_env(profile_env(pinned_four)) == pinned_four
    assert profile_from_env(profile_env(unpinned_profile)).threads == unpinned_profile.threads
    assert isinstance(profile_from_env(profile_env(unpinned_profile)).placement, Unpinned)


@pytest.mark.parametrize("env", [{}, {THREADS_ENV: "four"}, {THREADS_ENV: "0"}])
def test_profile_from_env_refuses_a_missing_or_invalid_thread_count(env: Mapping[str, str]) -> None:
    with pytest.raises(ValueError, match=THREADS_ENV):
        profile_from_env(env)


# Verification


def test_matching_thread_state_passes(
    pinned_four: ExecutionProfile, capped_state: ThreadState
) -> None:
    check_threads(pinned_four, capped_state)


@pytest.mark.parametrize(
    "state",
    [
        ThreadState(intra=FOUR + 1, interop=1, pools=()),
        ThreadState(intra=FOUR, interop=2, pools=()),
        ThreadState(intra=FOUR, interop=1, pools=(ThreadPool("openblas", FOUR + 1),)),
    ],
    ids=["torch-intra", "torch-interop", "blas-pool"],
)
def test_a_thread_state_off_the_profile_is_refused(
    pinned_four: ExecutionProfile, state: ThreadState
) -> None:
    with pytest.raises(ExecutionMismatch):
        check_threads(pinned_four, state)


def test_parallelism_within_the_cap_passes() -> None:
    check_parallelism(threads=FOUR, cpu_s=FOUR * 1.0, wall_s=1.0)


def test_parallelism_beyond_the_cap_is_refused() -> None:
    with pytest.raises(ExecutionMismatch, match="parallelism"):
        check_parallelism(threads=FOUR, cpu_s=FOUR + PARALLELISM_SLACK + 0.1, wall_s=1.0)


def test_a_window_too_short_to_measure_is_not_gated() -> None:
    check_parallelism(threads=1, cpu_s=1e-3, wall_s=1e-4)


@pytest.mark.parametrize(
    ("before", "after", "contended"), [(0.5, 4.2, False), (5.5, 1.0, True), (0.1, 6.0, True)]
)
def test_load_above_the_requested_threads_marks_a_chunk_contended(
    before: float, after: float, contended: bool
) -> None:
    assert is_contended(FOUR, before, after) is contended


# Core kinds


def _cpu_set_entry(cpu: int, efficiency_class: int) -> bytes:
    header = struct.pack("<II", CPU_SET_ENTRY_SIZE, 0)
    body = struct.pack("<IHBBBBB", 256 + cpu, 0, cpu, cpu, 0, 0, efficiency_class)
    return (header + body).ljust(CPU_SET_ENTRY_SIZE, b"\0")


@pytest.fixture
def hybrid_cpu_sets() -> bytes:
    return b"".join(_cpu_set_entry(cpu, 1 if cpu < 2 else 0) for cpu in range(4))


def test_windows_cpu_sets_parse_to_efficiency_classes(hybrid_cpu_sets: bytes) -> None:
    assert efficiency_classes(hybrid_cpu_sets) == {0: 1, 1: 1, 2: 0, 3: 0}


def test_core_kinds_from_classes() -> None:
    assert core_kinds_from_classes({0: 1, 1: 1, 2: 0}) == Hybrid(frozenset({0, 1}))
    assert core_kinds_from_classes({0: 0, 1: 0}) == Uniform()


def test_pinning_an_efficiency_core_on_a_hybrid_machine_is_refused() -> None:
    performance = Hybrid(frozenset({0, 1}))
    check_core_kinds(Pinned((0, 1)), performance)
    check_core_kinds(Pinned((0, 2)), Uniform())
    check_core_kinds(Pinned((0, 2)), UnknownCoreKinds("no source"))
    with pytest.raises(ExecutionMismatch, match="efficiency"):
        check_core_kinds(Pinned((0, 2)), performance)


# Child processes


def test_a_child_applies_and_records_the_profile(
    run_child: RunChild,
    unpinned_profile: ExecutionProfile,
    manifest_of: Callable[[ChildResult], Mapping[str, object]],
) -> None:
    manifest = manifest_of(run_child(unpinned_profile, START_AND_REPORT))
    assert manifest["requested_p"] == 1
    assert manifest["placement"] == {"kind": "unpinned", "reason": "no --cpus requested"}
    assert manifest["torch_threads"] == {"intra": 1, "interop": 1}
    pools = manifest["threadpool_info"]
    assert isinstance(pools, list)
    assert pools
    assert all(pool["num_threads"] <= 1 for pool in pools)
    for key in (
        "os_threads_peak",
        "platform",
        "cpu_model",
        "governor",
        "turbo",
        "load_before",
        "load_after",
        "contended",
        "torchalg_commit",
        "torchalg_dirty",
        "native_build",
        "versions",
        "core_kinds",
        "affinity",
    ):
        assert key in manifest


@pytest.mark.skipif(sys.platform != "linux", reason="pins a real CPU; Linux only")
def test_a_linux_child_pins_and_reads_back_its_cpus(
    run_child: RunChild, manifest_of: Callable[[ChildResult], Mapping[str, object]]
) -> None:
    cpu = min(os.sched_getaffinity(0))
    profile = ExecutionProfile(threads=1, placement=Pinned((cpu,)))
    manifest = manifest_of(run_child(profile, START_AND_REPORT))
    assert manifest["placement"] == {"kind": "pinned", "cpus": [cpu]}
    assert manifest["affinity"] == [cpu]


@pytest.mark.skipif((os.cpu_count() or 1) < 3, reason="needs cores to escape onto")
def test_a_call_escaping_the_cap_is_refused(
    run_child: RunChild, unpinned_profile: ExecutionProfile
) -> None:
    result = run_child(unpinned_profile, ESCAPE_THE_CAP)
    assert result.returncode == 0, result.stderr
    assert "refused:" in result.stdout


def test_a_child_whose_threads_changed_is_refused(
    run_child: RunChild, unpinned_profile: ExecutionProfile
) -> None:
    result = run_child(unpinned_profile, REJECT_CHANGED_THREADS)
    assert result.returncode == 0, result.stderr
    assert "refused:" in result.stdout


# ab merge


@pytest.fixture
def chunk_files(tmp_path: Path) -> list[Path]:
    paths = []
    for index in range(2):
        path = tmp_path / f"head-r0-c{index:04d}.json"
        path.write_text(json.dumps({"environment": {"chunk": index}, "measurements": []}))
        paths.append(path)
    return paths


def test_merge_keeps_every_chunk_environment(chunk_files: list[Path], tmp_path: Path) -> None:
    merged = tmp_path / "head-r0.json"
    _merge(chunk_files, merged)
    environments = json.loads(merged.read_text())["environments"]
    assert [env["chunk"] for env in environments] == [0, 1]
