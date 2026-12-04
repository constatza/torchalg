"""Benchmark execution control: every timed cell runs on exactly ``p`` threads, or fails.

A run declares an :class:`ExecutionProfile`: a thread count ``p`` and a placement. The
parent (``benchmarks.ab``) launches each pytest child with :func:`profile_env`, which caps
OpenMP, MKL and OpenBLAS at ``p`` before any library loads. The child's session fixture
calls :func:`start`: one inter-op thread, ``p`` intra-op threads (the native rayon pools
are sized from ``torch.get_num_threads()``, so they follow), ``threadpoolctl`` limits on
every BLAS/OpenMP copy loaded by numpy, scipy and pyamg, then the placement.

Nothing is detected or defaulted: the child verifies what it applied and raises
:class:`ExecutionMismatch` when it differs, so a wrong number is never recorded.

- Pools: every ``threadpool_info()`` entry at most ``p``; torch intra-op ``p``, inter-op 1.
  Checked after start and again when the session ends.
- Parallelism: process CPU time over wall time of each timed call at most
  ``p + PARALLELISM_SLACK``. OS thread *counts* cannot gate this: each runtime keeps its
  own idle pool (two OpenBLAS copies, libgomp, rayon), so a correctly capped child holds
  about ``5p`` threads while never running more than ``p`` at once. The peak count is
  recorded as ``os_threads_peak``.
- Placement: :class:`Pinned` cpus are applied to every thread and must read back exactly;
  where the platform has no affinity API (macOS) the run records :class:`Unpinned` with the
  reason and continues. A pinned efficiency core on a hybrid CPU is refused.
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import psutil
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from benchmarks import machine
from benchmarks.machine import CoreKinds, Hybrid, parse_cpu_list

THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
"""Read once when each runtime loads, so the parent sets them before the child starts."""
THREADS_ENV = "TORCHALG_BENCH_THREADS"
"""The profile's thread count ``p``; required by the benchmark session."""
CPUS_ENV = "TORCHALG_BENCH_CPUS"
"""The profile's cpu list (``0-3,8``); empty means unpinned."""
INTEROP_THREADS = 1
"""Torch inter-op pool size: cells are single-stream, so a larger pool only adds threads."""
LIMITED_MODULES = ("numpy", "scipy", "pyamg")
"""Imported before ``threadpool_limits`` so every BLAS copy they load is already visible."""
PARALLELISM_SLACK = 0.5
"""Cores of CPU time per wall second allowed above ``p``: Python, the monitor and timer
ticks. An escape onto another pool adds at least one whole core."""
MIN_GATED_WALL_S = 0.25
"""Shorter windows are recorded but not gated: Windows CPU time ticks at 15.6 ms."""
CONTENDED_EXTRA_LOAD = 1.0
"""A chunk is ``contended`` when the 1-minute load exceeds its own ``p`` by this much."""
NO_CPUS_REQUESTED = "no --cpus requested"
NO_AFFINITY_API = "no affinity API"


class ExecutionMismatch(RuntimeError):
    """The process does not run as its profile requires; nothing it timed may be recorded."""


@dataclass(frozen=True, slots=True)
class Pinned:
    """Every thread of the process restricted to ``cpus`` (ascending, distinct, non-negative)."""

    cpus: tuple[int, ...]

    def __post_init__(self) -> None:
        """Refuse an empty, unsorted, repeated or negative cpu set."""
        if not self.cpus or self.cpus[0] < 0:
            raise ValueError(f"cpus must be non-empty and non-negative, got {self.cpus}")
        if any(low >= high for low, high in zip(self.cpus, self.cpus[1:], strict=False)):
            raise ValueError(f"cpus must be strictly ascending, got {self.cpus}")


@dataclass(frozen=True, slots=True)
class Unpinned:
    """No placement applied, and why."""

    reason: str


type Placement = Pinned | Unpinned


@dataclass(frozen=True, slots=True)
class ExecutionProfile:
    """``threads`` per process and where they may run."""

    threads: int
    placement: Placement

    def __post_init__(self) -> None:
        """Refuse a non-positive count, or fewer pinned cpus than threads."""
        if self.threads < 1:
            raise ValueError(f"threads must be positive, got {self.threads}")
        if isinstance(self.placement, Pinned) and len(self.placement.cpus) < self.threads:
            raise ValueError(
                f"{self.threads} threads on {len(self.placement.cpus)} cpus would oversubscribe"
            )


def profile_env(profile: ExecutionProfile) -> dict[str, str]:
    """Child environment entries that cap every pool and carry the profile."""
    threads = str(profile.threads)
    match profile.placement:
        case Pinned(cpus):
            cpu_list = ",".join(map(str, cpus))
        case Unpinned():
            cpu_list = ""
    return {**dict.fromkeys(THREAD_ENV_VARS, threads), THREADS_ENV: threads, CPUS_ENV: cpu_list}


def profile_from_env(env: Mapping[str, str]) -> ExecutionProfile:
    """Parse the profile a child was launched with; a missing or bad count is refused."""
    raw = env.get(THREADS_ENV, "")
    if not raw.isdecimal() or int(raw) < 1:
        raise ValueError(f"{THREADS_ENV} must be a positive thread count, got {raw!r}")
    cpus = env.get(CPUS_ENV, "")
    placement = Pinned(parse_cpu_list(cpus)) if cpus else Unpinned(NO_CPUS_REQUESTED)
    return ExecutionProfile(threads=int(raw), placement=placement)


@dataclass(frozen=True, slots=True)
class ThreadPool:
    """One loaded BLAS/OpenMP runtime and its thread count."""

    api: str
    threads: int


@dataclass(frozen=True, slots=True)
class ThreadState:
    """Torch's intra- and inter-op pool sizes and every loaded BLAS/OpenMP pool."""

    intra: int
    interop: int
    pools: tuple[ThreadPool, ...]


def observe_threads() -> ThreadState:
    return ThreadState(
        intra=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(),
        pools=tuple(
            ThreadPool(info["internal_api"], info["num_threads"]) for info in threadpool_info()
        ),
    )


def check_threads(profile: ExecutionProfile, state: ThreadState) -> None:
    p = profile.threads
    problems = [
        *([f"torch intra-op threads {state.intra} != {p}"] if state.intra != p else []),
        *(
            [f"torch inter-op threads {state.interop} != {INTEROP_THREADS}"]
            if state.interop != INTEROP_THREADS
            else []
        ),
        *(
            f"{pool.api} pool has {pool.threads} > {p} threads"
            for pool in state.pools
            if pool.threads > p
        ),
    ]
    if problems:
        raise ExecutionMismatch("; ".join(problems))


def check_parallelism(threads: int, cpu_s: float, wall_s: float) -> None:
    """Refuse a window that kept more than ``threads`` cores busy on average."""
    if wall_s < MIN_GATED_WALL_S:
        return
    parallelism = cpu_s / wall_s
    if parallelism > threads + PARALLELISM_SLACK:
        raise ExecutionMismatch(
            f"parallelism {parallelism:.2f} exceeds {threads} threads + {PARALLELISM_SLACK}"
        )


def is_contended(threads: int, load_before: float, load_after: float) -> bool:
    return max(load_before, load_after) > threads + CONTENDED_EXTRA_LOAD


def read_affinity() -> list[int] | None:
    if sys.platform == "linux":
        return sorted(os.sched_getaffinity(0))
    process = psutil.Process()
    if not hasattr(process, "cpu_affinity"):
        return None
    return sorted(process.cpu_affinity())


def _pin_linux(cpus: Sequence[int]) -> set[frozenset[int]]:
    """Pin every existing thread (``sched_setaffinity`` is per thread); return the masks read."""
    masks: set[frozenset[int]] = set()
    for task in os.listdir("/proc/self/task"):
        try:
            os.sched_setaffinity(int(task), cpus)
            masks.add(frozenset(os.sched_getaffinity(int(task))))
        except ProcessLookupError:  # the thread exited since the listing
            continue
    return masks


def apply_placement(requested: Placement) -> Placement:
    """Apply ``requested``; a pin that does not read back exactly is refused."""
    match requested:
        case Unpinned():
            return requested
        case Pinned(cpus):
            if sys.platform == "linux":
                masks = _pin_linux(cpus)
            else:
                process = psutil.Process()
                if not hasattr(process, "cpu_affinity"):
                    return Unpinned(NO_AFFINITY_API)
                process.cpu_affinity(list(cpus))
                masks = {frozenset(process.cpu_affinity())}
            if masks != {frozenset(cpus)}:
                raise ExecutionMismatch(f"requested cpus {list(cpus)}, read back {masks}")
            return requested


def check_core_kinds(placement: Placement, kinds: CoreKinds) -> None:
    """Refuse pinned cpus that a hybrid CPU reports as efficiency cores."""
    if not (isinstance(placement, Pinned) and isinstance(kinds, Hybrid)):
        return
    efficiency = sorted(set(placement.cpus) - kinds.performance)
    if efficiency:
        raise ExecutionMismatch(f"pinned cpus {efficiency} are efficiency cores")


def placement_record(placement: Placement) -> Mapping[str, object]:
    match placement:
        case Pinned(cpus):
            return {"kind": "pinned", "cpus": list(cpus)}
        case Unpinned(reason):
            return {"kind": "unpinned", "reason": reason}


def _load() -> float:
    return psutil.getloadavg()[0]


@dataclass(slots=True)
class ExecutionSession:
    """One child's applied profile plus the peaks its monitored calls reached."""

    profile: ExecutionProfile
    placement: Placement
    core_kinds: CoreKinds
    load_before: float
    os_threads_peak: int = 0
    parallelism_peak: float = 0.0

    @contextmanager
    def monitor(self) -> Iterator[None]:
        """Gate the body's parallelism and track the OS thread peak; raises on escape."""
        process = psutil.Process()
        self.os_threads_peak = max(self.os_threads_peak, process.num_threads())
        cpu_start, wall_start = time.process_time(), time.perf_counter()
        yield
        wall_s = time.perf_counter() - wall_start
        cpu_s = time.process_time() - cpu_start
        self.os_threads_peak = max(self.os_threads_peak, process.num_threads())
        check_parallelism(self.profile.threads, cpu_s, wall_s)
        if wall_s >= MIN_GATED_WALL_S:
            self.parallelism_peak = max(self.parallelism_peak, cpu_s / wall_s)

    def finish(self) -> dict[str, object]:
        """Re-verify the pools and return the manifest; raises if the cap no longer holds."""
        state = observe_threads()
        check_threads(self.profile, state)
        load_after = _load()
        affinity = read_affinity()
        revision = machine.source_revision()
        return {
            "requested_p": self.profile.threads,
            "requested_placement": placement_record(self.profile.placement),
            "placement": placement_record(self.placement),
            "affinity": affinity,
            "core_kinds": machine.core_kinds_record(self.core_kinds),
            "threadpool_info": threadpool_info(),
            "torch_threads": {"intra": state.intra, "interop": state.interop},
            "os_threads_peak": self.os_threads_peak,
            "parallelism_peak": self.parallelism_peak,
            "platform": platform.platform(),
            "cpu_model": machine.cpu_model(),
            "governor": machine.governor(affinity or range(os.cpu_count() or 1)),
            "turbo": machine.turbo(),
            "load_before": self.load_before,
            "load_after": load_after,
            "contended": is_contended(self.profile.threads, self.load_before, load_after),
            "torchalg_commit": revision.commit if revision else None,
            "torchalg_dirty": revision.dirty if revision else None,
            "native_build": machine.native_build(),
            "versions": machine.library_versions(),
        }


def start(profile: ExecutionProfile) -> ExecutionSession:
    """Apply ``profile`` to this process and verify it; call once, before any timed work."""
    torch.set_num_interop_threads(INTEROP_THREADS)
    torch.set_num_threads(profile.threads)
    for module in LIMITED_MODULES:
        importlib.import_module(module)
    threadpool_limits(profile.threads)
    placement = apply_placement(profile.placement)
    kinds = machine.core_kinds()
    check_core_kinds(placement, kinds)
    check_threads(profile, observe_threads())
    return ExecutionSession(
        profile=profile, placement=placement, core_kinds=kinds, load_before=_load()
    )
