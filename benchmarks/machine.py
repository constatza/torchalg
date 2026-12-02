"""Read-only facts about the machine a benchmark runs on, for the result manifest.

Every reader returns ``None`` (or :class:`UnknownCoreKinds`) where the platform does not
expose the fact, so a missing file or API is recorded, never fatal. The one fact a run can
fail on, a pinned efficiency core, is checked in :mod:`benchmarks.execution`.
"""

from __future__ import annotations

import platform
import struct
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

LINUX_PERFORMANCE_CPUS = Path("/sys/devices/cpu_core/cpus")
"""Intel hybrid parts list their P-core cpus here; the file is absent on uniform parts."""
LINUX_CPUINFO = Path("/proc/cpuinfo")
LINUX_CPU_DIR = Path("/sys/devices/system/cpu")
LINUX_BOOST = LINUX_CPU_DIR / "cpufreq" / "boost"
"""``1`` when boost is on (acpi-cpufreq, amd-pstate)."""
LINUX_NO_TURBO = LINUX_CPU_DIR / "intel_pstate" / "no_turbo"
"""``0`` when turbo is on (intel_pstate)."""
GIT_TIMEOUT_S = 10

CPU_SET_ENTRY_SIZE = 32
"""``sizeof(SYSTEM_CPU_SET_INFORMATION)``; each entry also carries its own size."""
_CPU_SET_HEADER = struct.Struct("<II")
"""Entry ``Size``, ``Type``."""
_CPU_SET_BODY = struct.Struct("<IHBBBBB")
"""``Id``, ``Group``, ``LogicalProcessorIndex``, ``CoreIndex``, ``LastLevelCacheIndex``,
``NumaNodeIndex``, ``EfficiencyClass``."""
_CPU_SET_INFORMATION = 0
"""``CpuSetInformation``, the only ``CPU_SET_INFORMATION_TYPE`` defined."""
_CPUS_PER_GROUP = 64
"""Windows processor group width, so cpu ids of different groups never collide."""

LIBRARIES = ("torch", "numpy", "scipy", "pyamg", "threadpoolctl", "psutil", "torchalg")


@dataclass(frozen=True, slots=True)
class Hybrid:
    """Mixed core kinds; ``performance`` are the fastest cpus."""

    performance: frozenset[int]


@dataclass(frozen=True, slots=True)
class Uniform:
    """Every cpu is the same kind."""


@dataclass(frozen=True, slots=True)
class UnknownCoreKinds:
    """The platform does not say, or not per cpu."""

    reason: str


type CoreKinds = Hybrid | Uniform | UnknownCoreKinds


def efficiency_classes(buffer: bytes) -> dict[int, int]:
    """Cpu id to ``EfficiencyClass`` from a ``GetSystemCpuSetInformation`` buffer.

    shortcut: the cpu id is ``group * 64 + LogicalProcessorIndex``, while psutil's affinity
    covers the process's group only; fine below 65 cpus, revisit on a multi-group host.
    """
    classes: dict[int, int] = {}
    offset = 0
    while offset + _CPU_SET_HEADER.size + _CPU_SET_BODY.size <= len(buffer):
        size, kind = _CPU_SET_HEADER.unpack_from(buffer, offset)
        if size == 0:
            raise ValueError(f"cpu set entry at byte {offset} has size 0")
        if kind == _CPU_SET_INFORMATION:
            _, group, logical, _, _, _, efficiency = _CPU_SET_BODY.unpack_from(
                buffer, offset + _CPU_SET_HEADER.size
            )
            classes[group * _CPUS_PER_GROUP + logical] = efficiency
        offset += size
    return classes


def core_kinds_from_classes(classes: Mapping[int, int]) -> CoreKinds:
    """Higher ``EfficiencyClass`` is faster; equal classes everywhere means uniform."""
    if not classes:
        return UnknownCoreKinds("no cpu sets reported")
    fastest = max(classes.values())
    if fastest == min(classes.values()):
        return Uniform()
    return Hybrid(frozenset(cpu for cpu, kind in classes.items() if kind == fastest))


def _windows_cpu_sets() -> bytes:
    if sys.platform != "win32":
        raise OSError("GetSystemCpuSetInformation is Windows-only")
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    length = ctypes.c_ulong(0)
    kernel32.GetSystemCpuSetInformation(None, 0, ctypes.byref(length), None, 0)
    buffer = ctypes.create_string_buffer(length.value)
    if not kernel32.GetSystemCpuSetInformation(buffer, length, ctypes.byref(length), None, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return buffer.raw[: length.value]


def _sysctl(name: str) -> str | None:
    try:
        result = subprocess.run(
            ["sysctl", "-n", name],
            capture_output=True,
            text=True,
            check=True,
            timeout=GIT_TIMEOUT_S,
        )
    except OSError, subprocess.SubprocessError:
        return None
    return result.stdout.strip() or None


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def parse_cpu_list(text: str) -> tuple[int, ...]:
    """Ascending cpus of a Linux cpu list (``0-3,8``); duplicates and reversed ranges refused."""
    cpus: list[int] = []
    for part in text.strip().split(","):
        first, _, last = part.partition("-")
        low, high = int(first), int(last or first)
        if high < low:
            raise ValueError(f"reversed cpu range {part!r}")
        cpus.extend(range(low, high + 1))
    if len(set(cpus)) != len(cpus):
        raise ValueError(f"duplicate cpus in {text!r}")
    return tuple(sorted(cpus))


def core_kinds() -> CoreKinds:
    """Which cpus are performance cores, where the platform says."""
    if sys.platform == "linux":
        performance = _read(LINUX_PERFORMANCE_CPUS)
        if performance is None:
            return UnknownCoreKinds(f"no {LINUX_PERFORMANCE_CPUS}")
        return Hybrid(frozenset(parse_cpu_list(performance)))
    if sys.platform == "win32":
        try:
            return core_kinds_from_classes(efficiency_classes(_windows_cpu_sets()))
        except OSError as error:
            return UnknownCoreKinds(f"GetSystemCpuSetInformation failed: {error}")
    if sys.platform == "darwin":
        levels, performance = _sysctl("hw.nperflevels"), _sysctl("hw.perflevel0.logicalcpu")
        if levels == "1":
            return Uniform()
        return UnknownCoreKinds(f"macOS: {performance} performance cpus, no cpu ids")
    return UnknownCoreKinds(f"no core-kind source on {sys.platform}")


def core_kinds_record(kinds: CoreKinds) -> Mapping[str, object]:
    match kinds:
        case Hybrid(performance):
            return {"kind": "hybrid", "performance": sorted(performance)}
        case Uniform():
            return {"kind": "uniform"}
        case UnknownCoreKinds(reason):
            return {"kind": "unknown", "reason": reason}


def cpu_model() -> str:
    if sys.platform == "linux":
        for line in (_read(LINUX_CPUINFO) or "").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    if sys.platform == "darwin":
        brand = _sysctl("machdep.cpu.brand_string")
        if brand is not None:
            return brand
    return platform.processor() or platform.machine()


def governor(cpus: Iterable[int]) -> list[str] | None:
    """Distinct scaling governors of ``cpus`` (Linux cpufreq), ``None`` where unreadable."""
    found = {
        _read(LINUX_CPU_DIR / f"cpu{cpu}" / "cpufreq" / "scaling_governor") for cpu in cpus
    } - {None}
    return sorted(value for value in found if value is not None) or None


def turbo() -> str | None:
    """``on`` or ``off`` where Linux exposes the boost switch."""
    boost = _read(LINUX_BOOST)
    if boost is not None:
        return "on" if boost == "1" else "off"
    no_turbo = _read(LINUX_NO_TURBO)
    if no_turbo is not None:
        return "off" if no_turbo == "1" else "on"
    return None


@dataclass(frozen=True, slots=True)
class SourceRevision:
    """The torchalg checkout being timed.

    ``dirty`` counts tracked changes only: ``benchmarks.ab`` drops the untracked native
    build into each tree's ``src``.
    """

    commit: str
    dirty: bool


def _git(directory: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(directory), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=GIT_TIMEOUT_S,
    ).stdout.strip()


def source_revision() -> SourceRevision | None:
    """``None`` when torchalg is not imported from a git checkout (an installed wheel)."""
    import torchalg

    directory = Path(torchalg.__file__).parent
    try:
        commit = _git(directory, "rev-parse", "HEAD")
        status = _git(directory, "status", "--porcelain", "--untracked-files=no")
    except OSError, subprocess.SubprocessError:
        return None
    return SourceRevision(commit=commit, dirty=bool(status))


def native_build() -> str:
    try:
        import torchalg._rust
    except ModuleNotFoundError:
        return "absent"
    return torchalg._rust.build_profile()


def library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions
