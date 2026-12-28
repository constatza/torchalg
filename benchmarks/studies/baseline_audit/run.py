"""Baseline audit: torchalg SA and adaptive SA against PyAMG, equal settings, held-out members.

Usage (any platform, no POSIX-only calls)::

    uv sync --dev --group benchmark       # pyamg, psutil, scipy; pyamg is also in the dev group
    uv run python -m benchmarks.studies.baseline_audit.run benchmarks/studies/baseline_audit/config.toml
    uv run python -m benchmarks.studies.baseline_audit.run --help

The TOML config drives everything: ``[run]`` (output path, threads, tolerance, repeats, sizes in
thousands of dofs, held-out member seeds, V-cycle sweeps), ``[asa]`` (theta, nominal prolongation
weight ``omega`` which torchalg divides by ``rho(D^-1 A)`` per level, candidate counts, trial-cycle sweeps),
``[pyamg]`` (smoothers matching the torchalg arms), ``[[families]]`` (``kind`` is
``rotated_anisotropy`` or ``plane_strain_discs``, each with its tuned SA ``theta`` and ``arms``)
and an optional ``[profile]`` section (``enabled = true``) that adds a per-stage time breakdown
of the torchalg adaptive SA setup. A relative ``output`` is resolved beside the config file.

Every record is one JSON line, appended (UTF-8) to ``output`` and printed. Record kinds:
``header`` (machine and library versions, once), ``arm`` (one per family, size, arm, candidate
count and member: hierarchy level sizes, operator and grid complexity, iterations, setup and
solve milliseconds as medians of the configured repeats, milliseconds per iteration, true
relative residual, status, peak RSS, exit info), ``profile`` (one per aSA setup stage, medians
over repeats, recorded after and apart from the headline numbers) and ``footer`` (failed-cell
count; the process exits 1 when any cell failed). A failed cell is never skipped: it is recorded
with ``status = "failed"`` and the exception.

Equal settings: same strength theta, V(n_pre, n_post) sweeps, coarsest size, tolerance, seeded
Gaussian right-hand side (``rhs_seed``) and zero start vector; PyAMG hierarchies precondition
scipy CG and the true relative residual is recomputed for every arm. Arms: ``sa`` and ``sa_rbm``
(torchalg ``vcycle_amg``, scalar and with rigid-body candidates), ``asa`` (sparse
``AdaptiveSAPreconditioner``, scalar aggregation: it has no ``dofs_per_node`` parameter, the
block size is the candidate count), ``pyamg_sa``, ``pyamg_sa_rbm`` (2x2 block rows) and
``pyamg_asa``. ``sa`` uses weighted Jacobi, ``asa`` symmetric Gauss-Seidel, which the
``[pyamg]`` smoother choices mirror.

Adaptive arms: PyAMG's ``prepostsmoother`` sets both the trial cycles that develop the candidates
and the solve cycle, while torchalg takes the trial sweeps (``trial_sweeps``) apart from the solve
sweeps. Every adaptive cell runs once per ``[asa] trial_sweeps`` value ``s``: ``asa`` with
``TrialSweeps(s, s)``, ``pyamg_asa`` set up with ``s`` sweeps and given the V(n_pre, n_post)
solve smoothers afterwards, inside its timed setup, so the two develop their candidates with
equal trial cycles (at 64k elasticity dofs and four candidates V(2,2) trial cycles give about
40 iterations against 72 for V(1,1)). Both adaptive arms read the same
seeded uniform stream (``ASA_SEED``) in the same order, so they start from identical vectors.

Residual run-to-run differences come from the machine; run alone, with ``threads`` cores free.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util
import json
import math
import platform
import statistics
import sys
import threading
import tomllib
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from functools import partial
from itertools import product
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import ClassVar, Protocol

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from benchmarks.harness import require_release_build
from torchalg import pcg
from torchalg.multigrid import (
    AMGPreconditioner,
    CoarseningStop,
    HierarchyFacts,
    LevelFacts,
    TrialSweeps,
)
from torchalg.multigrid.depth import CoarseSizeLimit
from torchalg.sparse.preconditioners.amg import adaptive as adaptive_module
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAPreconditioner
from torchalg.sparse.preconditioners.amg.smoothers import GaussSeidelMemo
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.utils.weak_cache import _clear_live_memos

type JsonValue = str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]
type Record = dict[str, JsonValue]

MAX_LEVELS = 10
"""Level cap of every arm; the coarsest-size limit is what stops the coarsening."""
RSS_POLL_S = 0.02
EXIT_OK = 0
EXIT_CELL_FAILED = 1
DEFAULT_RHS_SEED = 424242
ASA_SEED = 0
"""Seed of the uniform stream both adaptive arms draw their start vectors from."""
DEFAULT_COARSEST_MAX_ROWS = 800
DEFAULT_MAXITER = 2000
ELASTICITY_DOFS_PER_NODE = 2
KILODOF = 1024
NU_LIMIT = 0.5
BYTES_PER_MB = 1e6


class ConfigError(ValueError):
    """The TOML config is malformed; raised at the boundary, before any work starts."""


# ---------------------------------------------------------------- configuration
class Arm(StrEnum):
    """Which preconditioner pipeline a cell measures."""

    SA = "sa"
    SA_RBM = "sa_rbm"
    ASA = "asa"
    PYAMG_SA = "pyamg_sa"
    PYAMG_SA_RBM = "pyamg_sa_rbm"
    PYAMG_ASA = "pyamg_asa"

    @property
    def needs_rigid_body(self) -> bool:
        return self in (Arm.SA_RBM, Arm.PYAMG_SA_RBM)

    @property
    def is_adaptive(self) -> bool:
        return self in (Arm.ASA, Arm.PYAMG_ASA)

    @property
    def is_pyamg(self) -> bool:
        return self in (Arm.PYAMG_SA, Arm.PYAMG_SA_RBM, Arm.PYAMG_ASA)


class Smoother(StrEnum):
    """Relaxation scheme of an arm."""

    JACOBI = "jacobi"
    GAUSS_SEIDEL = "gauss_seidel"


@dataclass(frozen=True, slots=True)
class RotatedAnisotropy:
    """Q1 FEM, ``K = R diag(1, eps) R^T``, angle ``U(lo, hi)`` degrees drawn per member seed."""

    KIND: ClassVar[str] = "rotated_anisotropy"
    theta: float
    eps: float
    angle_deg: tuple[float, float]
    arms: tuple[Arm, ...]


@dataclass(frozen=True, slots=True)
class PlaneStrainDiscs:
    """Plane-strain Q1 square, left edge clamped, stiff discs with moduli ``10**U(lo, hi)``."""

    KIND: ClassVar[str] = "plane_strain_discs"
    theta: float
    discs: int
    modulus_log10: tuple[float, float]
    poisson_ratio: float
    layout_seed: int
    radius_frac: float
    arms: tuple[Arm, ...]


type Family = RotatedAnisotropy | PlaneStrainDiscs


def family_kind(family: Family) -> str:
    return family.KIND


@dataclass(frozen=True, slots=True)
class RunSettings:
    """Settings shared by every cell."""

    output: Path
    threads: int
    rtol: float
    maxiter: int
    setup_repeats: int
    solve_repeats: int
    rhs_seed: int
    coarsest_max_rows: int
    sizes_kdofs: tuple[float, ...]
    member_seeds: tuple[int, ...]
    n_pre: int
    n_post: int


@dataclass(frozen=True, slots=True)
class AsaSettings:
    """Adaptive SA parameters shared by the torchalg and PyAMG arms."""

    theta: float
    omega: float
    candidate_iters: int
    num_candidates: tuple[int, ...]
    trial_sweeps: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PyamgSettings:
    """PyAMG smoothers chosen to mirror the torchalg arms."""

    sa_smoother: Smoother
    asa_smoother: Smoother
    jacobi_omega: float


@dataclass(frozen=True, slots=True)
class ProfileSettings:
    """Which aSA setup to profile and how often."""

    family: str
    size_kdofs: float
    num_candidates: int
    trial_sweeps: int
    member_seed: int
    repeats: int


@dataclass(frozen=True, slots=True)
class AuditConfig:
    """The validated config: every setting the audit reads."""

    run: RunSettings
    asa: AsaSettings
    pyamg: PyamgSettings
    families: tuple[Family, ...]
    profile: ProfileSettings | None


def _table(raw: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"missing table [{key}]")
    return value


def _need[T](table: Mapping[str, object], key: str, kind: type[T], where: str) -> T:
    value = table.get(key)
    if (isinstance(value, bool) and kind is not bool) or not isinstance(value, kind):
        raise ConfigError(f"{where}.{key} must be {kind.__name__}, got {value!r}")
    return value


def _number(table: Mapping[str, object], key: str, where: str) -> float:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{where}.{key} must be a number, got {value!r}")
    return float(value)


def _positive_int(table: Mapping[str, object], key: str, where: str) -> int:
    value = _need(table, key, int, where)
    if value < 1:
        raise ConfigError(f"{where}.{key} must be >= 1, got {value}")
    return value


def _positive(table: Mapping[str, object], key: str, where: str) -> float:
    value = _number(table, key, where)
    if not value > 0:
        raise ConfigError(f"{where}.{key} must be > 0, got {value}")
    return value


def _list(table: Mapping[str, object], key: str, where: str) -> list[object]:
    value = table.get(key)
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{where}.{key} must be a non-empty array")
    return value


def _numbers(table: Mapping[str, object], key: str, where: str) -> tuple[float, ...]:
    items = _list(table, key, where)
    if not all(isinstance(i, int | float) and not isinstance(i, bool) for i in items):
        raise ConfigError(f"{where}.{key} must hold numbers")
    return tuple(float(i) for i in items if isinstance(i, int | float))


def _ints(table: Mapping[str, object], key: str, where: str) -> tuple[int, ...]:
    items = _list(table, key, where)
    if not all(isinstance(i, int) and not isinstance(i, bool) and i >= 1 for i in items):
        raise ConfigError(f"{where}.{key} must hold integers >= 1")
    return tuple(i for i in items if isinstance(i, int))


def _pair(table: Mapping[str, object], key: str, where: str) -> tuple[float, float]:
    low_high = _numbers(table, key, where)
    if len(low_high) != 2 or low_high[0] > low_high[1]:
        raise ConfigError(f"{where}.{key} must be [low, high] with low <= high")
    return low_high[0], low_high[1]


def _smoother(table: Mapping[str, object], key: str, where: str) -> Smoother:
    try:
        return Smoother(_need(table, key, str, where))
    except ValueError as error:
        raise ConfigError(f"{where}.{key}: {error}") from error


def _arms(table: Mapping[str, object], where: str, has_rigid_body: bool) -> tuple[Arm, ...]:
    names = _list(table, "arms", where)
    try:
        arms = tuple(Arm(str(name)) for name in names)
    except ValueError as error:
        raise ConfigError(f"{where}.arms: {error}") from error
    if not has_rigid_body and any(arm.needs_rigid_body for arm in arms):
        raise ConfigError(f"{where}.arms: rigid-body arms need a family with rigid-body modes")
    return arms


def _family(table: Mapping[str, object], index: int) -> Family:
    where = f"families[{index}]"
    kind = _need(table, "kind", str, where)
    theta = _number(table, "theta", where)
    if not 0.0 <= theta < 1.0:
        raise ConfigError(f"{where}.theta must lie in [0, 1), got {theta}")
    match kind:
        case RotatedAnisotropy.KIND:
            return RotatedAnisotropy(
                theta,
                _positive(table, "eps", where),
                _pair(table, "angle_deg", where),
                _arms(table, where, has_rigid_body=False),
            )
        case PlaneStrainDiscs.KIND:
            nu = _number(table, "poisson_ratio", where)
            if not -1.0 < nu < NU_LIMIT:
                raise ConfigError(f"{where}.poisson_ratio must lie in (-1, 0.5), got {nu}")
            return PlaneStrainDiscs(
                theta,
                _positive_int(table, "discs", where),
                _pair(table, "modulus_log10", where),
                nu,
                _need(table, "layout_seed", int, where),
                _positive(table, "radius_frac", where),
                _arms(table, where, has_rigid_body=True),
            )
        case _:
            raise ConfigError(f"{where}.kind: unknown family {kind!r}")


def _profile(raw: Mapping[str, object], families: Sequence[Family]) -> ProfileSettings | None:
    section = raw.get("profile")
    if section is None:
        return None
    if not isinstance(section, dict):
        raise ConfigError("[profile] must be a table")
    if not _need(section, "enabled", bool, "profile"):
        return None
    settings = ProfileSettings(
        _need(section, "family", str, "profile"),
        _positive(section, "size_kdofs", "profile"),
        _positive_int(section, "num_candidates", "profile"),
        _positive_int(section, "trial_sweeps", "profile"),
        _need(section, "member_seed", int, "profile"),
        _positive_int(section, "repeats", "profile"),
    )
    if settings.family not in {family_kind(f) for f in families}:
        raise ConfigError(f"profile.family {settings.family!r} is not a configured family")
    return settings


def parse_config(raw: Mapping[str, object], base_dir: Path) -> AuditConfig:
    """Validate the decoded TOML and build the typed config; the only place that sees raw values."""
    run, asa, pyamg = _table(raw, "run"), _table(raw, "asa"), _table(raw, "pyamg")
    families_raw = _list(raw, "families", "config")
    families = tuple(_family(f, i) for i, f in enumerate(families_raw) if isinstance(f, dict))
    if len(families) != len(families_raw):
        raise ConfigError("every [[families]] entry must be a table")
    if len({family_kind(f) for f in families}) != len(families):
        raise ConfigError("each family kind may appear once")
    return AuditConfig(
        run=RunSettings(
            output=base_dir / _need(run, "output", str, "run"),
            threads=_positive_int(run, "threads", "run"),
            rtol=_positive(run, "rtol", "run"),
            maxiter=_positive_int(run, "maxiter", "run"),
            setup_repeats=_positive_int(run, "setup_repeats", "run"),
            solve_repeats=_positive_int(run, "solve_repeats", "run"),
            rhs_seed=_need(run, "rhs_seed", int, "run"),
            coarsest_max_rows=_positive_int(run, "coarsest_max_rows", "run"),
            sizes_kdofs=_numbers(run, "sizes_kdofs", "run"),
            member_seeds=_ints(run, "member_seeds", "run"),
            n_pre=_positive_int(run, "n_pre", "run"),
            n_post=_positive_int(run, "n_post", "run"),
        ),
        asa=AsaSettings(
            theta=_number(asa, "theta", "asa"),
            omega=_positive(asa, "omega", "asa"),
            candidate_iters=_positive_int(asa, "candidate_iters", "asa"),
            num_candidates=_ints(asa, "num_candidates", "asa"),
            trial_sweeps=_ints(asa, "trial_sweeps", "asa"),
        ),
        pyamg=PyamgSettings(
            _smoother(pyamg, "sa_smoother", "pyamg"),
            _smoother(pyamg, "asa_smoother", "pyamg"),
            _positive(pyamg, "jacobi_omega", "pyamg"),
        ),
        families=families,
        profile=_profile(raw, families),
    )


def load_config(path: Path) -> AuditConfig:
    with path.open("rb") as handle:
        raw = tomllib.load(handle)
    return parse_config(raw, path.resolve().parent)


# ---------------------------------------------------------------- families
@dataclass(frozen=True, slots=True)
class Member:
    """One held-out family member as scipy and torch CSR plus its rigid-body modes."""

    seed: int
    scipy: sp.csr_matrix
    matrix: torch.Tensor
    rigid_body: np.ndarray | None
    """Rigid-body modes ``(n, 3)``, node-interleaved dofs; ``None`` for scalar families."""
    dofs_per_node: int


def to_torch_csr(matrix: sp.csr_matrix) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        torch.from_numpy(matrix.indptr.astype(np.int64)),
        torch.from_numpy(matrix.indices.astype(np.int64)),
        torch.from_numpy(matrix.data.astype(np.float64)),
        size=matrix.shape,
        dtype=torch.float64,
        check_invariants=False,
    )


def _canonical(matrix: sp.spmatrix) -> sp.csr_matrix:
    csr = sp.csr_matrix(matrix)
    csr.sum_duplicates()
    csr.sort_indices()
    return csr


_Q1_CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))


def q1_anisotropic(side: int, eps: float, angle: float) -> sp.csr_matrix:
    """Q1 FEM on a ``(side + 1)^2`` vertex grid of the unit square, interior vertices only."""
    h = 1.0 / side
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    conductivity = rotation @ np.diag([1.0, eps]) @ rotation.T
    gauss = np.array([-1.0, 1.0]) / np.sqrt(3.0)
    element = np.zeros((4, 4))
    for xi in gauss:
        for et in gauss:
            grad = np.array(
                [
                    [xn * (1 + et * en) / 4, en * (1 + xi * xn) / 4]
                    for xn, en in ((2 * dx - 1, 2 * dy - 1) for dx, dy in _Q1_CORNERS)
                ]
            ) * (2 / h)
            element += grad @ conductivity @ grad.T * (h / 2) ** 2
    nv = side + 1
    vid = np.arange(nv * nv).reshape(nv, nv)
    i, j = np.mgrid[0:side, 0:side]
    corners = np.stack([vid[i + dx, j + dy].ravel() for dx, dy in _Q1_CORNERS], 1)
    rows = np.repeat(corners, 4, 1).ravel()
    cols = np.tile(corners, (1, 4)).ravel()
    vals = np.tile(element.ravel(), corners.shape[0])
    full = sp.coo_matrix((vals, (rows, cols)), shape=(nv * nv, nv * nv)).tocsr()
    interior = vid[1:-1, 1:-1].ravel()
    return _canonical(full[interior][:, interior])


def anisotropy_side(size_kdofs: float) -> int:
    """Vertex-grid side with about ``size_kdofs * 1024`` interior dofs."""
    return round(math.sqrt(size_kdofs * KILODOF)) + 1


def disc_labels(side: int, count: int, seed: int, radius_frac: float) -> np.ndarray:
    """Labels ``1..count`` of disjoint discs (radius at least 2 cells), 0 elsewhere."""
    rng = np.random.default_rng(seed)
    radius = max(2.0, side * radius_frac)
    yy, xx = np.mgrid[0:side, 0:side] + 0.5
    labels = np.zeros((side, side), dtype=int)
    placed, tries = 0, 0
    while placed < count:
        tries += 1
        if tries > 200_000:
            raise RuntimeError(f"cannot place {count} discs at side {side}")
        centre = rng.uniform(2 * radius, side - 2 * radius, 2)
        d2 = (yy - centre[0]) ** 2 + (xx - centre[1]) ** 2
        if (labels[d2 <= (1.6 * radius) ** 2] > 0).any():
            continue
        placed += 1
        labels[d2 <= radius * radius] = placed
    return labels


def disc_moduli(labels: np.ndarray, log10_range: tuple[float, float], seed: int) -> np.ndarray:
    """Background 1, disc ``i`` modulus ``10**U(lo, hi)`` drawn per member seed."""
    rng = np.random.default_rng(seed)
    values = np.concatenate([[1.0], 10 ** rng.uniform(*log10_range, int(labels.max()))])
    return values[labels]


def elasticity_side(size_kdofs: float) -> int:
    """Elements per side so that ``2 s (s + 1)`` free dofs are about ``size_kdofs * 1024``."""
    return int((-1.0 + math.sqrt(1.0 + 2.0 * KILODOF * size_kdofs)) / 2.0 + 1e-9)


_QUAD_NODES = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
_GAUSS = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
_ELEMENT_DOFS = 8


def plane_strain_element(poisson_ratio: float) -> np.ndarray:
    """``8 x 8`` plane-strain Q1 stiffness of a unit square at unit modulus."""
    nu = poisson_ratio
    constitutive = (
        1.0
        / ((1 + nu) * (1 - 2 * nu))
        * np.array([[1 - nu, nu, 0.0], [nu, 1 - nu, 0.0], [0.0, 0.0, (1 - 2 * nu) / 2]])
    )
    stiffness = np.zeros((_ELEMENT_DOFS, _ELEMENT_DOFS))
    for xi in _GAUSS:
        for et in _GAUSS:
            dx = 0.5 * _QUAD_NODES[:, 0] * (1.0 + et * _QUAD_NODES[:, 1])
            dy = 0.5 * _QUAD_NODES[:, 1] * (1.0 + xi * _QUAD_NODES[:, 0])
            strain = np.zeros((3, _ELEMENT_DOFS))
            strain[0, 0::2], strain[1, 1::2], strain[2, 0::2], strain[2, 1::2] = dx, dy, dy, dx
            stiffness += 0.25 * strain.T @ constitutive @ strain
    return stiffness


def plane_strain_discs_system(
    side: int, moduli: np.ndarray, poisson_ratio: float
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Clamped (``x = 0``) ``side x side`` plane-strain system and its rigid-body modes."""
    dpn = ELASTICITY_DOFS_PER_NODE
    columns = side + 1
    reference = plane_strain_element(poisson_ratio)
    lower_left = (np.arange(side)[:, None] * columns + np.arange(side)).ravel()
    element_nodes = lower_left[:, None] + np.array([0, 1, columns + 1, columns])
    element_dofs = (dpn * element_nodes[:, :, None] + np.arange(dpn)).reshape(-1, _ELEMENT_DOFS)
    node_x = np.tile(np.arange(columns, dtype=np.float64), side + 1)
    node_y = np.repeat(np.arange(side + 1, dtype=np.float64), columns)
    free = np.repeat(node_x > 0, dpn)
    free_index = np.full(dpn * columns * (side + 1), -1)
    free_index[free] = np.arange(int(free.sum()))
    local = free_index[element_dofs]
    rows = np.repeat(local, _ELEMENT_DOFS, axis=1).ravel()
    cols = np.tile(local, (1, _ELEMENT_DOFS)).ravel()
    values = (moduli.ravel()[:, None] * reference.ravel()).ravel()
    kept = (rows >= 0) & (cols >= 0)
    count = int(free.sum())
    matrix = sp.coo_matrix((values[kept], (rows[kept], cols[kept])), shape=(count, count))
    modes = np.zeros((dpn * columns * (side + 1), 3))
    modes[0::2, 0] = 1.0
    modes[1::2, 1] = 1.0
    modes[0::2, 2] = side / 2.0 - node_y
    modes[1::2, 2] = node_x - side / 2.0
    return _canonical(matrix), modes[free]


def build_members(family: Family, size_kdofs: float, seeds: Sequence[int]) -> list[Member]:
    match family:
        case RotatedAnisotropy():
            side = anisotropy_side(size_kdofs)
            members = []
            for seed in seeds:
                angle = np.deg2rad(np.random.default_rng(seed).uniform(*family.angle_deg))
                a = q1_anisotropic(side, family.eps, float(angle))
                members.append(Member(seed, a, to_torch_csr(a), None, 1))
            return members
        case PlaneStrainDiscs():
            side = elasticity_side(size_kdofs)
            labels = disc_labels(side, family.discs, family.layout_seed, family.radius_frac)
            members = []
            for seed in seeds:
                moduli = disc_moduli(labels, family.modulus_log10, seed)
                a, modes = plane_strain_discs_system(side, moduli, family.poisson_ratio)
                members.append(Member(seed, a, to_torch_csr(a), modes, ELASTICITY_DOFS_PER_NODE))
            return members


# ---------------------------------------------------------------- measurement
@dataclass(frozen=True, slots=True)
class Measured:
    """A cell that ran: medians of setup and solve and the solve outcome."""

    hierarchy: HierarchyFacts
    iterations: int
    setup_ms: float
    solve_ms: float
    true_relres: float
    converged: bool


@dataclass(frozen=True, slots=True)
class Failed:
    """A cell that raised: the error is data, never a skipped row."""

    error: str
    exception: str


@dataclass(frozen=True, slots=True)
class Cell:
    """Coordinates of one measurement."""

    family: str
    size_kdofs: float
    arm: Arm
    num_candidates: int | None
    trial_sweeps: int | None
    member: int
    n: int
    nnz: int


def release() -> None:
    """Drop torchalg memo entries and cyclic garbage; return freed heap where the OS allows."""
    _clear_live_memos()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def timed_ms(call: Callable[[], object]) -> float:
    start = perf_counter()
    call()
    return (perf_counter() - start) * 1e3


def median_ms(call: Callable[[], object], repeats: int) -> float:
    return statistics.median(timed_ms(call) for _ in range(repeats))


class PyamgLevel(Protocol):
    """The part of a PyAMG level the audit reads."""

    A: sp.spmatrix
    B: np.ndarray
    """Near-null-space candidates of the level, one per column."""
    presmoother: partial[None]
    """Relaxation before the coarse correction, its sweep count under ``iterations``."""
    postsmoother: partial[None]
    """Relaxation after the coarse correction, its sweep count under ``iterations``."""


class PyamgSolver(Protocol):
    """The part of a PyAMG ``MultilevelSolver`` the audit reads."""

    levels: Sequence[PyamgLevel]

    def aspreconditioner(self, cycle: str = "V") -> spla.LinearOperator:
        """Return the cycle as a linear operator for CG."""
        ...


def rhs_for(n: int, seed: int) -> np.ndarray:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n, dtype=torch.float64, generator=generator).numpy()


def numpy_stream_draw(seed: int) -> Callable[[int], torch.Tensor]:
    """Uniform ``[0, 1)`` draws from the stream ``np.random.seed(seed)`` gives PyAMG."""
    generator = np.random.RandomState(seed)
    return lambda n: torch.from_numpy(generator.rand(n))


def torch_asa(
    config: AuditConfig, num_candidates: int, trial_sweeps: int
) -> AdaptiveSAPreconditioner:
    """A fresh torchalg adaptive SA arm, reading the seeded stream from its start."""
    return AdaptiveSAPreconditioner(
        num_candidates=num_candidates,
        candidate_iters=config.asa.candidate_iters,
        depth=CoarseSizeLimit(max_coarse=config.run.coarsest_max_rows, max_levels=MAX_LEVELS),
        theta=config.asa.theta,
        omega=config.asa.omega,
        draw=numpy_stream_draw(ASA_SEED),
        n_pre=config.run.n_pre,
        n_post=config.run.n_post,
        trial_sweeps=TrialSweeps(trial_sweeps, trial_sweeps),
    )


def torch_factory(
    arm: Arm,
    family: Family,
    member: Member,
    config: AuditConfig,
    num_candidates: int,
    trial_sweeps: int,
) -> Callable[[], AMGPreconditioner]:
    run = config.run
    match arm:
        case Arm.SA | Arm.SA_RBM:
            modes = member.rigid_body if arm is Arm.SA_RBM else None
            candidates = None if modes is None else torch.from_numpy(modes)
            dofs_per_node = 1 if modes is None else member.dofs_per_node

            return partial(
                vcycle_amg,
                theta=family.theta,
                depth=CoarseSizeLimit(max_coarse=run.coarsest_max_rows, max_levels=MAX_LEVELS),
                n_pre=run.n_pre,
                n_post=run.n_post,
                candidates=candidates,
                dofs_per_node=dofs_per_node,
            )
        case Arm.ASA:
            return partial(torch_asa, config, num_candidates, trial_sweeps)
        case Arm.PYAMG_SA | Arm.PYAMG_SA_RBM | Arm.PYAMG_ASA:
            raise ValueError(f"{arm} is not a torchalg arm")


def measure_torch(
    make: Callable[[], AMGPreconditioner], member: Member, config: AuditConfig
) -> Measured:
    run = config.run
    b = torch.from_numpy(rhs_for(member.matrix.shape[0], run.rhs_seed))
    times: list[float] = []
    m: AMGPreconditioner | None = None
    for _ in range(run.setup_repeats):
        m = None  # never hold two hierarchies at once
        release()
        m = make()
        times.append(timed_ms(partial(m.setup, member.matrix)))
    if m is None:
        raise RuntimeError("setup_repeats must be at least 1")
    solve = partial(
        pcg, member.matrix, b, preconditioner=m, rtol=run.rtol, atol=0.0, maxiter=run.maxiter
    )
    x, result = solve()
    solve_ms = median_ms(solve, run.solve_repeats)
    relres = float(torch.linalg.vector_norm(b - member.matrix @ x) / torch.linalg.vector_norm(b))
    return Measured(
        m.hierarchy_facts,
        int(result.iterations),
        statistics.median(times),
        solve_ms,
        relres,
        bool(result.converged),
    )


def pyamg_smoother(
    kind: Smoother, sweeps: int, jacobi_omega: float, blocked: bool
) -> tuple[str, dict[str, object]]:
    prefix = "block_" if blocked else ""
    match kind:
        case Smoother.JACOBI:
            return f"{prefix}jacobi", {"omega": jacobi_omega, "iterations": sweeps}
        case Smoother.GAUSS_SEIDEL:
            return f"{prefix}gauss_seidel", {"sweep": "symmetric", "iterations": sweeps}


def pyamg_builder(
    arm: Arm,
    family: Family,
    member: Member,
    config: AuditConfig,
    num_candidates: int,
    trial_sweeps: int,
) -> Callable[[], PyamgSolver]:
    """Zero-argument PyAMG setup returning the multilevel solver."""
    pyamg_aggregation = importlib.import_module("pyamg.aggregation")
    run, settings = config.run, config.pyamg
    strength = ("symmetric", {"theta": family.theta})
    match arm:
        case Arm.PYAMG_SA | Arm.PYAMG_SA_RBM:
            blocked = arm is Arm.PYAMG_SA_RBM
            smoother = pyamg_smoother(
                settings.sa_smoother, run.n_pre, settings.jacobi_omega, blocked
            )
            matrix = (
                member.scipy.tobsr(blocksize=(member.dofs_per_node,) * 2)
                if blocked
                else member.scipy
            )
            return partial(
                pyamg_aggregation.smoothed_aggregation_solver,
                matrix,
                member.rigid_body if blocked else None,
                strength=strength,
                presmoother=smoother,
                postsmoother=smoother,
                max_coarse=run.coarsest_max_rows,
                max_levels=MAX_LEVELS,
            )
        case Arm.PYAMG_ASA:
            change_smoothers = importlib.import_module(
                "pyamg.relaxation.smoothing"
            ).change_smoothers
            kind, omega = settings.asa_smoother, settings.jacobi_omega

            def build() -> PyamgSolver:
                np.random.seed(ASA_SEED)  # PyAMG draws from the global stream
                # adaptive_sa_solver returns (solver, work); only the solver is used.
                solver = pyamg_aggregation.adaptive_sa_solver(
                    member.scipy,
                    num_candidates=num_candidates,
                    candidate_iters=config.asa.candidate_iters,
                    strength=strength,
                    prepostsmoother=pyamg_smoother(kind, trial_sweeps, omega, False),
                    # PyAMG counts coarse nodes, each num_candidates rows of the coarsest matrix.
                    max_coarse=run.coarsest_max_rows // num_candidates,
                    max_levels=MAX_LEVELS,
                )[0]
                change_smoothers(
                    solver,
                    presmoother=pyamg_smoother(kind, run.n_pre, omega, False),
                    postsmoother=pyamg_smoother(kind, run.n_post, omega, False),
                )
                return solver

            return build
        case Arm.SA | Arm.SA_RBM | Arm.ASA:
            raise ValueError(f"{arm} is not a PyAMG arm")


def pyamg_stop(levels: int) -> CoarseningStop:
    """Why a PyAMG hierarchy of ``levels`` levels has no further one.

    PyAMG's coarsening loops end on the coarse-node limit or on the level cap and the solver
    keeps neither, so the reason is read from the level count: below the cap only the limit
    can have ended the loop. A hierarchy at the cap is recorded as the cap, whether or not
    its coarsest level is also within the limit.
    """
    return CoarseningStop.LEVEL_CAP if levels >= MAX_LEVELS else CoarseningStop.SIZE_LIMIT


def measure_pyamg(
    build: Callable[[], PyamgSolver], member: Member, config: AuditConfig
) -> Measured:
    run = config.run
    times: list[float] = []
    ml: PyamgSolver | None = None
    for _ in range(run.setup_repeats):
        ml = None
        release()
        start = perf_counter()
        ml = build()
        times.append((perf_counter() - start) * 1e3)
    if ml is None:
        raise RuntimeError("setup_repeats must be at least 1")
    preconditioner = ml.aspreconditioner(cycle="V")
    b = rhs_for(member.scipy.shape[0], run.rhs_seed)
    iterations = [0]

    def count(_x: np.ndarray) -> None:
        iterations[0] += 1

    def solve() -> tuple[np.ndarray, int]:
        iterations[0] = 0
        return spla.cg(
            member.scipy,
            b,
            x0=np.zeros_like(b),
            rtol=run.rtol,
            atol=0.0,
            maxiter=run.maxiter,
            M=preconditioner,
            callback=count,
        )

    x, info = solve()
    its = iterations[0]
    solve_ms = median_ms(solve, run.solve_repeats)
    relres = float(np.linalg.norm(b - member.scipy @ x) / np.linalg.norm(b))
    facts = HierarchyFacts(
        tuple(
            LevelFacts(int(level.A.shape[0]), int(sp.csr_matrix(level.A).nnz))
            for level in ml.levels
        ),
        pyamg_stop(len(ml.levels)),
    )
    return Measured(facts, its, statistics.median(times), solve_ms, relres, info == 0)


# ---------------------------------------------------------------- hygiene
def _load_psutil() -> ModuleType | None:
    try:
        return importlib.import_module("psutil")
    except ImportError:
        return None


class PeakRss:
    """Peak resident set of this process while a cell runs, sampled by a polling thread.

    ``psutil`` offers no portable peak counter, so the thread keeps the maximum of the
    current RSS (and Windows' ``peak_wset`` when present). Without psutil the peak is ``None``.
    """

    def __init__(self) -> None:
        """Resolve psutil once; the peak stays unknown without it."""
        self._psutil = _load_psutil()
        self._peak = 0
        self.megabytes: float | None = None

    def _sample(self) -> None:
        if self._psutil is None:
            return
        info = self._psutil.Process().memory_info()
        self._peak = max(self._peak, int(info.rss), int(getattr(info, "peak_wset", 0)))

    @contextmanager
    def watch(self) -> Iterator[None]:
        if self._psutil is None:
            yield
            return
        stop = threading.Event()

        def poll() -> None:
            while not stop.is_set():
                self._sample()
                stop.wait(RSS_POLL_S)

        thread = threading.Thread(target=poll, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
            self._sample()
            self.megabytes = self._peak / BYTES_PER_MB


def emit(path: Path, record: Mapping[str, JsonValue]) -> None:
    line = json.dumps(record, default=str)
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def cell_record(cell: Cell, outcome: Measured | Failed, peak_mb: float | None) -> Record:
    base: Record = {
        "kind": "arm",
        **{k: v for k, v in asdict(cell).items()},
        "peak_rss_mb": peak_mb,
    }
    match outcome:
        case Measured():
            its = outcome.iterations
            return base | {
                "status": "converged" if outcome.converged else "not-converged",
                "levels": [level.rows for level in outcome.hierarchy.levels],
                "n_levels": len(outcome.hierarchy.levels),
                "coarsening_stop": outcome.hierarchy.stop.value,
                "operator_complexity": outcome.hierarchy.operator_complexity,
                "grid_complexity": outcome.hierarchy.grid_complexity,
                "iterations": its,
                "setup_ms": outcome.setup_ms,
                "solve_ms": outcome.solve_ms,
                "ms_per_iteration": outcome.solve_ms / max(its, 1),
                "true_relres": outcome.true_relres,
                "error": None,
                "exit_code": EXIT_OK,
                "exception": None,
            }
        case Failed():
            return base | {
                "status": "failed",
                "error": outcome.error,
                "exit_code": EXIT_CELL_FAILED,
                "exception": outcome.exception,
            }


def run_cell(cell: Cell, family: Family, member: Member, config: AuditConfig) -> Measured | Failed:
    candidates = cell.num_candidates or 1
    sweeps = cell.trial_sweeps or 1
    try:
        if cell.arm.is_pyamg:
            build = pyamg_builder(cell.arm, family, member, config, candidates, sweeps)
            return measure_pyamg(build, member, config)
        make = torch_factory(cell.arm, family, member, config, candidates, sweeps)
        return measure_torch(make, member, config)
    except Exception as error:  # noqa: BLE001 - a failed cell is data, never silently skipped
        return Failed(f"{type(error).__name__}: {error}"[:300], type(error).__name__)


def audit_cells(family: Family, size: float, config: AuditConfig) -> Iterator[tuple[Cell, Member]]:
    members = build_members(family, size, config.run.member_seeds)
    for arm in family.arms:
        variants: Iterable[tuple[int | None, int | None]] = (
            product(config.asa.num_candidates, config.asa.trial_sweeps)
            if arm.is_adaptive
            else ((None, None),)
        )
        for count, sweeps in variants:
            for member in members:
                n = int(member.matrix.shape[0])
                nnz = int(member.scipy.nnz)
                kind = family_kind(family)
                yield Cell(kind, size, arm, count, sweeps, member.seed, n, nnz), member


def run_audit(config: AuditConfig) -> int:
    """Run every configured cell, emit its record; return the number of failed cells."""
    failures = 0
    peak = PeakRss()
    families = {family_kind(f): f for f in config.families}
    for size in config.run.sizes_kdofs:
        for family in config.families:
            for cell, member in audit_cells(family, size, config):
                with peak.watch():
                    outcome = run_cell(cell, family, member, config)
                failures += isinstance(outcome, Failed)
                emit(config.run.output, cell_record(cell, outcome, peak.megabytes))
                release()
    if config.profile is not None:
        failures += run_profile(config, families[config.profile.family])
    emit(
        config.run.output,
        {
            "kind": "footer",
            "failed_cells": failures,
            "exit_code": EXIT_CELL_FAILED if failures else EXIT_OK,
        },
    )
    return failures


# ---------------------------------------------------------------- aSA setup profile
@dataclass(slots=True)
class StageTime:
    """Accumulated wall time of one profiled function."""

    calls: int = 0
    total_ms: float = 0.0
    self_ms: float = 0.0


@dataclass(slots=True)
class StageProfiler:
    """Wall-clock per named function; ``self_ms`` excludes the profiled functions it calls."""

    stages: dict[str, StageTime] = field(default_factory=dict)
    _child_ms: list[float] = field(default_factory=list)

    def wrap(self, name: str, function: Callable[..., object]) -> Callable[..., object]:
        def wrapper(*args: object, **kwargs: object) -> object:
            self._child_ms.append(0.0)
            start = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = (perf_counter() - start) * 1e3
                children = self._child_ms.pop()
                if self._child_ms:
                    self._child_ms[-1] += elapsed
                stage = self.stages.setdefault(name, StageTime())
                stage.calls += 1
                stage.total_ms += elapsed
                stage.self_ms += elapsed - children

        return wrapper


ASA_MODULE_STAGES = (
    "_initial_setup_stage",
    "_general_setup_stage",
    "_smoothed_aggregation_levels",
    "_extend",
    "_relax",
    "_solve",
    "_jacobi_prolongation",
    "_prepared_fine",
    "_hierarchy_of",
    "sparse_node_strength",
    "sparse_standard_aggregation",
    "fit_candidates_csr",
    "form_sparse_sparse",
    "sparse_make_bridge",
    "sparse_smoothed_prolongation",
    "scaled_by_inverse_diagonal",
    "approximate_spectral_radius",
)
"""Module-level functions of ``adaptive.py`` timed in the profile, named as they are looked up."""


@contextmanager
def instrumented(profiler: StageProfiler) -> Iterator[None]:
    saved_module = {n: getattr(adaptive_module, n) for n in ASA_MODULE_STAGES}
    saved_prepare = GaussSeidelMemo.prepare
    for name, original in saved_module.items():
        setattr(adaptive_module, name, profiler.wrap(name, original))
    GaussSeidelMemo.prepare = profiler.wrap("GaussSeidelMemo.prepare", saved_prepare)  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        for name, original in saved_module.items():
            setattr(adaptive_module, name, original)
        GaussSeidelMemo.prepare = saved_prepare


def run_profile(config: AuditConfig, family: Family) -> int:
    """Emit per-stage medians of the torchalg aSA setup; untimed relative to the headline."""
    settings = config.profile
    if settings is None:
        return 0
    cell = Cell(
        family_kind(family),
        settings.size_kdofs,
        Arm.ASA,
        settings.num_candidates,
        settings.trial_sweeps,
        settings.member_seed,
        0,
        0,
    )
    try:
        member = build_members(family, settings.size_kdofs, (settings.member_seed,))[0]
        make = torch_factory(
            Arm.ASA, family, member, config, settings.num_candidates, settings.trial_sweeps
        )
        runs: list[tuple[float, dict[str, StageTime]]] = []
        for _ in range(settings.repeats):
            release()
            profiler = StageProfiler()
            m = make()
            with instrumented(profiler):
                total = timed_ms(partial(m.setup, member.matrix))
            runs.append((total, profiler.stages))
            del m
    except Exception as error:  # noqa: BLE001 - recorded, not skipped
        emit(
            config.run.output,
            {
                "kind": "profile",
                "status": "failed",
                **asdict(cell),
                "error": f"{type(error).__name__}: {error}"[:300],
            },
        )
        return 1
    names = sorted({name for _, stages in runs for name in stages})
    attributed = statistics.median(sum(s.self_ms for s in stages.values()) for _, stages in runs)
    total = statistics.median(t for t, _ in runs)
    common: Record = {
        "kind": "profile",
        "status": "ok",
        **asdict(cell),
        "n": int(member.matrix.shape[0]),
        "repeats": settings.repeats,
    }
    emit(
        config.run.output,
        common | {"stage": "setup_total", "total_ms": total, "self_ms": None, "calls": 1},
    )
    for name in names:
        per_run = [stages.get(name, StageTime()) for _, stages in runs]
        emit(
            config.run.output,
            common
            | {
                "stage": name,
                "calls": per_run[0].calls,
                "total_ms": statistics.median(s.total_ms for s in per_run),
                "self_ms": statistics.median(s.self_ms for s in per_run),
            },
        )
    emit(
        config.run.output,
        common
        | {"stage": "unattributed", "calls": 1, "total_ms": None, "self_ms": total - attributed},
    )
    return 0


# ---------------------------------------------------------------- entry point
def header_record(config: AuditConfig) -> Record:
    psutil = _load_psutil()
    pyamg = importlib.util.find_spec("pyamg") and importlib.import_module("pyamg")
    return {
        "kind": "header",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "scipy": importlib.import_module("scipy").__version__,
        "pyamg": getattr(pyamg, "__version__", None),
        "psutil": getattr(psutil, "__version__", None),
        "threads": config.run.threads,
        "config": json.loads(json.dumps(asdict(config), default=str)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.studies.baseline_audit.run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "config", type=Path, help="TOML config (see benchmarks/studies/baseline_audit/config.toml)"
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    require_release_build()
    warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
    torch.set_num_threads(config.run.threads)
    config.run.output.parent.mkdir(parents=True, exist_ok=True)
    emit(config.run.output, header_record(config))
    return EXIT_CELL_FAILED if run_audit(config) else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
