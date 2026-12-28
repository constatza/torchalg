"""Arm gate: the configured POD-SA arm is the measured arm.

Runs, on held-out members of the rotated-anisotropy family, through the packaged API only:

- ``pod-cg``: the global POD two-grid preconditioner (``pod2g_preconditioner``) on plain CG
  error snapshots of the construction members, the reference arm;
- one ``pod-sa`` arm per ``[[pod_sa]]`` table: ``fit_local_prolongator`` with that table's
  ``SnapshotSource`` and Ritz count, then ``local_prolongator_amg``;
- ``sa``: smoothed aggregation on the constant (``vcycle_amg``);
- ``asa``: adaptive SA, one arm per candidate count and trial-sweep count.

    uv run python -m benchmarks.studies.pod_vs_sa.arm_gate benchmarks/studies/pod_vs_sa/arm_gate.toml

Every multilevel arm coarsens under one ``CoarseSizeLimit`` at every size. A fit runs once per
size on the construction members and is recorded as a ``fit`` record (its wall time is offline
cost, never added to a member); every held-out member gives one ``arm`` record with the
hierarchy facts, the median setup and solve time and the iteration count. A failing cell is a
record, never a skipped row. The last record is the process's peak resident memory. Run it
alone, memory-capped, and append the exit code to the run log beside the records.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmarks.harness import require_release_build
from benchmarks.studies.baseline_audit.run import (
    ConfigError,
    JsonValue,
    Record,
    anisotropy_side,
    emit,
    median_ms,
    numpy_stream_draw,
    q1_anisotropic,
    release,
    rhs_for,
    timed_ms,
    to_torch_csr,
)
from torchalg import pcg
from torchalg.multigrid import AMGPreconditioner
from torchalg.multigrid.depth import CoarseSizeLimit
from torchalg.preconditioners.implementations.pod import (
    DampedSubspace,
    LocalProlongatorFit,
    PlainCGErrors,
    PreconditionedCGErrors,
    RelativeFloor,
    SmoothedOperator,
    SnapshotSource,
    cg_error_snapshots,
    fit_local_prolongator,
    local_prolongator_amg,
    pod2g_preconditioner,
)
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAPreconditioner, TrialSweeps
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.utils.pod_basis import BasisRoute, FixedRank, fit_pod
from torchalg.utils.spans import CoarseBasis

KILOBYTES_PER_MB = 1024
"""``ru_maxrss`` is in kilobytes on Linux."""


@dataclass(frozen=True, slots=True)
class RunSettings:
    """Solver, timing and family-split settings shared by every arm."""

    output: Path
    threads: int
    rtol: float
    maxiter: int
    setup_repeats: int
    solve_repeats: int
    rhs_seed: int
    depth: CoarseSizeLimit
    sizes_kdofs: tuple[int, ...]
    construction_seeds: tuple[int, ...]
    held_out_seeds: tuple[int, ...]
    fit_seed: int
    n_pre: int
    n_post: int


@dataclass(frozen=True, slots=True)
class Family:
    """Q1 rotated anisotropy, ``K = R diag(1, eps) R^T``, angle ``U(lo, hi)`` per member seed."""

    theta: float
    eps: float
    angle_deg: tuple[float, float]


@dataclass(frozen=True, slots=True)
class PodCg:
    """Global POD two-grid on plain CG errors."""

    rank: int
    source: PlainCGErrors


@dataclass(frozen=True, slots=True)
class PodSa:
    """One learned-local-prolongator arm."""

    name: str
    source: SnapshotSource
    ritz_per_member: int
    floor: RelativeFloor


@dataclass(frozen=True, slots=True)
class Asa:
    """Adaptive SA arms: one per candidate count and trial-sweep count."""

    omega: float
    candidate_iters: int
    num_candidates: tuple[int, ...]
    trial_sweeps: tuple[int, ...]
    seed: int


@dataclass(frozen=True, slots=True)
class GateConfig:
    """The whole gate."""

    run: RunSettings
    family: Family
    pod_cg: PodCg
    pod_sa: tuple[PodSa, ...]
    asa: Asa


def _table(raw: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"missing table [{key}]")
    return value


def _int(table: Mapping[str, object], key: str) -> int:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{key} must be an integer, got {value!r}")
    return value


def _float(table: Mapping[str, object], key: str) -> float:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{key} must be a number, got {value!r}")
    return float(value)


def _ints(table: Mapping[str, object], key: str) -> tuple[int, ...]:
    value = table.get(key)
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{key} must be a non-empty array")
    return tuple(_int({key: item}, key) for item in value)


def _source(table: Mapping[str, object]) -> SnapshotSource:
    kind = table.get("source")
    match kind:
        case "plain_cg_errors":
            return PlainCGErrors(_int(table, "steps"), _int(table, "snapshots_per_member"))
        case "preconditioned_cg_errors":
            return PreconditionedCGErrors(_int(table, "steps"), _int(table, "snapshots_per_member"))
        case "damped_subspace":
            return DampedSubspace(
                _int(table, "width"), _int(table, "sweeps"), _int(table, "qr_every")
            )
        case _:
            raise ConfigError(f"unknown pod_sa source {kind!r}")


def _pod_sa(table: Mapping[str, object]) -> PodSa:
    name = table.get("name")
    if not isinstance(name, str):
        raise ConfigError(f"pod_sa.name must be a string, got {name!r}")
    return PodSa(
        name, _source(table), _int(table, "ritz_per_member"), RelativeFloor(_float(table, "eta"))
    )


def parse_config(raw: Mapping[str, object], base_dir: Path) -> GateConfig:
    """Turn the TOML tables into the validated gate config.

    Args:
        raw: The parsed TOML document.
        base_dir: Directory a relative ``run.output`` resolves against.

    Returns:
        GateConfig: The validated config.

    Raises:
        ConfigError: If a table or key is missing or of the wrong kind.
        ValueError: If a source or a floor refuses its parameters.
    """
    run, family, pod_cg, asa = (_table(raw, key) for key in ("run", "family", "pod_cg", "asa"))
    output = run.get("output")
    if not isinstance(output, str):
        raise ConfigError(f"run.output must be a string, got {output!r}")
    angle = family.get("angle_deg")
    if not isinstance(angle, list) or len(angle) != 2:
        raise ConfigError("family.angle_deg must be [low, high]")
    arms = raw.get("pod_sa")
    if not isinstance(arms, list) or not arms:
        raise ConfigError("at least one [[pod_sa]] table is required")
    return GateConfig(
        run=RunSettings(
            output=base_dir / output,
            threads=_int(run, "threads"),
            rtol=_float(run, "rtol"),
            maxiter=_int(run, "maxiter"),
            setup_repeats=_int(run, "setup_repeats"),
            solve_repeats=_int(run, "solve_repeats"),
            rhs_seed=_int(run, "rhs_seed"),
            depth=CoarseSizeLimit(
                max_coarse=_int(run, "coarsest_max_rows"), max_levels=_int(run, "max_levels")
            ),
            sizes_kdofs=_ints(run, "sizes_kdofs"),
            construction_seeds=_ints(run, "construction_seeds"),
            held_out_seeds=_ints(run, "held_out_seeds"),
            fit_seed=_int(run, "fit_seed"),
            n_pre=_int(run, "n_pre"),
            n_post=_int(run, "n_post"),
        ),
        family=Family(
            _float(family, "theta"), _float(family, "eps"), (float(angle[0]), float(angle[1]))
        ),
        pod_cg=PodCg(
            _int(pod_cg, "rank"),
            PlainCGErrors(_int(pod_cg, "steps"), _int(pod_cg, "snapshots_per_member")),
        ),
        pod_sa=tuple(_pod_sa(arm) for arm in arms),
        asa=Asa(
            _float(asa, "omega"),
            _int(asa, "candidate_iters"),
            _ints(asa, "num_candidates"),
            _ints(asa, "trial_sweeps"),
            _int(asa, "seed"),
        ),
    )


@dataclass(frozen=True, slots=True)
class Member:
    """One family member."""

    seed: int
    matrix: torch.Tensor


def members(family: Family, size_kdofs: int, seeds: Sequence[int]) -> list[Member]:
    """The members of ``seeds`` at one size, each with its own seeded angle."""
    side = anisotropy_side(size_kdofs)
    built = []
    for seed in seeds:
        angle = np.deg2rad(np.random.default_rng(seed).uniform(*family.angle_deg))
        built.append(Member(seed, to_torch_csr(q1_anisotropic(side, family.eps, float(angle)))))
    return built


@dataclass(frozen=True, slots=True)
class Arm:
    """A named way to build a fresh, not yet set up, preconditioner for a held-out member."""

    name: str
    make: Callable[[], AMGPreconditioner]


@dataclass(frozen=True, slots=True)
class Fitted:
    """An arm whose offline fit ran on the construction members."""

    arm: Arm
    offline_ms: float
    span_columns: int


def _timed[T](build: Callable[[], T]) -> tuple[T, float]:
    start = perf_counter()
    value = build()
    return value, (perf_counter() - start) * 1e3


def sa_arm(config: GateConfig) -> Arm:
    """Smoothed aggregation on the constant."""
    run = config.run
    return Arm(
        "sa",
        partial(
            vcycle_amg,
            theta=config.family.theta,
            depth=run.depth,
            n_pre=run.n_pre,
            n_post=run.n_post,
        ),
    )


def asa_arms(config: GateConfig) -> Iterator[Arm]:
    """Adaptive SA, each arm reading the seeded stream from its start."""
    run, asa = config.run, config.asa
    for candidates in asa.num_candidates:
        for sweeps in asa.trial_sweeps:

            def make(candidates: int = candidates, sweeps: int = sweeps) -> AMGPreconditioner:
                return AdaptiveSAPreconditioner(
                    num_candidates=candidates,
                    candidate_iters=asa.candidate_iters,
                    depth=run.depth,
                    theta=config.family.theta,
                    omega=asa.omega,
                    draw=numpy_stream_draw(asa.seed),
                    n_pre=run.n_pre,
                    n_post=run.n_post,
                    trial_sweeps=TrialSweeps(sweeps, sweeps),
                )

            yield Arm(f"asa k{candidates} trial{sweeps}", make)


def fit_pod_cg(config: GateConfig, construction: Sequence[Member]) -> Fitted:
    """Fit the global POD basis on plain CG errors of the construction members."""
    arm, run = config.pod_cg, config.run

    def fit() -> CoarseBasis:
        snapshots = cg_error_snapshots(
            [member.matrix for member in construction],
            arm.source.snapshots_per_member,
            arm.source.steps,
            run.fit_seed,
        )
        return fit_pod(snapshots, FixedRank(arm.rank), BasisRoute.SVD)

    basis, offline_ms = _timed(fit)
    make = partial(pod2g_preconditioner, basis, n_pre=run.n_pre, n_post=run.n_post)
    return Fitted(Arm("pod-cg", make), offline_ms, basis.basis.shape[1])


def fit_pod_sa(config: GateConfig, arm: PodSa, construction: Sequence[Member]) -> Fitted:
    """Fit one POD-SA arm: SA set up on every construction member, then the packaged fit."""
    run, theta = config.run, config.family.theta

    def fit() -> LocalProlongatorFit:
        operators = [
            SmoothedOperator(
                member.matrix,
                vcycle_amg(theta=theta, depth=run.depth, n_pre=run.n_pre, n_post=run.n_post).setup(
                    member.matrix
                ),
            )
            for member in construction
        ]
        return fit_local_prolongator(
            operators, arm.source, arm.ritz_per_member, arm.floor, theta, seed=run.fit_seed
        )

    fitted, offline_ms = _timed(fit)
    make = partial(local_prolongator_amg, fitted, run.depth, n_pre=run.n_pre, n_post=run.n_post)
    return Fitted(Arm(arm.name, make), offline_ms, fitted.candidates.shape[1])


def measure(arm: Arm, member: Member, run: RunSettings) -> Record:
    """Median setup and solve of one arm on one held-out member, with the hierarchy facts."""
    matrix = member.matrix
    b = torch.from_numpy(rhs_for(matrix.shape[0], run.rhs_seed))
    times: list[float] = []
    preconditioner = arm.make()
    for repeat in range(run.setup_repeats):
        if repeat:
            del preconditioner  # never hold two hierarchies at once
            release()
            preconditioner = arm.make()
        times.append(timed_ms(partial(preconditioner.setup, matrix)))
    solve = partial(
        pcg, matrix, b, preconditioner=preconditioner, rtol=run.rtol, atol=0.0, maxiter=run.maxiter
    )
    x, result = solve()
    solve_ms = median_ms(solve, run.solve_repeats)
    facts = preconditioner.hierarchy_facts
    return {
        "status": "converged" if result.converged else "not-converged",
        "iterations": int(result.iterations),
        "setup_ms": statistics.median(times),
        "solve_ms": solve_ms,
        "true_relres": float(
            torch.linalg.vector_norm(b - matrix @ x) / torch.linalg.vector_norm(b)
        ),
        "levels": [level.rows for level in facts.levels],
        "operator_complexity": facts.operator_complexity,
        "grid_complexity": facts.grid_complexity,
        "coarsening_stop": facts.stop.value,
    }


def run_arm(
    config: GateConfig, size: int, arm: Arm, held_out: Sequence[Member], extra: Record
) -> None:
    """One ``arm`` record per held-out member; an exception is recorded as a failed cell."""
    for member in held_out:
        cell: Record = {
            "kind": "arm",
            "size_kdofs": size,
            "arm": arm.name,
            "member": member.seed,
            "n": member.matrix.shape[0],
            **extra,
        }
        try:
            outcome = measure(arm, member, config.run)
        except (RuntimeError, ValueError) as error:
            outcome = {"status": "failed", "exception": type(error).__name__, "error": str(error)}
        emit(config.run.output, cell | outcome)
        release()


def run_gate(config: GateConfig) -> None:
    """Every arm at every size, the reference arm first."""
    run = config.run
    for size in run.sizes_kdofs:
        construction = members(config.family, size, run.construction_seeds)
        held_out = members(config.family, size, run.held_out_seeds)
        fits: list[Callable[[], Fitted]] = [partial(fit_pod_cg, config, construction)]
        fits += [partial(fit_pod_sa, config, arm, construction) for arm in config.pod_sa]
        for fit in fits:
            fitted = fit()
            offline: Record = {
                "offline_ms": fitted.offline_ms,
                "span_columns": fitted.span_columns,
            }
            emit(run.output, {"kind": "fit", "size_kdofs": size, "arm": fitted.arm.name} | offline)
            run_arm(config, size, fitted.arm, held_out, offline)
            del fitted
            release()
        for arm in (sa_arm(config), *asa_arms(config)):
            run_arm(config, size, arm, held_out, {})


def _json(value: object) -> JsonValue:
    return json.loads(json.dumps(value, default=str))


def main(argv: Sequence[str] | None = None) -> None:
    """Run the gate from a TOML config and append its records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="TOML config (see arm_gate.toml beside this file)"
    )
    args = parser.parse_args(argv)
    with args.config.open("rb") as handle:
        config = parse_config(tomllib.load(handle), args.config.parent)
    require_release_build()
    torch.set_num_threads(config.run.threads)
    config.run.output.parent.mkdir(parents=True, exist_ok=True)
    emit(
        config.run.output,
        {"kind": "header", "torch": torch.__version__, "config": _json(asdict(config))},
    )
    run_gate(config)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / KILOBYTES_PER_MB
    emit(config.run.output, {"kind": "peak", "peak_rss_mb": peak_mb})


if __name__ == "__main__":
    main()
