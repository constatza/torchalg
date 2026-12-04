"""POD snapshot recipes for the benchmarks: CG errors, Jacobi-damped probes, solutions.

Data generation is benchmark-side: ``torchalg`` takes a snapshot block and builds a basis
from it (``compute_pod_basis``, ``compute_ritz_basis``), and never decides where the data
comes from. Every recipe here takes a sparse CSR matrix.

- ``cg_error_snapshots``: ``samples`` probes ``z ~ N(0, I)`` drawn from ``seed``; each is
  the known solution of ``A x = A z``, CG runs exactly ``stop`` iterations from
  ``x_0 = 0`` and the row is ``(r_k, e_k = z - x_k)`` (the POD-CG source, ``neuralls``
  ``cg_errors``).
- ``jacobi_probe_snapshots``: ``samples`` probes (Gaussian or Rademacher) damped by ``stop``
  weighted-Jacobi sweeps, ``e_k = (I - omega D^-1 A)^k z``; the row is ``(A e_k, e_k)``
  (the POD-JP source, ``neuralls`` ``jacobi_probes``).
- ``make_snapshots``: converged solutions of ``A x = b`` for seeded random ``b`` (the
  POD-SOL source of Nikolopoulos et al. 2024 and Pasetto et al. 2017), solved by SciPy's
  ``splu``. Each solve records its achieved relative residual; rows above
  ``SOLUTION_KEEP_RESIDUAL`` are dropped and counted.

Probes are drawn as ``neuralls.domain.generation.trajectory.draw_probes`` draws them,
``numpy.random.default_rng(seed)``, so one seed gives the same rows in both, and each
probe row pair is scaled as its ``scale_rows`` does, by default to unit l2 norm (the
``neuralls`` default).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, assert_never

import numpy as np
import torch
from scipy.sparse.linalg import splu

from benchmarks.cases import BENCHMARK_SEED, MatrixCase
from torchalg.batched_cg import BatchedPCGSolver
from torchalg.sparse.preconditioners.amg.smoothers import JacobiSmoother

type ProbeDistribution = Literal["gaussian", "rademacher"]
"""Entries of a probe: standard normal, or uniform +-1."""

type NormKind = Literal["l2", "energy"]
"""``||e||_2``, or ``||e||_A = sqrt(e . r)`` with ``r = A e``."""

POD_SNAPSHOTS = 32
"""Solution snapshots ``make_snapshots`` solves for, one seeded random ``b`` each."""

SOLUTION_KEEP_RESIDUAL = 1e-6
"""Largest achieved relative residual of a kept solution snapshot. Above it the solve
error, not the POD truncation error, would dominate the basis."""

_SOLVER_BLOCK_BYTES = 2 * 2**20
"""Bound on one ``(n, probes)`` block handed to ``BatchedPCGSolver`` per call (ported from
``neuralls`` ``trajectory._SOLVER_BLOCK_BYTES``). Set by speed, not memory: every CG step
streams a few such blocks, which run at DRAM bandwidth once they outgrow the last-level
cache (on a 32 MiB L3, 258 systems of 50 steps at n = 40 000 took 0.86 s at 2 MiB against
6.48 s at 64 MiB).
shortcut: tuned on one 32 MiB-L3 machine; derive it from the cache size if a machine with
a much smaller last-level cache generates snapshots."""


class SnapshotBreakdownError(RuntimeError):
    """A CG probe run broke down before its ``stop`` iterations.

    A run whose residual reaches exactly zero earlier (a probe in a Krylov space of
    dimension below ``stop``) has no state after ``stop`` iterations: its step length
    turns ``0 / 0``. Keeping its non-finite row would hide that.
    """

    def __init__(self, probe: int, stop: int) -> None:
        """Name the first broken-down probe.

        Args:
            probe: Row of the first broken-down probe.
            stop: The iteration count the run did not reach.
        """
        super().__init__(
            f"probe {probe} broke down before stop={stop}: its residual reached zero "
            "earlier, so it has no state after stop iterations"
        )
        self.probe = probe
        self.stop = stop


def _require_count(name: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")


def _require_csr(matrix: torch.Tensor) -> None:
    if matrix.layout != torch.sparse_csr:
        raise ValueError(f"snapshot recipes take a sparse CSR matrix, got {matrix.layout}")


@dataclass(frozen=True, slots=True)
class NoScaling:
    """Keep every probe row as generated."""


@dataclass(frozen=True, slots=True)
class NormScaling:
    """Scale each row pair ``(r_k, e_k)`` by ``||e_k||^-power``.

    Both members get the same factor, so ``A e_k = r_k`` still holds; a zero row is left
    unchanged. ``power = 1`` gives unit-norm errors, ``power = 0`` leaves the rows as
    they are.

    Attributes:
        norm: ``"l2"`` or ``"energy"`` (``sqrt(e_k . r_k)``).
        power: Exponent, ``>= 0``.
    """

    norm: NormKind
    power: float = 1.0

    def __post_init__(self) -> None:
        """Refuse a negative exponent."""
        if self.power < 0.0:
            raise ValueError(f"power must be non-negative, got {self.power}")


type SnapshotScaling = NoScaling | NormScaling

UNIT_L2 = NormScaling("l2")
"""Unit l2-norm rows, the ``neuralls`` default scaling."""


@dataclass(frozen=True, slots=True)
class CGErrorSource:
    """CG iterates on Gaussian probes: rows ``(r_k, z - x_k)`` after exactly ``stop`` steps.

    Attributes:
        samples: Number of probes (rows), ``>= 1``.
        stop: CG iterations per probe, ``>= 1``.
        seed: Seed of the probe draw.
        scaling: Per-row scaling of the ``(r_k, e_k)`` pairs.
    """

    samples: int
    stop: int
    seed: int
    scaling: SnapshotScaling = UNIT_L2

    def __post_init__(self) -> None:
        """Validate the counts once, at construction."""
        _require_count("samples", self.samples)
        _require_count("stop", self.stop)


@dataclass(frozen=True, slots=True)
class JacobiProbeSource:
    """Jacobi-damped probes: rows ``(A e_k, e_k)``, ``e_k = (I - omega D^-1 A)^stop z``.

    Attributes:
        samples: Number of probes (rows), ``>= 1``.
        stop: Damping sweeps per probe, ``>= 1``.
        seed: Seed of the probe draw.
        scaling: Per-row scaling of the ``(r_k, e_k)`` pairs.
        omega: Damping factor; ``None`` is the relaxation rule ``1 / rho(D^-1 A)`` of the
            Jacobi smoother, as in pod2g's default smoother.
        distribution: Entries of the undamped probes.
    """

    samples: int
    stop: int
    seed: int
    scaling: SnapshotScaling = UNIT_L2
    omega: float | None = None
    distribution: ProbeDistribution = "gaussian"

    def __post_init__(self) -> None:
        """Validate the counts and the damping once, at construction."""
        _require_count("samples", self.samples)
        _require_count("stop", self.stop)
        if self.omega is not None and self.omega <= 0.0:
            raise ValueError(f"omega must be positive, got {self.omega}")


@dataclass(frozen=True, slots=True)
class ProbeSnapshots:
    """Rows of a probe source (CG errors or Jacobi probes).

    Attributes:
        snapshots: Errors ``e_k``, one row per probe, shape ``(N, n)``; the POD input.
        residuals: ``r_k`` (``A e_k`` up to rounding), same shape.
    """

    snapshots: torch.Tensor
    residuals: torch.Tensor


@dataclass(frozen=True, slots=True)
class SolutionSnapshots:
    """Converged solutions, those above ``SOLUTION_KEEP_RESIDUAL`` dropped.

    Attributes:
        snapshots: Kept solutions, one row each, shape ``(N - dropped, n)``.
        relative_residuals: Achieved ``||b - A x|| / ||b||`` of each kept row.
        dropped: Number of solves whose residual exceeded the keep bound.
    """

    snapshots: torch.Tensor
    relative_residuals: torch.Tensor
    dropped: int


def draw_probes(
    seed: int, samples: int, like: torch.Tensor, distribution: ProbeDistribution
) -> torch.Tensor:
    """Draw ``samples`` probes of ``like``'s size, dtype and device, not normalised.

    The draw is ``numpy.random.default_rng(seed)``'s, entry for entry the one
    ``neuralls`` ``draw_probes`` makes, so a seed reproduces its rows.

    Args:
        seed: Seed of the generator.
        samples: Number of probes.
        like: The system matrix, shape ``(n, n)``.
        distribution: ``"gaussian"`` (standard normal) or ``"rademacher"`` (uniform +-1).

    Returns:
        torch.Tensor: Probes, shape ``(samples, n)``.
    """
    rng = np.random.default_rng(seed)
    shape = (samples, like.shape[0])
    match distribution:
        case "gaussian":
            draw = rng.standard_normal(shape)
        case "rademacher":
            draw = rng.choice([-1.0, 1.0], size=shape)
        case _:
            assert_never(distribution)
    return torch.from_numpy(draw).to(dtype=like.dtype, device=like.device)


def _error_norms(residuals: torch.Tensor, errors: torch.Tensor, norm: NormKind) -> torch.Tensor:
    match norm:
        case "l2":
            return torch.linalg.vector_norm(errors, dim=1)
        case "energy":
            squared = (errors * residuals).sum(dim=1)
            if bool((squared < 0.0).any()):
                raise ValueError(
                    "energy snapshot scaling needs e_k . A e_k >= 0 for every row; "
                    "the matrix is not positive definite"
                )
            return squared.sqrt()
        case _:
            assert_never(norm)


def scale_rows(rows: ProbeSnapshots, scaling: SnapshotScaling) -> ProbeSnapshots:
    """Scale each ``(r_k, e_k)`` pair by ``c_k = ||e_k||^-power``; zero rows stay unchanged.

    Args:
        rows: Unscaled probe rows.
        scaling: The row scaling.

    Returns:
        ProbeSnapshots: The scaled rows; ``rows`` itself for ``NoScaling``.

    Raises:
        ValueError: If an energy norm is asked for and some ``e_k . r_k`` is negative.
    """
    match scaling:
        case NoScaling():
            return rows
        case NormScaling(norm=norm, power=power):
            norms = _error_norms(rows.residuals, rows.snapshots, norm)
            scales = torch.where(norms > 0.0, norms, 1.0).pow(-power).unsqueeze(-1)
            return ProbeSnapshots(
                snapshots=rows.snapshots * scales, residuals=rows.residuals * scales
            )
        case _:
            assert_never(scaling)


def cg_error_snapshots(matrix: torch.Tensor, source: CGErrorSource) -> ProbeSnapshots:
    """Run exactly ``source.stop`` CG iterations from ``x_0 = 0`` on ``A x = A z``.

    Every probe of a block is one column of a ``BatchedPCGSolver`` solve, so each step
    costs one matrix product for the block; blocks are bounded by ``_SOLVER_BLOCK_BYTES``.
    The residual ``b - A x_k`` is recomputed once, after the solve, then the rows are
    scaled (``scale_rows``).

    Args:
        matrix: SPD system matrix, sparse CSR, shape ``(n, n)``.
        source: The probe count, step count, seed and scaling.

    Returns:
        ProbeSnapshots: ``(e_k, r_k)`` rows in probe order.

    Raises:
        SnapshotBreakdownError: If a probe's run breaks down before ``stop``.
    """
    _require_csr(matrix)
    probes = draw_probes(source.seed, source.samples, matrix, "gaussian")
    n = probes.shape[1]
    per_block = max(1, _SOLVER_BLOCK_BYTES // (n * probes.element_size()))
    solver = BatchedPCGSolver()
    iterate_blocks = []
    residual_blocks = []
    for start in range(0, probes.shape[0], per_block):
        rhs = matrix @ probes[start : start + per_block].T.contiguous()
        iterates = solver.solve(matrix, rhs, iterations=source.stop)
        iterate_blocks.append(iterates.T)
        residual_blocks.append((rhs - matrix @ iterates).T)
    iterates = torch.cat(iterate_blocks)
    residuals = torch.cat(residual_blocks)
    finite = torch.isfinite(iterates).all(dim=1) & torch.isfinite(residuals).all(dim=1)
    broken = torch.nonzero(~finite)
    if broken.numel():
        raise SnapshotBreakdownError(int(broken[0, 0]), source.stop)
    rows = ProbeSnapshots(snapshots=probes - iterates, residuals=residuals.contiguous())
    return scale_rows(rows, source.scaling)


def jacobi_probe_snapshots(matrix: torch.Tensor, source: JacobiProbeSource) -> ProbeSnapshots:
    """Draw the probes and damp each by exactly ``source.stop`` sweeps, never densifying.

    All probes sweep at once as one ``(n, N)`` block through torchalg's sparse
    ``JacobiSmoother``, one sparse-dense product per sweep.

    Args:
        matrix: SPD system matrix, sparse CSR, shape ``(n, n)``.
        source: The probe count, sweep count, seed, scaling, damping and distribution.

    Returns:
        ProbeSnapshots: ``(e_k, A e_k)`` rows in probe order.
    """
    _require_csr(matrix)
    prepared = JacobiSmoother(omega=source.omega).prepare(matrix)
    probes = draw_probes(source.seed, source.samples, matrix, source.distribution)
    columns = probes.T.contiguous()
    errors = prepared.smooth(torch.zeros_like(columns), columns, source.stop)
    rows = ProbeSnapshots(snapshots=errors.T, residuals=(matrix @ errors).T)
    return scale_rows(rows, source.scaling)


def converged_solutions(
    matrix: torch.Tensor, rhs: torch.Tensor, solutions: torch.Tensor
) -> SolutionSnapshots:
    """Record each solve's relative residual and keep the rows within the keep bound.

    Args:
        matrix: SPD system matrix, sparse CSR, shape ``(n, n)``.
        rhs: Right-hand sides, shape ``(N, n)``.
        solutions: Computed solutions, same shape.

    Returns:
        SolutionSnapshots: The rows with ``||b - A x|| / ||b|| <= SOLUTION_KEEP_RESIDUAL``,
            their residuals, and how many rows were dropped.
    """
    _require_csr(matrix)
    residuals = rhs - (matrix @ solutions.T).T
    relative = torch.linalg.vector_norm(residuals, dim=1) / torch.linalg.vector_norm(rhs, dim=1)
    keep = relative <= SOLUTION_KEEP_RESIDUAL
    kept = int(keep.sum())
    return SolutionSnapshots(
        snapshots=solutions[keep],
        relative_residuals=relative[keep],
        dropped=rhs.shape[0] - kept,
    )


def make_snapshots(case: MatrixCase, dtype: torch.dtype, device: torch.device) -> SolutionSnapshots:
    """Solve ``A x_i = b_i`` for ``POD_SNAPSHOTS`` seeded random ``b_i`` by SciPy ``splu``.

    The solves and their residuals run in ``float64`` on the CPU; the kept rows are then
    cast to ``dtype`` on ``device``. ``splu`` covers the study sizes; a failing case shows
    as dropped rows, which the caller sees in ``dropped``.

    Args:
        case: The benchmark matrix.
        dtype: dtype of the returned rows.
        device: Device of the returned rows.

    Returns:
        SolutionSnapshots: The kept solutions (the POD snapshot ensemble), their residuals
            and the dropped count.
    """
    generator = torch.Generator().manual_seed(BENCHMARK_SEED + 1)
    rhs = torch.randn(POD_SNAPSHOTS, case.n, dtype=torch.float64, generator=generator)
    solutions = splu(case.scipy_matrix.tocsc()).solve(rhs.numpy().T).T
    kept = converged_solutions(
        case.csr(torch.float64, torch.device("cpu")), rhs, torch.from_numpy(solutions.copy())
    )
    return SolutionSnapshots(
        snapshots=kept.snapshots.to(dtype=dtype, device=device),
        relative_residuals=kept.relative_residuals,
        dropped=kept.dropped,
    )
