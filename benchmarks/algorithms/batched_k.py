"""Many right-hand sides on one CSR matrix: the traffic model, the legs and their report.

Ways to run PCG on ``k`` right-hand sides of one matrix (CPU, float64, int32 CSR
indices), timed by ``bench_batched_k.py``:

- (a) ``NATIVE_SINGLE``: ``k`` calls of ``torchalg.pcg``, each one native single-column loop
  (``native/src/pcg/block.rs``);
- (b) ``TORCH_BATCHED``: one ``BatchedPCGSolver.solve`` on the ``(n, k)`` block;
- (b') ``TORCH_PANELLED``: one ``BatchedPCGSolver.solve`` per contiguous column panel of
  ``PANEL_WIDTHS`` columns, the best width per cell reported (a panel that fits the cache
  can beat the whole block, which spills it at large ``k``);
- (c) ``NATIVE_BATCHED``: the roofline bound of a native batched loop (row-major ``(n, k)``
  blocks, one CSR pass per product, ``k``-wide row updates, per-column dots in the fixed
  chunk order): the bytes of ``iteration_bytes`` over the bandwidth at its working set,
  minimised over column panels (``native_batched_seconds``);
- (d) ``NATIVE_BLOCK``: that loop as built, ``BatchedPCGSolver.solve`` dispatched to
  ``native.pcg_block``, timed whole and per column panel; no model of its own, (c) is its
  bound. Every method has it (``runs_native_block``). (b) and (b') run inside
  ``torch_loop`` so they keep timing the torch loop.

``iteration_bytes`` counts the compulsory bytes of one iteration pass by pass, ``V = 8``
bytes per value and ``INDEX = 4`` per index, as ``docs/implementations/cost-model.md`` does.
Bytes in sequential recurrences (triangular solves, Gauss-Seidel sweeps, and the native
cycle, which is single-threaded) are kept apart and priced at one thread. The derivation
and the predicted ratios are in ``docs/rust-native.md`` C.4.

Run ``uv run python -m benchmarks.algorithms.batched_k --predict`` for the model's table
(no timing, the ``ASSUMED_*`` parameters below), and
``uv run python -m benchmarks.algorithms.batched_k --report RESULT.json`` for the measured
table of a ``bench_batched_k.py`` session.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from math import ceil, log2
from pathlib import Path

import torch

from benchmarks.algorithms.registry import REGISTRY, PreconditionerSpec, Problem, Tree
from benchmarks.cases import MatrixCase, box3d_case, lap2d_case
from benchmarks.harness import time_callable
from torchalg import LoopPolicy, _native_pcg, pcg
from torchalg.batched_cg import BatchedPCGSolver
from torchalg.models import SolverResult
from torchalg.multigrid import AMGPreconditioner, Compiled
from torchalg.preconditioners.base import Identity, Preconditioner
from torchalg.sparse.preconditioners.amg._native_cycle import NativeCycle
from torchalg.sparse.preconditioners.amg.transfer import SparseTransferOperator
from torchalg.sparse.preconditioners.ic0 import IC0Preconditioner
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner
from torchalg.utils.csr_index import compact_csr_indices

V = 8
"""Bytes per float64 value."""
INDEX = 4
"""Bytes per CSR index after ``compact_csr_indices``."""

CPU = torch.device("cpu")
CASES: tuple[MatrixCase, ...] = (
    lap2d_case(10000),
    lap2d_case(40000),
    box3d_case(2744),
    box3d_case(27000),
)
KS = (1, 4, 16, 64)
THREADS = (4, 6)
FIXED_ITERATIONS = 10
"""The consumer's window: dl-experiments traces 10 iterations per block."""
RTOL = 1e-8
"""Tolerance of the to-convergence window."""
AGREEMENT = 1e-12
"""Largest per-column relative difference between (a) and (b) for them to time equal work."""
BLOCK_SEED = 3

WORKING_VECTORS = 6
"""Block vectors live during an iteration: ``x``, ``r``, ``w``, ``d``, ``q`` and ``b``."""
TRIANGLE_GROUP = 4
"""faer's multi-column sparse triangular solve sweeps the factor once per 4 columns."""
TORCH_CYCLE_VECTOR_FACTOR = 2
"""Assumed: the torch cycle's out-of-place ops move twice the native cycle's vector bytes."""

MIN_BANDWIDTH_BYTES = 2**20
"""Smallest vector the bandwidth probe sums; below it the launch, not the bytes, is timed."""
BANDWIDTH_REPEATS = 5

# Prediction only (``--predict`` and each measurement's ``predicted_s``): parameters of
# cost-model.md's "Bounds" table, Ryzen 5 5600X, not measured here.
ASSUMED_LLC_BYTES = 32 * 2**20
ASSUMED_CACHE_BANDWIDTH = {1: 85e9, 4: 150e9, 6: 200e9}
"""Per thread count; 1 also prices the sequential bytes. 4 is interpolated between the
measured 1 and 6 (about 37 GB/s per added core), not measured."""
ASSUMED_DRAM_BANDWIDTH = 20e9
ASSUMED_LAUNCH_S = 6e-6
"""Per eager op inside a Python body (cost-model.md: 5.5 to 6.5 us)."""
ASSUMED_PCG_CALL_S = 500e-6
"""Per ``torchalg.pcg`` call outside the iterations: validation, placement, plan, the
extension's setup and first product, the result and its history. Probed at 0.50 ms for a
``maxiter = 0`` call on box3d n = 2744 at one thread under a machine load of 5, so an upper
estimate."""
ASSUMED_BATCHED_CALL_S = 100e-6
"""Per ``BatchedPCGSolver.solve`` call outside the iterations: validation and narrowing;
assumed, not probed."""
TORCH_LOOP_LAUNCHES = 8
"""``BatchedPCGSolver`` per iteration: two dots, two divisions, three updates, one product."""
AMG_GS_APPLY_LAUNCHES = 51
"""Torch cycle of the 3-level ``amg_gs`` (cost-model.md, lap2d-n1024 apply ``L``)."""


NAME = "batched_k"
"""Prefix of every measurement name."""
APPLY_WINDOW = "apply"
"""Window of the AMG block-apply measurements, recorded as ``TORCH_CYCLE``/``NATIVE_CYCLES``."""
TORCH_CYCLE = "torch_cycle"
TORCH_PANELLED = "torch_panelled"
"""Name prefix of leg (b'), one measurement ``torch_panelled_<width>`` per panel width."""
PANEL_WIDTHS = (4, 8, 16)
NATIVE_CYCLES = "native_cycles"
NATIVE_BLOCK = "native_block"
"""Leg (d): one ``BatchedPCGSolver.solve`` dispatched to the native batched loop
(``native.pcg_block``); ``native_panelled_<width>`` runs it once per panel instead."""
NATIVE_PANELLED = "native_panelled"


class Method(StrEnum):
    """The preconditioners compared; each but the identity is a CSR registry spec."""

    IDENTITY = "identity"
    JACOBI = "jacobi"
    IC0 = "ic0"
    AMG_GS = "amg_gs"


class Leg(StrEnum):
    """The three ways to run ``k`` right-hand sides."""

    NATIVE_SINGLE = "a"
    TORCH_BATCHED = "b"
    NATIVE_BATCHED = "c"


@dataclass(frozen=True, slots=True)
class CsrSize:
    """Rows and stored entries of one CSR matrix."""

    rows: int
    entries: int

    @property
    def bytes(self) -> int:
        """One read of values, column indices and row pointers."""
        return (V + INDEX) * self.entries + INDEX * (self.rows + 1)


@dataclass(frozen=True, slots=True)
class IdentityShape:
    """``w = r``."""


@dataclass(frozen=True, slots=True)
class JacobiShape:
    """``w = D^-1 r``."""


@dataclass(frozen=True, slots=True)
class IC0Shape:
    """Two triangular solves with the IC(0) factor and its transpose, each stored as CSR."""

    lower: CsrSize
    upper: CsrSize


@dataclass(frozen=True, slots=True)
class AMGLevel:
    """One non-coarsest level: its matrix and both transfers."""

    matrix: CsrSize
    prolongation: CsrSize
    restriction: CsrSize


@dataclass(frozen=True, slots=True)
class AMGShape:
    """A Gauss-Seidel V-cycle over ``levels`` and a dense LU of ``coarse_rows`` unknowns."""

    levels: tuple[AMGLevel, ...]
    coarse_rows: int
    n_pre: int
    n_post: int


type PreconditionerShape = IdentityShape | JacobiShape | IC0Shape | AMGShape


@dataclass(frozen=True, slots=True)
class SystemShape:
    """Everything the traffic model needs of one (matrix, preconditioner) pair."""

    matrix: CsrSize
    preconditioner: PreconditionerShape

    @property
    def n(self) -> int:
        return self.matrix.rows

    @property
    def stored_bytes(self) -> int:
        """Bytes of every matrix one iteration reads: the system and the preconditioner's."""
        match self.preconditioner:
            case IdentityShape():
                return self.matrix.bytes
            case JacobiShape():
                return self.matrix.bytes + V * self.n
            case IC0Shape(lower=lower, upper=upper):
                return self.matrix.bytes + lower.bytes + upper.bytes
            case AMGShape(levels=levels, coarse_rows=coarse):
                transfers = sum(lv.prolongation.bytes + lv.restriction.bytes for lv in levels)
                return (
                    self.matrix.bytes
                    + transfers
                    + V * coarse * coarse
                    + sum(lv.matrix.bytes for lv in levels[1:])
                )


@dataclass(frozen=True, slots=True)
class Cost:
    """Bytes of one iteration: row-parallel passes and sequential recurrences."""

    parallel: float
    sequential: float

    @property
    def total(self) -> float:
        return self.parallel + self.sequential

    def __add__(self, other: Cost) -> Cost:
        """Sequential composition: both parts add."""
        return Cost(self.parallel + other.parallel, self.sequential + other.sequential)

    def __mul__(self, factor: float) -> Cost:
        """``factor`` repetitions."""
        return Cost(self.parallel * factor, self.sequential * factor)


def _cycle(shape: AMGShape, k: int, vector_factor: float) -> tuple[float, float]:
    """``(matrix bytes, vector bytes)`` of one V-cycle on ``k`` columns from the zero guess.

    Per level: ``n_pre`` sweeps from zero and ``n_post`` from ``x`` (each streams the matrix
    once and reads ``b``, reads and writes ``x``: 3 vectors), ``U x`` once before the
    post-smoothing (half the off-diagonal entries), the residual (matrix, 3 vectors),
    the restriction (``R``, one fine and one coarse vector), the prolongation and correction
    (``P``, one coarse vector, ``P e`` written then added to ``x``: 4 fine vectors); then
    the coarse LU (``c^2`` values, 2 coarse vectors).
    """
    matrices = 0.0
    vectors = 0.0
    sweeps = shape.n_pre + shape.n_post
    for level in shape.levels:
        a = level.matrix
        strict_upper = CsrSize(a.rows, (a.entries - a.rows) // 2)
        matrices += (sweeps + 1) * a.bytes + strict_upper.bytes
        matrices += level.prolongation.bytes + level.restriction.bytes
        fine, coarse = V * a.rows, V * level.restriction.rows
        vectors += (3 * sweeps + 3 + 1 + 4) * fine + 2 * coarse
    matrices += V * shape.coarse_rows**2
    vectors += 2 * V * shape.coarse_rows
    return matrices, vectors * k * vector_factor


def _gauss_seidel_bytes(shape: AMGShape, k: int, vector_factor: float) -> float:
    """The part of ``_cycle`` inside the sweeps: the sequential recurrences."""
    sweeps = shape.n_pre + shape.n_post
    total = 0.0
    for level in shape.levels:
        a = level.matrix
        strict_upper = CsrSize(a.rows, (a.entries - a.rows) // 2)
        total += sweeps * (a.bytes + 3 * V * a.rows * k * vector_factor) + strict_upper.bytes
    return total + V * shape.coarse_rows**2


def _native_loop(shape: SystemShape, k: int, *, serial_cycle: bool) -> Cost:
    """One iteration of the native loop's passes, each ``k`` columns wide.

    Direction ``d = w + beta d`` (3 vectors), product ``q = A d`` with its ``(d, q)``
    partials (matrix, ``d`` read, ``q`` written), update of ``x`` and ``r`` with the
    ``(r, r)`` partials (6 vectors), as ``pcg/block.rs`` fuses them.
    """
    vn = V * shape.n * k
    loop = Cost(shape.matrix.bytes + 11 * vn, 0.0)
    match shape.preconditioner:
        case IdentityShape():
            # Applied ahead in the update pass: ``w_next`` written.
            return loop + Cost(vn, 0.0)
        case JacobiShape():
            # Ahead too: the diagonal read once for all columns, ``w_next`` written.
            return loop + Cost(V * shape.n + vn, 0.0)
        case IC0Shape(lower=lower, upper=upper):
            # Copy ``r`` into ``w`` and the ``(r, w)`` dot; each substitution streams its
            # triangle and reads and writes ``w``.
            return loop + Cost(4 * vn, lower.bytes + upper.bytes + 4 * vn)
        case AMGShape() as cycle:
            matrices, vectors = _cycle(cycle, k, 1)
            dot = Cost(2 * vn, 0.0)
            if serial_cycle:
                return loop + dot + Cost(0.0, matrices + vectors)
            sequential = _gauss_seidel_bytes(cycle, k, 1)
            return loop + dot + Cost(matrices + vectors - sequential, sequential)


def _torch_batched(shape: SystemShape, k: int) -> Cost:
    """One ``BatchedPCGSolver`` iteration on an ``(n, k)`` block.

    ``vecdot`` of ``(r, w)`` and of ``(d, q)`` (2 vectors each), the direction ``addcmul``
    (3), the SpMM (matrix, 2) and the two update ``addcmul`` (3 each): 15 block passes.
    """
    vn = V * shape.n * k
    loop = Cost(shape.matrix.bytes + 15 * vn, 0.0)
    match shape.preconditioner:
        case IdentityShape():
            # ``w`` is ``r``: the ``(r, w)`` dot reads one block.
            return loop + Cost(-vn, 0.0)
        case JacobiShape():
            return loop + Cost(V * shape.n + 2 * vn, 0.0)
        case IC0Shape(lower=lower, upper=upper):
            # Per triangle, in the extension on one thread: a row- to column-major copy in
            # (2), the solve in place (2), a copy out (2); the factor once per 4 columns.
            sweeps = ceil(k / TRIANGLE_GROUP)
            return loop + Cost(0.0, sweeps * (lower.bytes + upper.bytes) + 12 * vn)
        case AMGShape() as cycle:
            matrices, vectors = _cycle(cycle, k, TORCH_CYCLE_VECTOR_FACTOR)
            sequential = _gauss_seidel_bytes(cycle, k, TORCH_CYCLE_VECTOR_FACTOR)
            return loop + Cost(matrices + vectors - sequential, sequential)


def iteration_bytes(leg: Leg, shape: SystemShape, k: int) -> Cost:
    """Compulsory bytes of one iteration of ``leg`` on ``k`` right-hand sides."""
    match leg:
        case Leg.NATIVE_SINGLE:
            return _native_loop(shape, 1, serial_cycle=True) * k
        case Leg.TORCH_BATCHED:
            return _torch_batched(shape, k)
        case Leg.NATIVE_BATCHED:
            return _native_loop(shape, k, serial_cycle=False)


def working_set(shape: SystemShape, k: int) -> float:
    """Bytes one iteration touches on ``k`` columns: the matrices and the live block."""
    return shape.stored_bytes + WORKING_VECTORS * V * shape.n * k


type Bandwidth = Callable[[float, int], float]
"""``(working-set bytes, threads) -> bytes per second``."""


def seconds(cost: Cost, working: float, threads: int, bandwidth: Bandwidth) -> float:
    """Roofline time of ``cost``: sequential bytes at one thread's bandwidth."""
    return cost.parallel / bandwidth(working, threads) + cost.sequential / bandwidth(working, 1)


def _panel_widths(k: int) -> Iterator[int]:
    return (width for width in range(1, k + 1) if k % width == 0)


def native_batched_seconds(shape: SystemShape, k: int, threads: int, bandwidth: Bandwidth) -> float:
    """Bound of leg (c) per iteration: ``k / w`` panels of ``w`` columns, best ``w``.

    A whole ``(n, 64)`` block can spill the last-level cache that ``k`` single solves stay
    in; panels that fit trade one matrix read per panel for cache bandwidth.
    """
    return min(
        (k // width)
        * seconds(
            iteration_bytes(Leg.NATIVE_BATCHED, shape, width),
            working_set(shape, width),
            threads,
            bandwidth,
        )
        for width in _panel_widths(k)
    )


def assumed_bandwidth(working: float, threads: int) -> float:
    """cost-model.md's bandwidths: cache-resident below the L3 size, else DRAM."""
    if working > ASSUMED_LLC_BYTES:
        return ASSUMED_DRAM_BANDWIDTH
    return ASSUMED_CACHE_BANDWIDTH[threads]


def _apply_launches(shape: PreconditionerShape) -> int:
    match shape:
        case IdentityShape():
            return 0
        case JacobiShape():
            return 1
        case IC0Shape():
            # Two extension calls, each with its contiguous copy and numpy round trip.
            return 6
        case AMGShape():
            return AMG_GS_APPLY_LAUNCHES


def predicted_panelled_seconds(
    shape: SystemShape, width: int, threads: int, panel_iterations: Sequence[int]
) -> float:
    """Model time of leg (b'): one leg (b) call of ``width`` columns per panel."""
    return sum(
        predicted_seconds(Leg.TORCH_BATCHED, shape, width, threads, iterations)
        for iterations in panel_iterations
    )


def predicted_seconds(leg: Leg, shape: SystemShape, k: int, threads: int, iterations: int) -> float:
    """Model time of a whole call (or ``k`` calls) at the ``ASSUMED_*`` parameters."""
    match leg:
        case Leg.NATIVE_SINGLE:
            one = iteration_bytes(leg, shape, 1)
            per_call = iterations * seconds(one, working_set(shape, 1), threads, assumed_bandwidth)
            return k * (per_call + ASSUMED_PCG_CALL_S)
        case Leg.TORCH_BATCHED:
            launches = TORCH_LOOP_LAUNCHES + _apply_launches(shape.preconditioner)
            # The finiteness check reads the matrix values once per call.
            validation = V * shape.matrix.entries / assumed_bandwidth(shape.matrix.bytes, threads)
            per_iteration = seconds(
                iteration_bytes(leg, shape, k), working_set(shape, k), threads, assumed_bandwidth
            )
            return (
                iterations * (per_iteration + launches * ASSUMED_LAUNCH_S)
                + ASSUMED_BATCHED_CALL_S
                + validation
            )
        case Leg.NATIVE_BATCHED:
            return iterations * native_batched_seconds(shape, k, threads, assumed_bandwidth)


_loop: LoopPolicy = LoopPolicy.AUTO


def current_loop() -> LoopPolicy:
    """The loop policy ``BatchedPCGSolver`` solves here run under: ``TORCH`` inside ``torch_loop``."""
    return _loop


@contextmanager
def torch_loop() -> Iterator[None]:
    """Keep ``BatchedPCGSolver`` on its torch loop inside the body: legs (b) and (b').

    ``BatchedPCGSolver`` dispatches a CPU CSR call to the native batched loop; the solves
    this module makes pass ``current_loop()``, which is ``LoopPolicy.TORCH`` in the body.
    """
    global _loop
    previous, _loop = _loop, LoopPolicy.TORCH
    try:
        yield
    finally:
        _loop = previous


@contextmanager
def torch_threads(threads: int) -> Iterator[None]:
    """Run the body on ``threads`` torch threads; the native pool follows the same count."""
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@cache
def _probe(elements: int, threads: int) -> float:
    vector = torch.ones(elements, dtype=torch.float64)
    with torch_threads(threads):
        median = time_callable(vector.sum, device=CPU, repeats=BANDWIDTH_REPEATS)[0]
    return elements * V / median


def measured_bandwidth(working: float, threads: int) -> float:
    """Read bandwidth of ``torch.sum`` over a float64 vector of about ``working`` bytes.

    A STREAM-like read-only kernel at the given thread count; the size is rounded up to a
    power of two so a session probes each size once.
    """
    size = max(working, MIN_BANDWIDTH_BYTES)
    return _probe(2 ** ceil(log2(size / V)), threads)


def _spec(method: Method) -> PreconditionerSpec:
    # The identity shares Jacobi's iteration cap: the Laplacians have a constant diagonal.
    name = "jacobi" if method is Method.IDENTITY else str(method)
    return next(spec for spec in REGISTRY if spec.name == name and spec.tree is Tree.CSR)


def iteration_cap(method: Method, n: int) -> int:
    """The registry's PCG cap for ``method`` at size ``n``."""
    return _spec(method).max_iterations(n)


def build_preconditioner(method: Method, case: MatrixCase, matrix: torch.Tensor) -> Preconditioner:
    """``method`` set up on ``matrix``, configured as its CSR registry spec."""
    if method is Method.IDENTITY:
        return Identity()
    spec = _spec(method)
    # Jacobi, IC(0) and amg_gs ignore the POD fit data, so the problem carries none.
    empty = torch.empty(0, case.n, dtype=matrix.dtype)
    problem = Problem(case, matrix, empty, empty, empty)
    return spec.fresh(problem).setup(spec.operand(problem))


def csr_size(matrix: torch.Tensor) -> CsrSize:
    return CsrSize(matrix.shape[0], matrix.values().numel())


def system_shape(matrix: torch.Tensor, preconditioner: Preconditioner) -> SystemShape:
    """The traffic model's view of ``matrix`` and its set-up ``preconditioner``."""
    size = csr_size(matrix)
    return SystemShape(size, _preconditioner_shape(size, preconditioner))


def _preconditioner_shape(size: CsrSize, preconditioner: Preconditioner) -> PreconditionerShape:
    if isinstance(preconditioner, Identity):
        return IdentityShape()
    if isinstance(preconditioner, AMGPreconditioner):
        return _amg_shape(preconditioner)
    if isinstance(preconditioner, JacobiPreconditioner):
        return JacobiShape()
    if isinstance(preconditioner, IC0Preconditioner):
        # IC(0) keeps the lower pattern of A, diagonal included, in each triangle.
        triangle = CsrSize(size.rows, (size.entries + size.rows) // 2)
        return IC0Shape(triangle, triangle)
    raise TypeError(f"no traffic model for {type(preconditioner).__name__}")


def _amg_shape(preconditioner: AMGPreconditioner) -> AMGShape:
    # The traffic model needs the sizes of the transfers too; ``hierarchy_facts`` has only
    # the level matrices', so the prepared levels are read directly.
    hierarchy = preconditioner._hierarchy
    form = preconditioner.cycle_form()
    if hierarchy is None or not (
        isinstance(form, Compiled) and isinstance(form.cycle, NativeCycle)
    ):
        raise ValueError("amg_gs must be set up with its native Gauss-Seidel cycle")
    levels = []
    for level in hierarchy.fine:
        transfer = level.transfer
        if not isinstance(transfer, SparseTransferOperator):
            raise TypeError("amg_gs levels must use sparse transfers")
        levels.append(
            AMGLevel(
                csr_size(level.matrix),
                csr_size(transfer.prolongation),
                csr_size(transfer.restriction),
            )
        )
    return AMGShape(
        tuple(levels),
        hierarchy.coarsest.matrix.shape[0],
        form.cycle.shape.n_pre,
        form.cycle.shape.n_post,
    )


def system_matrix(case: MatrixCase) -> torch.Tensor:
    """``case`` as float64 CSR with int32 indices, as placement hands it to a solve."""
    return compact_csr_indices(case.csr(torch.float64, CPU))


def rhs_block(n: int, k: int) -> torch.Tensor:
    """``k`` seeded right-hand sides, one per column of a row-major ``(n, k)`` block."""
    generator = torch.Generator().manual_seed(BLOCK_SEED)
    return torch.randn(n, k, dtype=torch.float64, generator=generator)


def native_solve(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    preconditioner: Preconditioner,
    *,
    maxiter: int,
    rtol: float,
) -> tuple[torch.Tensor, SolverResult]:
    """One single-column ``pcg`` call; ``rtol = 0`` runs exactly ``maxiter`` iterations."""
    return pcg(
        matrix, rhs, preconditioner=preconditioner, rtol=rtol, atol=0.0, maxiter=maxiter, device=CPU
    )


def columns_of(block: torch.Tensor) -> list[torch.Tensor]:
    """Each column of ``block`` as its own contiguous vector, as a per-column caller has it."""
    return [block[:, j].contiguous() for j in range(block.shape[1])]


def panel_widths(k: int) -> tuple[int, ...]:
    """Leg (b')'s widths for ``k`` columns: those of ``PANEL_WIDTHS`` splitting ``k`` in two or more.

    A panel as wide as the block is leg (b) itself.
    """
    return tuple(width for width in PANEL_WIDTHS if width < k and k % width == 0)


def panels_of(block: torch.Tensor, width: int) -> list[torch.Tensor]:
    """``block``'s columns as contiguous ``(n, width)`` panels, the last one narrower if need be."""
    return [panel.contiguous() for panel in block.split(width, dim=1)]


def panelled_solve(
    solver: BatchedPCGSolver,
    matrix: torch.Tensor,
    panels: Sequence[torch.Tensor],
    panel_iterations: Sequence[int],
) -> torch.Tensor:
    """Leg (b'): one ``solver.solve`` per panel, its iterates joined back into the block."""
    return torch.cat(
        [
            solver.solve(matrix, panel, iterations=iterations, loop=current_loop())
            for panel, iterations in zip(panels, panel_iterations, strict=True)
        ],
        dim=1,
    )


def _relative_difference(reference: torch.Tensor, other: torch.Tensor) -> float:
    norm = torch.linalg.vector_norm
    return float((norm(other - reference, dim=0) / norm(reference, dim=0)).max())


def _single_columns(
    matrix: torch.Tensor, preconditioner: Preconditioner, block: torch.Tensor, iterations: int
) -> torch.Tensor:
    """Leg (a)'s iterates after ``iterations``, stacked back into a block."""
    return torch.stack(
        [
            native_solve(matrix, column, preconditioner, maxiter=iterations, rtol=0.0)[0]
            for column in columns_of(block)
        ],
        dim=1,
    )


def _block_solves(
    matrix: torch.Tensor,
    preconditioner: Preconditioner,
    block: torch.Tensor,
    iterations: int,
    widths: Sequence[int],
) -> list[torch.Tensor]:
    """``BatchedPCGSolver`` on the whole block, then once per panel at each of ``widths``."""
    solver = BatchedPCGSolver(preconditioner)
    solves = [solver.solve(matrix, block, iterations=iterations, loop=current_loop())]
    for width in widths:
        panels = panels_of(block, width)
        solves.append(panelled_solve(solver, matrix, panels, [iterations] * len(panels)))
    return solves


def per_column_difference(
    matrix: torch.Tensor,
    preconditioner: Preconditioner,
    block: torch.Tensor,
    iterations: int,
    widths: Sequence[int] = (),
) -> float:
    """Largest relative difference from leg (a)'s columns after ``iterations``.

    Over leg (b) and leg (b') at each of ``widths``, both on the torch loop.
    """
    with torch_loop():
        candidates = _block_solves(matrix, preconditioner, block, iterations, widths)
    single = _single_columns(matrix, preconditioner, block, iterations)
    return max(_relative_difference(single, candidate) for candidate in candidates)


def runs_native_block(
    matrix: torch.Tensor, preconditioner: Preconditioner, block: torch.Tensor
) -> bool:
    """Whether ``BatchedPCGSolver`` dispatches this cell to the native batched loop: leg (d)."""
    plan = _native_pcg.batched_pcg_plan(matrix=matrix, b=block, preconditioner=preconditioner)
    return isinstance(plan, _native_pcg.BatchedPcgPlan)


def native_block_equals_columns(
    matrix: torch.Tensor,
    preconditioner: Preconditioner,
    block: torch.Tensor,
    iterations: int,
    widths: Sequence[int] = (),
) -> bool:
    """Whether leg (d), whole and at each of ``widths``, equals leg (a)'s columns bitwise."""
    candidates = _block_solves(matrix, preconditioner, block, iterations, widths)
    single = _single_columns(matrix, preconditioner, block, iterations)
    return all(torch.equal(single, candidate) for candidate in candidates)


def amg_block_difference(preconditioner: Preconditioner, block: torch.Tensor) -> float:
    """Largest relative difference between the torch cycle on ``block`` and per-column cycles."""
    with torch.inference_mode():
        batched = preconditioner.apply(block)
        single = [preconditioner.apply(column) for column in columns_of(block)]
    return _relative_difference(torch.stack(single, dim=1), batched)


def _predict() -> None:
    print(
        f"{'case':14} {'method':8} {'p':>2} {'k':>3} {'a ms':>9} {'b ms':>9} "
        f"{'b2 ms':>9} {'c ms':>9} {'S':>6}"
    )
    for case in CASES:
        matrix = system_matrix(case)
        for method in Method:
            with torch_threads(1):
                shape = system_shape(matrix, build_preconditioner(method, case, matrix))
            for threads in THREADS:
                for k in KS:
                    a, b, c = (
                        predicted_seconds(leg, shape, k, threads, FIXED_ITERATIONS) for leg in Leg
                    )
                    panelled = min(
                        (
                            predicted_panelled_seconds(
                                shape, width, threads, [FIXED_ITERATIONS] * (k // width)
                            )
                            for width in panel_widths(k)
                        ),
                        default=float("nan"),
                    )
                    best = min(a, b, panelled) if panel_widths(k) else min(a, b)
                    print(
                        f"{case.id:14} {method:8} {threads:2d} {k:3d} {a * 1e3:9.3f} "
                        f"{b * 1e3:9.3f} {panelled * 1e3:9.3f} {c * 1e3:9.3f} {best / c:6.2f}"
                    )


type _Cell = tuple[str, str, int, int, str]


def _cells(path: Path) -> dict[_Cell, dict[str, float]]:
    cells: dict[_Cell, dict[str, float]] = {}
    for m in json.loads(path.read_text())["measurements"]:
        if not m["name"].startswith(f"{NAME}."):
            continue
        p = m["params"]
        key = (p["matrix"], p["method"], p["threads"], p["k"], p["window"])
        cells.setdefault(key, {})[m["name"].removeprefix(f"{NAME}.")] = m["median_s"]
    return cells


def _panels(legs: dict[str, float], prefix: str) -> list[tuple[float, int]]:
    """``(seconds, width)`` of every panel width the cell timed under ``prefix``."""
    return sorted(
        (seconds, int(name.removeprefix(f"{prefix}_")))
        for name, seconds in legs.items()
        if name.startswith(f"{prefix}_")
    )


def _best_panel(legs: dict[str, float]) -> tuple[float, int]:
    """Leg (b')'s fastest width and its time; ``(nan, 0)`` when the cell has no panels."""
    return min(_panels(legs, TORCH_PANELLED), default=(float("nan"), 0))


def _report(path: Path) -> None:
    """Measured tables of a session: the legs, the native panels, then the AMG apply.

    ``b2`` is leg (b') at its best panel width ``w``; ``S = min(a, b, b') / c`` and leg (d)
    against both. The native-panel table gives ``d / native_panelled_<w>`` per width, so a
    ratio above 1 is a panel width that beats the whole block.
    """
    cells = _cells(path)
    print(
        f"{'case':14} {'method':8} {'p':>2} {'k':>3} {'window':8} "
        f"{'a ms':>9} {'b ms':>9} {'b2 ms':>9} {'w':>2} {'c ms':>9} {'S':>6} "
        f"{'d ms':>9} {'d/min':>6} {'d/c':>6}"
    )
    for (case, method, threads, k, window), legs in sorted(cells.items()):
        if window == APPLY_WINDOW:
            continue
        a, b, c = (legs.get(leg.name.lower(), float("nan")) for leg in Leg)
        panelled, width = _best_panel(legs)
        best = min(a, b, panelled) if width else min(a, b)
        d = legs.get(NATIVE_BLOCK, float("nan"))
        print(
            f"{case:14} {method:8} {threads:2d} {k:3d} {window:8} "
            f"{a * 1e3:9.3f} {b * 1e3:9.3f} {panelled * 1e3:9.3f} {width:2d} "
            f"{c * 1e3:9.3f} {best / c:6.2f} {d * 1e3:9.3f} {d / best:6.2f} {d / c:6.2f}"
        )
    print(f"\n{'case':14} {'method':8} {'p':>2} {'k':>3} {'d ms':>9}  d / native panel of width w")
    for (case, method, threads, k, window), legs in sorted(cells.items()):
        native_panels = _panels(legs, NATIVE_PANELLED)
        if window == APPLY_WINDOW or not native_panels:
            continue
        d = legs[NATIVE_BLOCK]
        ratios = "  ".join(f"w{width}: {d / seconds:5.2f}" for seconds, width in native_panels)
        print(f"{case:14} {method:8} {threads:2d} {k:3d} {d * 1e3:9.3f}  {ratios}")
    print(f"\n{'case':14} {'p':>2} {'k':>3} {'torch ms':>9} {'k x native ms':>13} {'ratio':>6}")
    for (case, _method, threads, k, window), legs in sorted(cells.items()):
        if window != APPLY_WINDOW:
            continue
        torch_s, native_s = legs[TORCH_CYCLE], legs[NATIVE_CYCLES]
        print(
            f"{case:14} {threads:2d} {k:3d} {torch_s * 1e3:9.3f} {native_s * 1e3:13.3f} "
            f"{native_s / torch_s:6.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--predict", action="store_true", help="print the model's table")
    group.add_argument("--report", type=Path, help="print the table of a session's JSON")
    arguments = parser.parse_args()
    if arguments.predict:
        _predict()
    else:
        _report(arguments.report)


if __name__ == "__main__":
    main()
