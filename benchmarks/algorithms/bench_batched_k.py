r"""Algorithm level: ``k`` right-hand sides of one CSR matrix, four ways (``batched_k``).

Per (case, method, threads, k) cell on the CPU, float64, int32 indices, recorded as
``batched_k.<leg>`` with ``window`` ``fixed`` (``FIXED_ITERATIONS``, (a) at
``rtol = atol = 0``) or ``converge`` (``RTOL``; (a) stops each column on its own, (b) and (c)
run the slowest column's count):

- ``native_single`` (a): ``k`` ``torchalg.pcg`` calls on contiguous columns, each the
  native single-column loop;
- ``torch_batched`` (b): one ``BatchedPCGSolver.solve`` on the row-major ``(n, k)`` block,
  pinned to the torch loop (``batched_k.torch_loop``);
- ``torch_panelled_<w>`` (b'): one ``BatchedPCGSolver.solve`` per contiguous ``(n, w)``
  panel, for each ``w`` of ``batched_k.panel_widths(k)``, also on the torch loop; in the
  ``converge`` window each panel runs its own slowest column's count;
- ``native_block`` (d): one ``BatchedPCGSolver.solve`` on the block, dispatched to the
  native batched loop (``native.pcg_block``); ``native_panelled_<w>`` runs it per panel as
  (b') does. Only for methods the dispatch takes (``batched_k.runs_native_block``);
  identity and Jacobi keep the torch loop, so they have no (d);
- ``native_batched`` (c): the roofline bound of a native batched loop
  (``batched_k.native_batched_seconds`` at ``batched_k.measured_bandwidth``), not a timing:
  ``runs`` is 0.

Each measurement carries the model's ``predicted_s`` (``batched_k.predicted_seconds``). A
fixed-window cell first asserts that (a), (b) and (b') return the same iterates to
``AGREEMENT``, and that (d), whole and per panel, equals (a) bitwise where it runs, so all of them time
the same work. ``amg_gs`` also records the block apply
alone in the ``apply`` window: ``batched_k.torch_cycle`` (the torch cycle on the block)
against ``batched_k.native_cycles`` (``k`` native cycle calls), asserted equal to
``AGREEMENT``.

Run the quick subset (lap2d n = 10 000 and box3d n = 27 000, every method, k in {4, 16},
4 or 6 threads (the session's ``TORCHALG_BENCH_THREADS``), the fixed window and the AMG apply, 3 rounds; under two minutes)::

    TORCHALG_BENCH_THREADS=4 TORCHALG_BATCHED_K_ROUNDS=3 TORCHALG_BENCH_OUT=batched_k.json \
        uv run pytest benchmarks/algorithms/bench_batched_k.py -m benchmark \
        -k "(test_fixed_window or test_amg_block_apply) and (lap2d-n10000 or box3d-n27000) and (k4 or k16)"
    uv run python -m benchmarks.algorithms.batched_k --report batched_k.json

The full sweep is opt-in: drop ``-k`` (every case, k and window; over an hour, dominated
by the to-convergence cells at k = 64). ``TORCHALG_BATCHED_K_ROUNDS`` sets the timed repeats
(default ``DEFAULT_REPEATS``).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import partial

import pytest
import torch

from benchmarks.algorithms.batched_k import (
    AGREEMENT,
    APPLY_WINDOW,
    CASES,
    CPU,
    FIXED_ITERATIONS,
    KS,
    NAME,
    NATIVE_BLOCK,
    NATIVE_CYCLES,
    NATIVE_PANELLED,
    RTOL,
    THREADS,
    TORCH_CYCLE,
    TORCH_PANELLED,
    Leg,
    Method,
    SystemShape,
    amg_block_difference,
    build_preconditioner,
    columns_of,
    current_loop,
    iteration_cap,
    measured_bandwidth,
    native_batched_seconds,
    native_block_equals_columns,
    native_solve,
    panel_widths,
    panelled_solve,
    panels_of,
    per_column_difference,
    predicted_panelled_seconds,
    predicted_seconds,
    rhs_block,
    runs_native_block,
    system_matrix,
    system_shape,
    torch_loop,
)
from benchmarks.cases import MatrixCase, target_csr_cases
from benchmarks.conftest import Record
from benchmarks.execution import ExecutionSession
from benchmarks.harness import DEFAULT_REPEATS, Level, Measurement, Params, ResultSink
from torchalg.batched_cg import BatchedPCGSolver
from torchalg.preconditioners.base import Preconditioner

ROUNDS_ENV = "TORCHALG_BATCHED_K_ROUNDS"
ROUNDS = int(os.environ.get(ROUNDS_ENV, DEFAULT_REPEATS))


@pytest.fixture
def device() -> torch.device:
    """CPU only: the native legs and the model are CPU CSR."""
    return CPU


@pytest.fixture(
    scope="module",
    params=(
        *CASES,
        *(pytest.param(case, marks=pytest.mark.slow) for case in target_csr_cases()),
    ),
    ids=lambda case: case.id,
)
def batched_case(request: pytest.FixtureRequest) -> MatrixCase:
    return request.param


@pytest.fixture(scope="module")
def matrix(batched_case: MatrixCase) -> torch.Tensor:
    return system_matrix(batched_case)


@pytest.fixture(scope="module", params=list(Method), ids=str)
def method(request: pytest.FixtureRequest) -> Method:
    return request.param


@pytest.fixture(scope="module")
def prepared(method: Method, batched_case: MatrixCase, matrix: torch.Tensor) -> Preconditioner:
    return build_preconditioner(method, batched_case, matrix)


@pytest.fixture(scope="module")
def shape(matrix: torch.Tensor, prepared: Preconditioner) -> SystemShape:
    return system_shape(matrix, prepared)


@pytest.fixture(scope="module")
def amg_gs(batched_case: MatrixCase, matrix: torch.Tensor) -> Preconditioner:
    return build_preconditioner(Method.AMG_GS, batched_case, matrix)


@pytest.fixture(params=THREADS, ids=lambda threads: f"threads{threads}")
def threads(request: pytest.FixtureRequest, execution: ExecutionSession) -> int:
    """The session's profile fixes the thread count, so only its own ``threads`` cell runs."""
    if request.param != execution.profile.threads:
        pytest.skip(f"session runs {execution.profile.threads} threads (TORCHALG_BENCH_THREADS)")
    return request.param


@pytest.fixture(params=KS, ids=lambda k: f"k{k}")
def k(request: pytest.FixtureRequest) -> int:
    return request.param


@pytest.fixture
def block(matrix: torch.Tensor, k: int) -> torch.Tensor:
    return rhs_block(matrix.shape[0], k)


def _params(case: MatrixCase, method: Method, threads: int, k: int, window: str) -> Params:
    return {
        "matrix": case.id,
        "n": case.n,
        "nnz": case.nnz,
        "method": str(method),
        "threads": threads,
        "k": k,
        "window": window,
    }


def _record_legs(
    *,
    params: Params,
    matrix: torch.Tensor,
    prepared: Preconditioner,
    shape: SystemShape,
    block: torch.Tensor,
    single_maxiter: int,
    single_rtol: float,
    column_iterations: Sequence[int],
    record: Record,
    result_sink: ResultSink,
) -> None:
    """Time (a), (b), (b') and (d) where it runs, and add (c)'s bound, for one window of one cell.

    (b), (c) and (d) run the slowest column's count of ``column_iterations``, each (b')
    panel its own slowest column's.
    """
    threads, k = int(params["threads"]), block.shape[1]
    iterations = max(column_iterations)
    columns = columns_of(block)

    def predicted(leg: Leg) -> Params:
        return {"predicted_s": predicted_seconds(leg, shape, k, threads, iterations)}

    def single() -> None:
        for column in columns:
            native_solve(matrix, column, prepared, maxiter=single_maxiter, rtol=single_rtol)

    solver = BatchedPCGSolver(prepared)
    record(
        Level.ALGORITHM,
        f"{NAME}.native_single",
        params,
        single,
        repeats=ROUNDS,
        extra=predicted(Leg.NATIVE_SINGLE),
    )

    def whole() -> torch.Tensor:
        return solver.solve(matrix, block, iterations=iterations, loop=current_loop())

    with torch_loop():
        record(
            Level.ALGORITHM,
            f"{NAME}.torch_batched",
            params,
            whole,
            repeats=ROUNDS,
            extra={**predicted(Leg.TORCH_BATCHED), "iterations": iterations},
        )
    native_block = runs_native_block(matrix, prepared, block)
    if native_block:
        record(
            Level.ALGORITHM,
            f"{NAME}.{NATIVE_BLOCK}",
            params,
            whole,
            repeats=ROUNDS,
            extra={"iterations": iterations},
        )
    for width in panel_widths(k):
        panels = panels_of(block, width)
        panel_iterations = [
            max(column_iterations[start : start + width]) for start in range(0, k, width)
        ]
        panelled = partial(panelled_solve, solver, matrix, panels, panel_iterations)
        predicted_s = predicted_panelled_seconds(shape, width, threads, panel_iterations)
        with torch_loop():
            record(
                Level.ALGORITHM,
                f"{NAME}.{TORCH_PANELLED}_{width}",
                params,
                panelled,
                repeats=ROUNDS,
                extra={"predicted_s": predicted_s, "iterations": iterations},
            )
        if native_block:
            record(
                Level.ALGORITHM,
                f"{NAME}.{NATIVE_PANELLED}_{width}",
                params,
                panelled,
                repeats=ROUNDS,
                extra={"iterations": iterations},
            )
    bound = iterations * native_batched_seconds(shape, k, threads, measured_bandwidth)
    result_sink.add(
        Measurement(
            level=Level.ALGORITHM,
            name=f"{NAME}.native_batched",
            params=params,
            device=CPU.type,
            dtype="float64",
            median_s=bound,
            min_s=bound,
            runs=0,
            extra={**predicted(Leg.NATIVE_BATCHED), "iterations": iterations},
        )
    )


@pytest.mark.benchmark
def test_fixed_window(
    batched_case: MatrixCase,
    method: Method,
    matrix: torch.Tensor,
    prepared: Preconditioner,
    shape: SystemShape,
    threads: int,
    block: torch.Tensor,
    record: Record,
    result_sink: ResultSink,
) -> None:
    """``FIXED_ITERATIONS`` on every column, after checking (a), (b), (b') and (d) agree."""
    widths = panel_widths(block.shape[1])
    assert per_column_difference(matrix, prepared, block, FIXED_ITERATIONS, widths) <= AGREEMENT
    if runs_native_block(matrix, prepared, block):
        assert native_block_equals_columns(matrix, prepared, block, FIXED_ITERATIONS, widths)
    _record_legs(
        params=_params(batched_case, method, threads, block.shape[1], "fixed"),
        matrix=matrix,
        prepared=prepared,
        shape=shape,
        block=block,
        single_maxiter=FIXED_ITERATIONS,
        single_rtol=0.0,
        column_iterations=[FIXED_ITERATIONS] * block.shape[1],
        record=record,
        result_sink=result_sink,
    )


@pytest.mark.benchmark
def test_converge_window(
    batched_case: MatrixCase,
    method: Method,
    matrix: torch.Tensor,
    prepared: Preconditioner,
    shape: SystemShape,
    threads: int,
    block: torch.Tensor,
    record: Record,
    result_sink: ResultSink,
) -> None:
    """Each column to ``RTOL`` in (a); (b), (b') and (c) run the slowest column's count."""
    cap = iteration_cap(method, batched_case.n)
    counts = [
        native_solve(matrix, column, prepared, maxiter=cap, rtol=RTOL)[1].iterations
        for column in columns_of(block)
    ]
    _record_legs(
        params=_params(batched_case, method, threads, block.shape[1], "converge"),
        matrix=matrix,
        prepared=prepared,
        shape=shape,
        block=block,
        single_maxiter=cap,
        single_rtol=RTOL,
        column_iterations=counts,
        record=record,
        result_sink=result_sink,
    )


@pytest.mark.benchmark
def test_amg_block_apply(
    batched_case: MatrixCase,
    amg_gs: Preconditioner,
    threads: int,
    block: torch.Tensor,
    record: Record,
) -> None:
    """The torch cycle on the block against one native cycle per column."""
    assert amg_block_difference(amg_gs, block) <= AGREEMENT
    params = _params(batched_case, Method.AMG_GS, threads, block.shape[1], APPLY_WINDOW)
    columns = columns_of(block)

    def torch_cycle() -> None:
        with torch.inference_mode():
            amg_gs.apply(block)

    def native_cycles() -> None:
        with torch.inference_mode():
            for column in columns:
                amg_gs.apply(column)

    record(Level.ALGORITHM, f"{NAME}.{TORCH_CYCLE}", params, torch_cycle, repeats=ROUNDS)
    record(Level.ALGORITHM, f"{NAME}.{NATIVE_CYCLES}", params, native_cycles, repeats=ROUNDS)
