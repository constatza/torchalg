"""PyAMG against the torchalg CSR AMG variants: setup, one PCG solve, iterations, levels.

Run: ``uv run python -m benchmarks.throughput.vs_pyamg [--n 5000]`` (CPU).
The methods are related, not identical: PyAMG has classical Ruge-Stuben (RS or
compatible-relaxation splitting), smoothed and adaptive smoothed aggregation; torchalg has
smoothed aggregation, adaptive SA, BootCMatch and bootstrap AMG. The table answers whether
each family sits within the same order of magnitude, not which implementation is faster on
an equal algorithm. PyAMG runs on scipy's single-threaded kernels; torchalg runs at
``THREADS`` torch threads. Both stop at a relative residual of ``RTOL`` from a zero initial
guess with conjugate-gradient acceleration.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np
import pyamg
import torch
from scipy.sparse import csr_matrix

from benchmarks.cases import MatrixCase, box3d_case, lap2d_case
from benchmarks.harness import time_callable
from torchalg import pcg
from torchalg.multigrid import AMGPreconditioner
from torchalg.multigrid.depth import CoarseSizeLimit
from torchalg.preconditioners.base import MatrixSetupPreconditioner
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAPreconditioner
from torchalg.sparse.preconditioners.amg.bootcmatch import BootCMatchPreconditioner
from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg

DEFAULT_N = 5000
RTOL = 1e-8
MAX_ITERATIONS = 5000
REPEATS = 3
THREADS = 4
CPU = torch.device("cpu")
SEED = 0
AMG_LEVELS = 3
AMG_DEPTH = CoarseSizeLimit(max_coarse=1, max_levels=AMG_LEVELS)
AMG_THETA = 0.02
"""Aggregation settings of ``time_to_solution``; ``box3d`` needs the low threshold."""

PyamgBuild = Callable[[csr_matrix], pyamg.multilevel.MultilevelSolver]

PYAMG_METHODS: dict[str, PyamgBuild] = {
    "pyamg RS": pyamg.ruge_stuben_solver,
    # Closest PyAMG relative of bootstrap AMG: compatible-relaxation C/F splitting with
    # classical (not least-squares) interpolation; PyAMG has no bootstrap setup.
    "pyamg RS-CR": lambda matrix: pyamg.ruge_stuben_solver(matrix, CF="CR"),
    "pyamg SA": pyamg.smoothed_aggregation_solver,
    "pyamg aSA": lambda matrix: pyamg.aggregation.adaptive_sa_solver(matrix)[0],
    # Closest PyAMG relative of BootCMatch: Notay's double pairwise aggregation.
    "pyamg pairwise": pyamg.aggregation.pairwise_solver,
}

TORCHALG_METHODS: dict[str, Callable[[], MatrixSetupPreconditioner]] = {
    "ta SA": lambda: vcycle_amg(depth=AMG_DEPTH, theta=AMG_THETA),
    "ta aSA": AdaptiveSAPreconditioner,
    "ta BootCMatch": lambda: BootCMatchPreconditioner(seed=SEED),
    "ta BAMG": lambda: BootstrapAMGPreconditioner(seed=SEED),
}


def _pyamg_row(
    name: str, build: PyamgBuild, case: MatrixCase
) -> tuple[str, float, float, int, str]:
    matrix = case.scipy_matrix.tocsr().astype(np.float64)
    rhs = case.rhs(torch.float64, CPU).numpy().copy()
    setup_s = time_callable(lambda: build(matrix), device=CPU, repeats=REPEATS)[0]
    solver = build(matrix)
    residuals: list[float] = []
    solver.solve(rhs, tol=RTOL, accel="cg", maxiter=MAX_ITERATIONS, residuals=residuals)
    solve_s = time_callable(
        lambda: solver.solve(rhs, tol=RTOL, accel="cg", maxiter=MAX_ITERATIONS),
        device=CPU,
        repeats=REPEATS,
    )[0]
    # PyAMG records the initial residual too.
    return name, setup_s, solve_s, len(residuals) - 1, str(len(solver.levels))


def _torchalg_row(
    name: str, build: Callable[[], MatrixSetupPreconditioner], case: MatrixCase
) -> tuple[str, float, float, int, str]:
    matrix = case.csr(torch.float64, CPU)
    rhs = case.rhs(torch.float64, CPU)
    setup_s = time_callable(lambda: build().setup(matrix), device=CPU, repeats=REPEATS)[0]
    preconditioner = build().setup(matrix)
    solve = lambda: pcg(
        matrix, rhs, preconditioner=preconditioner, rtol=RTOL, maxiter=MAX_ITERATIONS, device=CPU
    )
    _, result = solve()
    solve_s = time_callable(solve, device=CPU, repeats=REPEATS)[0]
    # BootCMatch composes several hierarchies, so it has no single level count.
    levels = str(preconditioner.n_levels) if isinstance(preconditioner, AMGPreconditioner) else "-"
    return name, setup_s, solve_s, int(result.iterations), levels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="target matrix order")
    n = parser.parse_args().n
    torch.set_num_threads(THREADS)
    print(f"{'case':14} {'method':14} {'setup ms':>9} {'solve ms':>9} {'iters':>6} {'levels':>6}")
    for case in (lap2d_case(n), box3d_case(n)):
        rows = [_pyamg_row(name, build, case) for name, build in PYAMG_METHODS.items()]
        rows += [_torchalg_row(name, build, case) for name, build in TORCHALG_METHODS.items()]
        for name, setup_s, solve_s, iterations, levels in rows:
            print(
                f"{case.id:14} {name:14} {setup_s * 1e3:9.1f} {solve_s * 1e3:9.1f} "
                f"{iterations:6d} {levels:>6}"
            )


if __name__ == "__main__":
    main()
