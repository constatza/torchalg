"""Time to solution per preconditioner: setup, per-solve cost, and break-even against Jacobi.

Run: ``uv run python -m benchmarks.throughput.time_to_solution`` (CPU, CSR tree).
For each case and method: setup seconds, one PCG solve to ``RTOL`` (median), iteration
count, and the smallest number of right-hand sides ``k*`` for which setup plus ``k``
solves costs no more than Jacobi's setup plus ``k`` Jacobi-PCG solves
(``benchmarks.compare.break_even_k``; ``inf`` if no ``k`` qualifies).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import torch

from benchmarks.algorithms.registry import (
    AMG_DEPTH,
    POD_RANK,
    SPARSE_BOOTSTRAP_CAP,
    pod_snapshots,
)
from benchmarks.cases import MatrixCase, lap2d_case, large_csr_cases
from benchmarks.compare import break_even_k
from benchmarks.harness import time_callable
from torchalg import pcg
from torchalg.multigrid import AMGPreconditioner, VCycle
from torchalg.multigrid.depth import LevelCount
from torchalg.preconditioners.base import MatrixSetupPreconditioner
from torchalg.preconditioners.implementations.pod import PODCoarseningStrategy
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAPreconditioner
from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner
from torchalg.sparse.preconditioners.amg.coarse_solve import dense_lu_coarse_solver
from torchalg.sparse.preconditioners.amg.smoothers import resolve_jacobi_default
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.sparse.preconditioners.ic0 import IC0Preconditioner
from torchalg.sparse.preconditioners.ilu import ILUPreconditioner
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner
from torchalg.utils.pod_basis import BasisRoute, FixedRank, fit_pod
from torchalg.utils.spans import Snapshots

CASES = (lap2d_case(10000), *large_csr_cases())
RTOL = 1e-8
MAX_ITERATIONS = 5000
REPEATS = 3
CPU = torch.device("cpu")
AMG_THETA = 0.02


def _pod(case: MatrixCase) -> MatrixSetupPreconditioner:
    basis = fit_pod(
        Snapshots(pod_snapshots(case, torch.float64, CPU)), FixedRank(POD_RANK), BasisRoute.SVD
    )
    return AMGPreconditioner(
        coarsening=PODCoarseningStrategy(basis),
        cycle=VCycle(
            resolve_jacobi_default(None, None),
            n_pre=2,
            n_post=2,
            coarse_solver_factory=dense_lu_coarse_solver,
        ),
        depth=LevelCount(2),
        linear=True,
    )


def _methods(case: MatrixCase) -> dict[str, Callable[[], MatrixSetupPreconditioner]]:
    methods: dict[str, Callable[[], MatrixSetupPreconditioner]] = {
        "jacobi": JacobiPreconditioner,
        "ic0": IC0Preconditioner,
        "ilu": ILUPreconditioner,
        "amg": lambda: vcycle_amg(depth=AMG_DEPTH, theta=AMG_THETA),
        "adaptive_sa": AdaptiveSAPreconditioner,
        "pod2g": lambda: _pod(case),
    }
    if case.n <= SPARSE_BOOTSTRAP_CAP:
        methods["bootstrap"] = BootstrapAMGPreconditioner
    return methods


def _run_case(case: MatrixCase) -> None:
    matrix = case.csr(torch.float64, CPU)
    rhs = case.rhs(torch.float64, CPU)
    rows: list[tuple[str, float, float, int]] = []
    for name, build in _methods(case).items():
        start = time.perf_counter()
        preconditioner = build().setup(matrix)
        setup_s = time.perf_counter() - start
        _, result = pcg(
            matrix,
            rhs,
            preconditioner=preconditioner,
            rtol=RTOL,
            maxiter=MAX_ITERATIONS,
            device=CPU,
        )
        solve_s = time_callable(
            lambda p=preconditioner: pcg(
                matrix, rhs, preconditioner=p, rtol=RTOL, maxiter=MAX_ITERATIONS, device=CPU
            ),
            device=CPU,
            repeats=REPEATS,
            warmups=0,
        )[0]
        rows.append((name, setup_s, solve_s, int(result.iterations)))
    _, jacobi_setup, jacobi_solve, _ = rows[0]
    for name, setup_s, solve_s, iterations in rows:
        k_star = break_even_k(setup_s, solve_s, jacobi_setup, jacobi_solve)
        print(
            f"{case.id:14} {name:12} {setup_s:8.3f} {solve_s * 1e3:9.1f} {iterations:6d} "
            f"{k_star:>7}"
        )


def main() -> None:
    print(f"{'case':14} {'method':12} {'setup s':>8} {'solve ms':>9} {'iters':>6} {'k*':>7}")
    for case in CASES:
        _run_case(case)


if __name__ == "__main__":
    main()
