"""Exact-eigenvector ceiling: the ``c`` smallest eigenvectors of ``A`` as a reference basis.

A coarse or deflation space holding the exact lowest eigenmodes is the oracle every
data-driven basis (POD, Ritz, solution snapshots) is measured against. It is a benchmark
reference line, not a competitor, and not part of ``torchalg``: computing it costs far
more than any method it bounds. Dense ``eigh`` runs up to ``DENSE_EIGH_LIMIT``; beyond
it ``torch.lobpcg`` (which accepts a CSR matrix) runs to ``LOBPCG_TOLERANCE`` and raises
if its iteration cap leaves the relative residual above it. ``climb``
walks a size ladder and records the largest ``n`` whose basis came back within a time
budget, the ceiling's reach the study reports.

Usage::

    python -m benchmarks.studies.eigen_ceiling.run --count 16 --budget 600 --sizes 1000 8000 27000

prints one JSON object (rows of ``n``, method, seconds and relative residual, and the
largest ``n`` reached) with the machine record of ``benchmarks.execution``. The process
applies the profile of ``TORCHALG_BENCH_THREADS`` (and ``TORCHALG_BENCH_CPUS``), which
must be set: ``TORCHALG_BENCH_THREADS=4`` pinned to cpus ``0-3`` as for the other
benchmarks.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal, Protocol, cast

import torch

from benchmarks.cases import MatrixCase, box3d_case, lap2d_case
from benchmarks.execution import profile_from_env, start

DENSE_EIGH_LIMIT = 4096
"""Largest ``n`` solved by dense ``eigh``: ``8 n^2`` bytes is 128 MiB there, and the
``O(n^3)`` cost is still seconds."""

LOBPCG_TOLERANCE = 1e-8
"""LOBPCG residual tolerance, relative as ``torch.lobpcg`` defines it (see ``_relative_residual``)."""

LOBPCG_MAX_ITERATIONS = 10_000
"""Iteration cap of one LOBPCG run; the smallest Laplacian modes converge slowly
without a preconditioner."""

LOBPCG_SEED = 0
"""Seed of the random initial block, so a rerun reproduces the basis."""

type Method = Literal["eigh", "lobpcg"]


class _LobpcgWorker(Protocol):
    """The fields of torch's LOBPCG worker that the convergence tracker reads."""

    ivars: Mapping[str, int]
    tvars: Mapping[str, torch.Tensor]


CASE_BUILDERS: dict[str, Callable[[int], MatrixCase]] = {"lap2d": lap2d_case, "box3d": box3d_case}


@dataclass(frozen=True, slots=True)
class CeilingRow:
    """One size of the ladder.

    Attributes:
        n: Matrix size.
        method: ``"eigh"`` or ``"lobpcg"``.
        seconds: Wall time of the basis computation.
        residual: Relative residual of the returned basis, ``_relative_residual``: the
            quantity ``torch.lobpcg`` stops on, so a LOBPCG row sits at
            ``LOBPCG_TOLERANCE`` up to rounding (it is recomputed after LOBPCG returns) and
            an ``eigh`` row is at rounding level.
    """

    n: int
    method: Method
    seconds: float
    residual: float


@dataclass(frozen=True, slots=True)
class CeilingReport:
    """The ladder run and its reach.

    Attributes:
        rows: Every size attempted, the last one possibly over budget.
        largest_n: Largest ``n`` computed within the budget, ``None`` if none was.
    """

    rows: tuple[CeilingRow, ...]
    largest_n: int | None


def _method_for(n: int, dense_limit: int) -> Method:
    return "eigh" if n <= dense_limit else "lobpcg"


def _initial_block(n: int, count: int, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(LOBPCG_SEED)
    return torch.randn(n, count, dtype=dtype, generator=generator)


def _relative_residual(matrix: torch.Tensor, basis: torch.Tensor) -> float:
    """``max_i ||A v_i - theta_i v_i|| / (||v_i|| (||A||_est + |theta_i|))``.

    ``torch.lobpcg``'s backward-stable stopping test (``update_converged_count``, after
    Duersch et al. 2018, Sec. 4.3) with ``B = I``, where ``||A||_est = ||A X_0||_F /
    ||X_0||_F`` on the initial block. The block is the seeded ``_initial_block``, so on
    the LOBPCG route this is the exact quantity ``torch.lobpcg`` compared with ``tol``.
    An absolute residual would scale with ``||A||`` (about 27-36 on the box3d ladder) and
    read about 30 times above a converged run's tolerance.
    """
    initial = _initial_block(matrix.shape[0], basis.shape[1], basis.dtype)
    norm_estimate = float(
        torch.linalg.vector_norm(matrix @ initial) / torch.linalg.vector_norm(initial)
    )
    image = matrix @ basis
    norms = torch.linalg.vector_norm(basis, dim=0)
    values = (basis * image).sum(dim=0) / norms.square()
    residuals = torch.linalg.vector_norm(image - basis * values, dim=0)
    return float((residuals / (norms * (norm_estimate + values.abs()))).max())


def exact_eigenvector_basis(
    matrix: torch.Tensor,
    count: int,
    *,
    dense_limit: int = DENSE_EIGH_LIMIT,
    max_iterations: int = LOBPCG_MAX_ITERATIONS,
) -> torch.Tensor:
    """The ``count`` smallest eigenvectors of the SPD ``matrix``, orthonormal columns.

    Args:
        matrix: SPD matrix, strided or sparse CSR, shape ``(n, n)``.
        count: Number of eigenvectors, ``3 count <= n`` on the LOBPCG route.
        dense_limit: Largest ``n`` that uses dense ``eigh``.
        max_iterations: LOBPCG iteration cap.

    Returns:
        torch.Tensor: Shape ``(n, count)``, ascending eigenvalue order.

    Raises:
        RuntimeError: If LOBPCG stops at ``max_iterations`` with a relative residual above
            ``LOBPCG_TOLERANCE``; ``torch.lobpcg`` itself returns without a signal.
    """
    n = matrix.shape[0]
    match _method_for(n, dense_limit):
        case "eigh":
            _, eigenvectors = torch.linalg.eigh(matrix.to_dense())
            return eigenvectors[:, :count].contiguous()
        case "lobpcg":
            # torch's own verdict, read from its worker: recomputing the test after return
            # can land an ulp above ``tol`` on a run that converged just below it.
            final: dict[str, float] = {}

            def track(worker: _LobpcgWorker) -> None:
                final["converged"] = worker.ivars["converged_count"]
                final["residual"] = float(worker.tvars["rerr"].max())

            # torch's stub types ``tracker`` as ``None``; the runtime calls it with the worker.
            _, eigenvectors = torch.lobpcg(
                matrix,
                X=_initial_block(n, count, matrix.dtype),
                largest=False,
                tol=LOBPCG_TOLERANCE,
                niter=max_iterations,
                tracker=cast(None, track),
            )
            if final["converged"] < count:
                raise RuntimeError(
                    f"LOBPCG stopped at {max_iterations} iterations with relative residual "
                    f"{final['residual']:.2e} > {LOBPCG_TOLERANCE:.0e} (n = {n}, count = {count})"
                )
            return eigenvectors.contiguous()


def climb(
    sizes: Sequence[int],
    build: Callable[[int], MatrixCase],
    count: int,
    budget_seconds: float,
    *,
    dense_limit: int = DENSE_EIGH_LIMIT,
) -> CeilingReport:
    """Compute the basis on growing sizes until one takes longer than the budget.

    Args:
        sizes: Target sizes, ascending; ``build`` rounds each to its lattice.
        build: Benchmark case builder (``lap2d_case``, ``box3d_case``).
        count: Eigenvectors per size.
        budget_seconds: Wall time allowed per size; the first size over it ends the climb.
        dense_limit: Largest ``n`` that uses dense ``eigh``.

    Returns:
        CeilingReport: Every attempted size and the largest one within the budget.
    """
    rows: list[CeilingRow] = []
    largest_n: int | None = None
    for target in sizes:
        matrix = build(target).csr(torch.float64, torch.device("cpu"))
        n = matrix.shape[0]
        t0 = time.perf_counter()
        basis = exact_eigenvector_basis(matrix, count, dense_limit=dense_limit)
        seconds = time.perf_counter() - t0
        rows.append(
            CeilingRow(n, _method_for(n, dense_limit), seconds, _relative_residual(matrix, basis))
        )
        if seconds > budget_seconds:
            break
        largest_n = n
    return CeilingReport(tuple(rows), largest_n)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the ladder from the command line and print the report as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", choices=sorted(CASE_BUILDERS), default="box3d")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--budget", type=float, required=True, help="seconds per size")
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--dense-limit", type=int, default=DENSE_EIGH_LIMIT)
    args = parser.parse_args(argv)
    session = start(profile_from_env(os.environ))
    report = climb(
        args.sizes,
        CASE_BUILDERS[args.family],
        args.count,
        args.budget,
        dense_limit=args.dense_limit,
    )
    print(json.dumps({**asdict(report), "machine": session.finish()}, indent=2, default=str))


if __name__ == "__main__":
    main()
