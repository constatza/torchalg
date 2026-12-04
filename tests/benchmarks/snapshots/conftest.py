"""Fixtures for the benchmark snapshot recipes: the neuralls cross-check system.

The system is the one the neuralls cross-check ran on (2-D Laplacian, ``n = 400``, seed
7, 32 probes, CG stop 20, Jacobi stop 10), where the CSR recipes matched the neuralls
rows to 1.7e-16. Probes are drawn exactly as
``neuralls.domain.generation.trajectory.draw_probes`` draws them
(``np.random.default_rng(seed)``), and the expected rows are written out here from the
textbook recurrences (CG from ``x_0 = 0``, the weighted-Jacobi error map) on the dense
twin, independent of the code under test.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from benchmarks.algorithms.snapshots import POD_SNAPSHOTS
from benchmarks.cases import BENCHMARK_SEED, MatrixCase, lap2d_case

NEURALLS_N = 400
NEURALLS_SEED = 7
PROBE_COUNT = 32
CG_STEPS = 20
JACOBI_STEPS = 10
JACOBI_OMEGA = 2.0 / 3.0
SOLUTION_CASE_N = 100
SPECTRAL_NOMINAL = 1.0
"""Numerator of the default Jacobi damping ``omega = 1 / rho(D^-1 A)`` (PyAMG's relaxation rule)."""
CPU = torch.device("cpu")


@pytest.fixture
def neuralls_case() -> MatrixCase:
    """2-D Laplacian, ``n = 400``."""
    return lap2d_case(NEURALLS_N)


@pytest.fixture
def snapshot_matrix(neuralls_case: MatrixCase) -> torch.Tensor:
    """The cross-check matrix in sparse CSR, the recipes' input."""
    return neuralls_case.csr(torch.float64, CPU)


@pytest.fixture
def dense_matrix(neuralls_case: MatrixCase) -> torch.Tensor:
    """Dense twin of ``snapshot_matrix``, for the oracles only."""
    return neuralls_case.dense(torch.float64, CPU)


@pytest.fixture
def seed() -> int:
    """Probe seed of the neuralls cross-check."""
    return NEURALLS_SEED


@pytest.fixture
def probe_count() -> int:
    """Probes per source (neuralls ``samples``)."""
    return PROBE_COUNT


@pytest.fixture
def cg_steps() -> int:
    """CG iterations per probe (neuralls ``stop``)."""
    return CG_STEPS


@pytest.fixture
def jacobi_steps() -> int:
    """Jacobi damping sweeps per probe (neuralls ``stop``)."""
    return JACOBI_STEPS


@pytest.fixture
def jacobi_omega() -> float:
    """Explicit Jacobi damping."""
    return JACOBI_OMEGA


@pytest.fixture
def gaussian_probes(dense_matrix: torch.Tensor, seed: int) -> torch.Tensor:
    """Gaussian probes drawn as neuralls ``draw_probes(rng, count, n, "gaussian")`` does."""
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.standard_normal((PROBE_COUNT, dense_matrix.shape[0])))


@pytest.fixture
def rademacher_probes(dense_matrix: torch.Tensor, seed: int) -> torch.Tensor:
    """Rademacher probes drawn as neuralls ``draw_probes(rng, count, n, "rademacher")``."""
    rng = np.random.default_rng(seed)
    return torch.from_numpy(rng.choice([-1.0, 1.0], size=(PROBE_COUNT, dense_matrix.shape[0])))


@pytest.fixture
def reference_cg_rows(
    dense_matrix: torch.Tensor, gaussian_probes: torch.Tensor, cg_steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(r_k, e_k)`` rows of textbook CG from ``x_0 = 0`` on ``A x = A z``, ``k = cg_steps``."""
    residual_rows = []
    error_rows = []
    for probe in gaussian_probes:
        rhs = dense_matrix @ probe
        x = torch.zeros_like(rhs)
        r = rhs.clone()
        p = r.clone()
        for _ in range(cg_steps):
            q = dense_matrix @ p
            alpha = (r @ r) / (p @ q)
            x = x + alpha * p
            r_next = r - alpha * q
            p = r_next + (r_next @ r_next) / (r @ r) * p
            r = r_next
        residual_rows.append(rhs - dense_matrix @ x)
        error_rows.append(probe - x)
    return torch.stack(residual_rows), torch.stack(error_rows)


def _jacobi_rows(
    matrix: torch.Tensor, probes: torch.Tensor, steps: int, omega: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(A e_k, e_k)`` rows with ``e_k = (I - omega D^-1 A)^k z``."""
    n = matrix.shape[0]
    error_map = torch.eye(n, dtype=matrix.dtype) - omega * (
        matrix / torch.diagonal(matrix).unsqueeze(-1)
    )
    errors = (torch.linalg.matrix_power(error_map, steps) @ probes.T).T
    return errors @ matrix.T, errors


@pytest.fixture
def reference_jacobi_rows(
    dense_matrix: torch.Tensor,
    gaussian_probes: torch.Tensor,
    jacobi_steps: int,
    jacobi_omega: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Jacobi rows of the Gaussian probes at the explicit ``jacobi_omega``."""
    return _jacobi_rows(dense_matrix, gaussian_probes, jacobi_steps, jacobi_omega)


@pytest.fixture
def spectral_omega(dense_matrix: torch.Tensor) -> float:
    """``1 / rho(D^-1 A)`` from the dense eigenvalues of ``D^-1 A``, independent of torchalg."""
    diag_inv_matrix = dense_matrix / torch.diagonal(dense_matrix).unsqueeze(-1)
    spectral_radius = float(torch.linalg.eigvals(diag_inv_matrix).abs().max())
    return SPECTRAL_NOMINAL / spectral_radius


@pytest.fixture
def reference_spectral_jacobi_rows(
    dense_matrix: torch.Tensor,
    rademacher_probes: torch.Tensor,
    jacobi_steps: int,
    spectral_omega: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Jacobi rows of the Rademacher probes at torchalg's spectral damping."""
    return _jacobi_rows(dense_matrix, rademacher_probes, jacobi_steps, spectral_omega)


@pytest.fixture
def breakdown_matrix() -> torch.Tensor:
    """``2 I`` in CSR: CG reaches the exact solution in one step, so a second step breaks
    down."""
    return (2.0 * torch.eye(4, dtype=torch.float64)).to_sparse_csr()


@pytest.fixture
def solution_case() -> MatrixCase:
    """2-D Laplacian, ``n = 100``, for the converged-solution recipe."""
    return lap2d_case(SOLUTION_CASE_N)


@pytest.fixture
def solution_rhs(solution_case: MatrixCase) -> torch.Tensor:
    """The seeded right-hand sides ``make_snapshots`` solves for, redrawn here independently.

    The seed is ``BENCHMARK_SEED + 1`` and the shape ``(POD_SNAPSHOTS, n)``, as the recipe draws them.
    """
    generator = torch.Generator().manual_seed(BENCHMARK_SEED + 1)
    return torch.randn(POD_SNAPSHOTS, solution_case.n, dtype=torch.float64, generator=generator)
