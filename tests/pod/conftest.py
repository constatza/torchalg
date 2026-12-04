"""Fixtures for deflated PCG and the Tang et al. 2010 check.

The check is journal TANG2010:0002: a 1-D Laplacian plus a random diagonal, with a random
deflation / coarse basis and the exact Jacobi damping ``1 / rho(D^-1 A)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch

TANG_SIZE = 60
TANG_RANK = 5
TANG_SEED = 0
TANG_DIAGONAL_SHIFT = 0.5


@dataclass(frozen=True, slots=True)
class TangProblem:
    """The check of journal TANG2010:0002: 1-D Laplacian plus a random diagonal.

    Attributes:
        matrix: ``(60, 60)`` SPD matrix.
        basis: Random ``(60, 5)`` deflation / coarse basis ``Z`` (not orthonormal).
        rho: Exact ``rho(D^-1 A)``, so ``omega = 1`` damping is ``1 / rho``.
    """

    matrix: torch.Tensor
    basis: torch.Tensor
    rho: float


@pytest.fixture
def tang_problem() -> TangProblem:
    """Matrix, basis and exact ``rho`` of the TANG2010:0002 check (numpy seed 0)."""
    rng = np.random.default_rng(TANG_SEED)
    n = TANG_SIZE
    matrix = np.diag(2 * np.ones(n)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)
    matrix += np.diag(rng.uniform(0, TANG_DIAGONAL_SHIFT, n))
    basis = rng.standard_normal((n, TANG_RANK))
    rho = float(np.max(np.abs(np.linalg.eigvals(matrix / np.diag(matrix)[:, None]))))
    return TangProblem(torch.from_numpy(matrix), torch.from_numpy(basis), rho)


@pytest.fixture(params=["strided", "csr"])
def tang_matrix_any_layout(
    request: pytest.FixtureRequest, tang_problem: TangProblem
) -> torch.Tensor:
    """The Tang matrix, dense or as its CSR twin."""
    if request.param == "csr":
        return tang_problem.matrix.to_sparse_csr()
    return tang_problem.matrix


@pytest.fixture
def tang_rhs(tang_problem: TangProblem, test_seed: int) -> torch.Tensor:
    """Seeded right-hand side for the deflated solves."""
    generator = torch.Generator().manual_seed(test_seed)
    return torch.randn(TANG_SIZE, dtype=tang_problem.matrix.dtype, generator=generator)


NONSYMMETRIC_OFFSET = 0.1
"""Weight of the strictly upper-triangular term that breaks the symmetry of the Tang matrix."""


@pytest.fixture
def tang_initial_guess(tang_problem: TangProblem, test_seed: int) -> torch.Tensor:
    """Seeded initial ``x_hat`` for the deflated solves, distinct from ``tang_rhs``."""
    generator = torch.Generator().manual_seed(test_seed + 1)
    return torch.randn(TANG_SIZE, dtype=tang_problem.matrix.dtype, generator=generator)


@pytest.fixture
def tang_zero_rhs(tang_problem: TangProblem) -> torch.Tensor:
    """Zero right-hand side of the Tang system."""
    return torch.zeros(TANG_SIZE, dtype=tang_problem.matrix.dtype)


@pytest.fixture
def tang_duplicate_basis(tang_problem: TangProblem) -> torch.Tensor:
    """The Tang basis with its second column repeating the first: rank deficient."""
    basis = tang_problem.basis.clone()
    basis[:, 1] = basis[:, 0]
    return basis


@pytest.fixture
def tang_negative_matrix(tang_problem: TangProblem) -> torch.Tensor:
    """Negative of the Tang matrix: symmetric, not positive definite."""
    return -tang_problem.matrix


@pytest.fixture
def tang_nonsymmetric_matrix(tang_problem: TangProblem) -> torch.Tensor:
    """The Tang matrix plus an upper-triangular term: nonsymmetric, lower triangle unchanged."""
    upper = torch.triu(torch.ones_like(tang_problem.matrix), diagonal=1)
    return tang_problem.matrix + NONSYMMETRIC_OFFSET * upper


TANG_SMALLEST_MODES = 5
"""Number of smallest eigenvectors of the Tang matrix used as a nontrivial deflation basis."""


@pytest.fixture
def tang_smallest_modes(tang_problem: TangProblem) -> torch.Tensor:
    """Eigenvectors of the Tang matrix for its ``TANG_SMALLEST_MODES`` smallest eigenvalues."""
    _, eigenvectors = torch.linalg.eigh(tang_problem.matrix)
    return eigenvectors[:, :TANG_SMALLEST_MODES].contiguous()


@pytest.fixture
def tang_empty_basis(tang_problem: TangProblem) -> torch.Tensor:
    """A basis with zero columns."""
    return tang_problem.basis[:, :0]


@pytest.fixture
def tang_vector_basis(tang_problem: TangProblem) -> torch.Tensor:
    """A one-dimensional basis: one deflation vector without the column axis."""
    return tang_problem.basis[:, 0]


@pytest.fixture
def tang_cube_basis(tang_problem: TangProblem) -> torch.Tensor:
    """A three-dimensional basis ``(n, k, 1)``."""
    return tang_problem.basis.unsqueeze(-1)


TINY_SCALE = 1e-12
"""Scale that puts every entry of ``E`` far below the absolute ``1e-8`` of ``allclose``."""


@pytest.fixture
def tang_tiny_matrix(tang_problem: TangProblem) -> torch.Tensor:
    """The Tang matrix scaled by ``TINY_SCALE``: symmetric, with tiny entries."""
    return TINY_SCALE * tang_problem.matrix


@pytest.fixture
def tang_tiny_nonsymmetric_matrix(tang_nonsymmetric_matrix: torch.Tensor) -> torch.Tensor:
    """The nonsymmetric Tang matrix scaled by ``TINY_SCALE``: the same verdict as unscaled."""
    return TINY_SCALE * tang_nonsymmetric_matrix


LOW_MODE_SIZE = 16_000
"""Rows of the 1-D Laplacian whose lowest modes expose a max-entry symmetry test: there the
rounding asymmetry of ``Z^T A Z`` is about 39 ``eps * max|E|``."""
LOW_MODE_COUNT = 16


@dataclass(frozen=True, slots=True)
class LowModeProblem:
    """1-D Dirichlet Laplacian (CSR) and its ``LOW_MODE_COUNT`` lowest exact eigenvectors.

    ``E = Z^T A Z`` holds only the smallest eigenvalues, so its entries are far below
    ``||A||``, while the rounding of ``A Z`` scales with ``||A||``.

    Attributes:
        matrix: ``(LOW_MODE_SIZE, LOW_MODE_SIZE)`` float64 CSR matrix.
        basis: Orthonormal sine modes, shape ``(LOW_MODE_SIZE, LOW_MODE_COUNT)``.
    """

    matrix: torch.Tensor
    basis: torch.Tensor


@pytest.fixture(scope="module")
def low_mode_problem() -> LowModeProblem:
    """The 1-D Laplacian ``tridiag(-1, 2, -1)`` and its lowest sine modes."""
    n = LOW_MODE_SIZE
    index = torch.arange(n)
    rows = torch.cat([index, index[:-1], index[1:]])
    cols = torch.cat([index, index[1:], index[:-1]])
    values = torch.cat([torch.full((n,), 2.0), -torch.ones(n - 1), -torch.ones(n - 1)]).double()
    matrix = (
        torch.sparse_coo_tensor(torch.stack([rows, cols]), values, (n, n), check_invariants=False)
        .coalesce()
        .to_sparse_csr()
    )
    grid = torch.arange(1, n + 1, dtype=torch.float64) / (n + 1)
    modes = torch.stack(
        [torch.sin(j * torch.pi * grid) for j in range(1, LOW_MODE_COUNT + 1)], dim=1
    )
    return LowModeProblem(matrix, modes / torch.linalg.vector_norm(modes, dim=0))
