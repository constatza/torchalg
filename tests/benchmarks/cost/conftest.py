"""Small fixed operands whose ATen cost is known by hand: n = 4, float64, int64 CSR indices."""

from __future__ import annotations

import pytest
import torch

N = 4
SEED = 0


@pytest.fixture
def generator() -> torch.Generator:
    return torch.Generator().manual_seed(SEED)


@pytest.fixture
def vector(generator: torch.Generator) -> torch.Tensor:
    return torch.randn(N, dtype=torch.float64, generator=generator)


@pytest.fixture
def other_vector(generator: torch.Generator) -> torch.Tensor:
    return torch.randn(N, dtype=torch.float64, generator=generator)


@pytest.fixture
def dense_matrix(generator: torch.Generator) -> torch.Tensor:
    return torch.randn(N, N, dtype=torch.float64, generator=generator)


BLOCK_COLUMNS = 3


@pytest.fixture
def column_block(generator: torch.Generator) -> torch.Tensor:
    return torch.randn(N, BLOCK_COLUMNS, dtype=torch.float64, generator=generator)


@pytest.fixture
def other_column_block(generator: torch.Generator) -> torch.Tensor:
    return torch.randn(N, BLOCK_COLUMNS, dtype=torch.float64, generator=generator)


@pytest.fixture
def tridiagonal_csr() -> torch.Tensor:
    """The 1-D Laplacian ``tridiag(-1, 2, -1)``: nnz = 3n - 2 = 10, int64 indices."""
    off_diagonal = -torch.ones(N - 1, dtype=torch.float64)
    dense = (
        torch.diag(torch.full((N,), 2.0, dtype=torch.float64))
        + torch.diag(off_diagonal, 1)
        + torch.diag(off_diagonal, -1)
    )
    return dense.to_sparse_csr()


@pytest.fixture
def scalar() -> torch.Tensor:
    return torch.tensor(1.5, dtype=torch.float64)


@pytest.fixture
def mask() -> torch.Tensor:
    """Three of the four entries selected."""
    return torch.tensor([True, False, True, True])


@pytest.fixture
def repeats() -> torch.Tensor:
    """Per-entry repeat counts summing to four, int64."""
    return torch.tensor([1, 0, 2, 1])


REPORT_CASE_ID = "lap2d-n16"
"""A 4 x 4 lattice: the smallest system every report phase runs on in milliseconds."""


@pytest.fixture
def report_case_id() -> str:
    return REPORT_CASE_ID
