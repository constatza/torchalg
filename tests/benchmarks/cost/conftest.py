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


PHASED_DOCSTRING = """Summary.

    Cost:
        Setup, ``z = nnz``:
            ``W = z + 4n``, ``Q = 3Vz``, ``D = m``, ``L = 15``, ``S = 0``.
        Apply, ``k`` columns:
            ``W = nk``, ``Q = 3Vnk``, ``D = 1``, ``L = 1``, ``S = 0``.

            Complexity: ``O(nk)``
            apply.

            Roofline: apply is memory-bound | 0.04 flop per byte.

    Args:
        x: Input.
    """

WHOLE_DOCSTRING = """Summary.

    Cost:
        ``W = 2zk``, ``D = log n``, ``L = 3``.
    """


@pytest.fixture
def phased_docstring() -> str:
    return PHASED_DOCSTRING


@pytest.fixture
def whole_docstring() -> str:
    return WHOLE_DOCSTRING


TWO_PHASE_DOCSTRING = """Summary.

    Cost:
        Setup:
            ``W = 2z``, ``D = m``, ``L = 4``.

            Complexity: ``O(z)``.

            Roofline: setup is compute-bound.
        Apply:
            ``W = nk``, ``D = 1``, ``L = 1``.

            Complexity: ``O(nk)``.

            Work-depth: ``W/D = nk``.

    Args:
        x: Input.
    """

SHARED_LABEL_DOCSTRING = """Summary.

    Cost:
        Roofline: memory-bound.

        Setup:
            ``W = 2z``, ``D = m``, ``L = 4``.
        Apply:
            ``W = nk``, ``D = 1``, ``L = 1``.
    """


@pytest.fixture
def two_phase_docstring() -> str:
    return TWO_PHASE_DOCSTRING


@pytest.fixture
def shared_label_docstring() -> str:
    return SHARED_LABEL_DOCSTRING
