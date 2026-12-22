"""Small 2-D Laplacians for the exact-eigenvector ceiling."""

from __future__ import annotations

import pytest
import torch
from benchmarks.cases import lap2d_case

CEILING_N = 100
EIGENVECTOR_COUNT = 4


@pytest.fixture
def ceiling_matrix() -> torch.Tensor:
    """CSR 2-D Laplacian, ``n = 100``."""
    return lap2d_case(CEILING_N).csr(torch.float64, torch.device("cpu"))


@pytest.fixture
def eigenvector_count() -> int:
    """Number of smallest eigenvectors asked for."""
    return EIGENVECTOR_COUNT


@pytest.fixture
def ceiling_sizes() -> tuple[int, ...]:
    """A short size ladder."""
    return (16, 36, 64)
