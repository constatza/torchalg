"""The shared native gates in ``utils.native``."""

from __future__ import annotations

import pytest
import torch

from torchalg.utils import native


@pytest.fixture
def wide_csr() -> torch.Tensor:
    """A float64 2 x 2 diagonal CSR matrix with int64 indices."""
    return torch.eye(2, dtype=torch.float64).to_sparse_csr()


@pytest.fixture
def float32_wide_csr(wide_csr: torch.Tensor) -> torch.Tensor:
    """``wide_csr`` in float32."""
    return wide_csr.to(torch.float32)


@pytest.fixture
def dense_matrix() -> torch.Tensor:
    """A float64 2 x 2 strided identity."""
    return torch.eye(2, dtype=torch.float64)


@pytest.fixture(
    params=[((3,), True), ((3, 1), True), ((3, 2), False)], ids=["vector", "column", "block"]
)
def column_case(request: pytest.FixtureRequest) -> tuple[torch.Tensor, bool]:
    """A float64 operand and whether it is one column."""
    shape, expected = request.param
    return torch.zeros(shape, dtype=torch.float64), expected


@pytest.fixture
def float64_operand() -> torch.Tensor:
    """One float64 value."""
    return torch.zeros(1, dtype=torch.float64)


@pytest.fixture
def float32_operand() -> torch.Tensor:
    """One float32 value."""
    return torch.zeros(1, dtype=torch.float32)


def test_csr_operand_narrows_int64_indices(wide_csr: torch.Tensor) -> None:
    narrowed = native.csr_operand(wide_csr)
    assert narrowed is not None
    assert narrowed.crow_indices().dtype == narrowed.col_indices().dtype == torch.int32


def test_csr_operand_refuses_float32(float32_wide_csr: torch.Tensor) -> None:
    assert native.csr_operand(float32_wide_csr) is None


def test_csr_operand_refuses_a_dense_matrix(dense_matrix: torch.Tensor) -> None:
    assert native.csr_operand(dense_matrix) is None


def test_host_column_takes_one_column(column_case: tuple[torch.Tensor, bool]) -> None:
    operand, expected = column_case
    assert native.host_column(operand) is expected


def test_unless_eligible_runs_the_fallback_for_float32(
    float64_operand: torch.Tensor, float32_operand: torch.Tensor
) -> None:
    @native.unless_eligible(lambda operand: "torch")
    def kernel(operand: torch.Tensor) -> str:
        return "native"

    assert kernel(float64_operand) == "native"
    assert kernel(float32_operand) == "torch"
