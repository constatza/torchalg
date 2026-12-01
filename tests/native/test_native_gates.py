"""The shared native gates in ``utils.native``."""

from __future__ import annotations

import pytest
import torch

from torchalg.utils import native


@pytest.fixture
def wide_csr() -> torch.Tensor:
    """A float64 2 x 2 diagonal CSR matrix with int64 indices."""
    return torch.eye(2, dtype=torch.float64).to_sparse_csr()


def test_csr_operand_narrows_int64_indices(wide_csr: torch.Tensor) -> None:
    narrowed = native.csr_operand(wide_csr)
    assert narrowed is not None
    assert narrowed.crow_indices().dtype == narrowed.col_indices().dtype == torch.int32


def test_csr_operand_refuses_float32(wide_csr: torch.Tensor) -> None:
    assert native.csr_operand(wide_csr.to(torch.float32)) is None


def test_csr_operand_refuses_a_dense_matrix() -> None:
    assert native.csr_operand(torch.eye(2, dtype=torch.float64)) is None


@pytest.mark.parametrize(
    ("shape", "expected"), [((3,), True), ((3, 1), True), ((3, 2), False)], ids=str
)
def test_host_column_takes_one_column(shape: tuple[int, ...], expected: bool) -> None:
    assert native.host_column(torch.zeros(shape, dtype=torch.float64)) is expected


def test_unless_eligible_runs_the_fallback_for_float32() -> None:
    @native.unless_eligible(lambda operand: "torch")
    def kernel(operand: torch.Tensor) -> str:
        return "native"

    assert kernel(torch.zeros(1, dtype=torch.float64)) == "native"
    assert kernel(torch.zeros(1, dtype=torch.float32)) == "torch"
