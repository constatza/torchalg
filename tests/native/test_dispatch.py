"""IC(0) runs native only for float64 values outside autograd."""

from __future__ import annotations

import pytest
import torch

from torchalg.sparse.preconditioners.ic0 import IC0_FACTORS_BY_DEVICE, sparse_ic0
from torchalg.utils import native


@pytest.fixture
def native_calls(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """Value tensors handed to the native factorization."""
    calls: list[torch.Tensor] = []
    real = native.ic0_factor

    def spy(crow: torch.Tensor, col: torch.Tensor, values: torch.Tensor, n: int):
        calls.append(values)
        return real(crow, col, values, n)

    monkeypatch.setattr(native, "ic0_factor", spy)
    return calls


def _with_values(matrix: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        matrix.crow_indices(), matrix.col_indices(), values, matrix.shape, check_invariants=False
    )


def test_cpu_registry_entry_exists() -> None:
    assert "cpu" in IC0_FACTORS_BY_DEVICE


def test_plain_float64_goes_native(spd_csr: torch.Tensor, native_calls: list[torch.Tensor]) -> None:
    sparse_ic0(spd_csr)

    assert len(native_calls) == 1


def test_grad_requiring_values_stay_torch_and_backprop(
    spd_csr: torch.Tensor, native_calls: list[torch.Tensor]
) -> None:
    values = spd_csr.values().clone().requires_grad_()

    factor = sparse_ic0(_with_values(spd_csr, values))
    factor.values().sum().backward()

    assert native_calls == []
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()


def test_grad_requiring_values_under_no_grad_go_native(
    spd_csr: torch.Tensor, native_calls: list[torch.Tensor]
) -> None:
    values = spd_csr.values().clone().requires_grad_()

    with torch.no_grad():
        factor = sparse_ic0(_with_values(spd_csr, values))

    assert len(native_calls) == 1
    assert not factor.values().requires_grad


def test_float32_stays_torch(spd_csr: torch.Tensor, native_calls: list[torch.Tensor]) -> None:
    single = _with_values(spd_csr, spd_csr.values().float())

    assert sparse_ic0(single).values().dtype == torch.float32
    assert native_calls == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matrix_stays_torch(spd_csr: torch.Tensor, native_calls: list[torch.Tensor]) -> None:
    sparse_ic0(spd_csr.to("cuda"))

    assert native_calls == []


def test_eligible_is_false_for_float32_and_autograd() -> None:
    values = torch.ones(3, dtype=torch.float64, requires_grad=True)

    assert not native.eligible(values)
    with torch.no_grad():
        assert native.eligible(values)
    assert not native.eligible(torch.ones(3, dtype=torch.float32))
