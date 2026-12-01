"""Native ILU(0) against the torch path (rounding class: values rel <= 1e-12)."""

from __future__ import annotations

import pytest
import torch

from torchalg import factories
from torchalg.sparse.preconditioners.ilu import (
    ILU0_FACTORS_BY_DEVICE,
    ILUPreconditioner,
    sparse_ilu0,
)
from torchalg.utils import native

REL_TOL = 1e-12


def _assert_same_csr(native_csr: torch.Tensor, oracle: torch.Tensor) -> None:
    assert native_csr.layout == torch.sparse_csr
    assert native_csr.crow_indices().dtype == oracle.crow_indices().dtype
    assert native_csr.col_indices().dtype == oracle.col_indices().dtype
    assert torch.equal(native_csr.crow_indices(), oracle.crow_indices())
    assert torch.equal(native_csr.col_indices(), oracle.col_indices())
    scale = oracle.values().abs().clamp_min(torch.finfo(torch.float64).tiny)
    assert ((native_csr.values() - oracle.values()).abs() / scale).max() <= REL_TOL


def test_factor_matches_torch_path(ilu_csr: torch.Tensor, request: pytest.FixtureRequest) -> None:
    native_factor = sparse_ilu0(ilu_csr)
    request.getfixturevalue("force_torch_ilu0")

    _assert_same_csr(native_factor, sparse_ilu0(ilu_csr))


def test_factor_with_explicit_zero_entries_matches_torch_path(
    ilu_csr: torch.Tensor, request: pytest.FixtureRequest
) -> None:
    row = torch.repeat_interleave(
        torch.arange(ilu_csr.shape[0]), ilu_csr.crow_indices().diff().long()
    )
    drop = (ilu_csr.col_indices().long() != row) & (torch.arange(row.numel()) % 7 == 0)
    matrix = torch.sparse_csr_tensor(
        ilu_csr.crow_indices(),
        ilu_csr.col_indices(),
        ilu_csr.values().masked_fill(drop, 0.0),
        ilu_csr.shape,
        check_invariants=False,
    )
    native_factor = sparse_ilu0(matrix)
    request.getfixturevalue("force_torch_ilu0")

    _assert_same_csr(native_factor, sparse_ilu0(matrix))
    assert native_factor._nnz() == matrix._nnz()


def test_preconditioner_pair_matches_torch_path(
    ilu_csr: torch.Tensor, request: pytest.FixtureRequest
) -> None:
    native_pre = ILUPreconditioner().setup(ilu_csr)
    request.getfixturevalue("force_torch_ilu0")
    oracle = ILUPreconditioner().setup(ilu_csr)

    _assert_same_csr(native_pre._state().operator, oracle._state().operator)
    _assert_same_csr(native_pre._state().solves.lower, oracle._state().solves.lower)
    _assert_same_csr(native_pre._state().solves.upper, oracle._state().solves.upper)


def test_missing_diagonal_raises_value_error(isolated_csr: torch.Tensor) -> None:
    # Row 4 of ``isolated_csr`` stores nothing, so it has no diagonal.
    with pytest.raises(ValueError, match="diagonal"):
        sparse_ilu0(isolated_csr)


def test_missing_diagonal_raises_value_error_on_torch_path(
    isolated_csr: torch.Tensor, request: pytest.FixtureRequest
) -> None:
    request.getfixturevalue("force_torch_ilu0")

    with pytest.raises(ValueError, match="diagonal"):
        sparse_ilu0(isolated_csr)


@pytest.mark.parametrize("fixture", ["lap2d_dense", "box3d_dense"])
def test_pcg_iteration_count_matches_torch_path(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    matrix = request.getfixturevalue(fixture).to_sparse_csr()
    rhs = torch.ones(matrix.shape[0], dtype=torch.float64)

    _, native_info = factories.pcg(matrix, rhs, preconditioner=ILUPreconditioner().setup(matrix))
    request.getfixturevalue("force_torch_ilu0")
    _, oracle_info = factories.pcg(matrix, rhs, preconditioner=ILUPreconditioner().setup(matrix))

    assert native_info.converged
    assert native_info.iterations == oracle_info.iterations


@pytest.fixture
def native_calls(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """Value tensors handed to the native factorization."""
    calls: list[torch.Tensor] = []
    real = native.ilu0_factor

    def spy(crow: torch.Tensor, col: torch.Tensor, values: torch.Tensor, n: int):
        calls.append(values)
        return real(crow, col, values, n)

    monkeypatch.setattr(native, "ilu0_factor", spy)
    return calls


def _with_values(matrix: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        matrix.crow_indices(), matrix.col_indices(), values, matrix.shape, check_invariants=False
    )


def test_cpu_registry_entry_exists() -> None:
    assert "cpu" in ILU0_FACTORS_BY_DEVICE


def test_plain_float64_goes_native(ilu_csr: torch.Tensor, native_calls: list[torch.Tensor]) -> None:
    sparse_ilu0(ilu_csr)

    assert len(native_calls) == 1


def test_grad_requiring_values_stay_torch_and_backprop(
    ilu_csr: torch.Tensor, native_calls: list[torch.Tensor]
) -> None:
    values = ilu_csr.values().clone().requires_grad_()

    factor = sparse_ilu0(_with_values(ilu_csr, values))
    factor.values().sum().backward()

    assert native_calls == []
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()


def test_float32_stays_torch(ilu_csr: torch.Tensor, native_calls: list[torch.Tensor]) -> None:
    single = _with_values(ilu_csr, ilu_csr.values().float())

    assert sparse_ilu0(single).values().dtype == torch.float32
    assert native_calls == []
