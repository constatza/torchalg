"""Native IC(0) against the torch path (rounding class: values rel <= 1e-12)."""

from __future__ import annotations

import pytest
import torch

from torchalg import _rust, factories
from torchalg.sparse.preconditioners.ic0 import IC0Preconditioner, sparse_ic0

REL_TOL = 1e-12


def _assert_same_factor(native: torch.Tensor, oracle: torch.Tensor) -> None:
    assert native.layout == torch.sparse_csr
    assert native.crow_indices().dtype == oracle.crow_indices().dtype
    assert native.col_indices().dtype == oracle.col_indices().dtype
    assert torch.equal(native.crow_indices(), oracle.crow_indices())
    assert torch.equal(native.col_indices(), oracle.col_indices())
    scale = oracle.values().abs().clamp_min(torch.finfo(torch.float64).tiny)
    assert ((native.values() - oracle.values()).abs() / scale).max() <= REL_TOL


def test_factor_matches_torch_path(
    spd_csr: torch.Tensor, native_calls: list[torch.Tensor], request: pytest.FixtureRequest
) -> None:
    native = sparse_ic0(spd_csr)
    assert len(native_calls) == 1
    request.getfixturevalue("force_torch_ic0")

    _assert_same_factor(native, sparse_ic0(spd_csr))


def test_factor_with_explicit_zero_entries_matches_torch_path(
    explicit_zero_csr: torch.Tensor, request: pytest.FixtureRequest
) -> None:
    native = sparse_ic0(explicit_zero_csr)
    request.getfixturevalue("force_torch_ic0")

    _assert_same_factor(native, sparse_ic0(explicit_zero_csr))


def test_preconditioner_pair_matches_torch_path(
    spd_csr: torch.Tensor, request: pytest.FixtureRequest
) -> None:
    native = IC0Preconditioner().setup(spd_csr)
    request.getfixturevalue("force_torch_ic0")
    oracle = IC0Preconditioner().setup(spd_csr)

    _assert_same_factor(native._state().operator, oracle._state().operator)
    _assert_same_factor(native._state().solves.upper, oracle._state().solves.upper)


def test_breakdown_message_matches_torch_path(
    indefinite_csr: torch.Tensor, request: pytest.FixtureRequest
) -> None:
    with pytest.raises(ValueError, match="IC\\(0\\) breakdown") as native:
        sparse_ic0(indefinite_csr)
    request.getfixturevalue("force_torch_ic0")
    with pytest.raises(ValueError, match="IC\\(0\\) breakdown") as oracle:
        sparse_ic0(indefinite_csr)

    assert type(native.value) is type(oracle.value)
    assert str(native.value) == str(oracle.value)


def test_breakdown_exception_carries_row_and_pivot() -> None:
    import numpy as np

    crow = np.array([0, 1, 3], dtype=np.int64)
    col = np.array([0, 0, 1], dtype=np.int64)
    with pytest.raises(_rust.IC0Breakdown) as raised:
        _rust.ic0_factor(crow, col, np.array([1.0, 2.0, 1.0]), 2)

    assert isinstance(raised.value, ValueError)
    assert raised.value.args == (1, -3.0)


@pytest.mark.parametrize("fixture", ["lap2d_dense", "box3d_dense"])
def test_pcg_iteration_count_matches_torch_path(
    fixture: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    matrix = request.getfixturevalue(fixture).to_sparse_csr()
    rhs = torch.ones(matrix.shape[0], dtype=torch.float64)

    _, native = factories.pcg(matrix, rhs, preconditioner=IC0Preconditioner().setup(matrix))
    request.getfixturevalue("force_torch_ic0")
    _, oracle = factories.pcg(matrix, rhs, preconditioner=IC0Preconditioner().setup(matrix))

    assert native.converged
    assert native.iterations == oracle.iterations
