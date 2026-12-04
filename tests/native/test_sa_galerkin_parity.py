"""Native smoothed prolongation (S16) and Galerkin product (S17) against the torch path.

Both are float-greedy setup values: one application must match the torch path's structure
exactly and its values to rounding, and ``test_hierarchy_parity`` gates whole hierarchies.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg.sparse.kernels import galerkin
from torchalg.sparse.kernels.prolongation import sparse_piecewise_constant_prolongation
from torchalg.sparse.preconditioners.amg import aggregation
from torchalg.utils import native
from torchalg.utils.numerics import ZERO_PIVOT_TOL

_THETA = 0.02
_OMEGA = 0.6
APPLY_RTOL = 1e-12


@pytest.fixture
def tentative(spd_csr: torch.Tensor) -> torch.Tensor:
    """Piecewise-constant tentative prolongation of ``spd_csr``'s strong aggregates."""
    aggregate = aggregation.sparse_strong_aggregation(spd_csr, _THETA)
    return sparse_piecewise_constant_prolongation(aggregate, dtype=torch.float64)


@pytest.fixture
def prolongation(spd_csr: torch.Tensor, tentative: torch.Tensor) -> torch.Tensor:
    """The torch path's smoothed prolongation of ``tentative``."""
    return aggregation._torch_smoothed_prolongation(spd_csr, tentative, _OMEGA)


@pytest.fixture
def tracked_csr(spd_csr: torch.Tensor) -> torch.Tensor:
    """``spd_csr`` with values that require grad."""
    return torch.sparse_csr_tensor(
        spd_csr.crow_indices(),
        spd_csr.col_indices(),
        spd_csr.values().clone().requires_grad_(),
        spd_csr.shape,
        check_invariants=False,
    )


def _entries(csr: torch.Tensor) -> torch.Tensor:
    """``csr`` as sorted COO, repeated entries summed: one form for any storage order."""
    coo = csr.to_sparse_coo()
    # A fresh COO is not marked coalesced, so coalesce sorts it (the conversion's is).
    fresh = torch.sparse_coo_tensor(coo.indices(), coo.values(), coo.shape, check_invariants=False)
    return fresh.coalesce()


def _assert_csr_matches(got: torch.Tensor, expected: torch.Tensor) -> None:
    assert got.layout == torch.sparse_csr
    assert got.shape == expected.shape
    got_entries, expected_entries = _entries(got), _entries(expected)
    assert torch.equal(got_entries.indices(), expected_entries.indices())
    difference = torch.linalg.norm(got_entries.values() - expected_entries.values())
    assert difference <= APPLY_RTOL * torch.linalg.norm(expected_entries.values())


def _assert_rows_ascend(csr: torch.Tensor) -> None:
    row = torch.repeat_interleave(torch.arange(csr.shape[0]), csr.crow_indices().diff())
    key = row * csr.shape[1] + csr.col_indices()
    assert bool((key.diff() > 0).all())


def test_smoothed_prolongation_matches_torch(
    spd_csr: torch.Tensor, tentative: torch.Tensor, prolongation: torch.Tensor
) -> None:
    narrowed = native.csr_operand(spd_csr)
    assert narrowed is not None

    got = native.smoothed_prolongation(narrowed, tentative, _OMEGA, ZERO_PIVOT_TOL)

    _assert_csr_matches(got, prolongation)
    _assert_rows_ascend(got)


@pytest.fixture
def box3d_csr(box3d_dense: torch.Tensor) -> torch.Tensor:
    """The 3-D box Laplacian as CSR: MKL's ``A @ P0`` leaves its rows unsorted."""
    return box3d_dense.to_sparse_csr()


@pytest.fixture
def box3d_prolongation(box3d_csr: torch.Tensor) -> torch.Tensor:
    """Torch-path smoothed prolongation over ``box3d_csr``'s strong aggregates."""
    aggregate = aggregation.sparse_strong_aggregation(box3d_csr, _THETA)
    tentative = sparse_piecewise_constant_prolongation(aggregate, dtype=torch.float64)
    return aggregation._torch_smoothed_prolongation(box3d_csr, tentative, _OMEGA)


def test_torch_prolongation_stores_each_column_once(
    box3d_csr: torch.Tensor, box3d_prolongation: torch.Tensor
) -> None:
    """MKL's ``A @ P0`` leaves box3d rows unsorted; ``P`` must still hold each column once."""
    narrowed = native.csr_operand(box3d_csr)
    assert narrowed is not None
    aggregate = aggregation.sparse_strong_aggregation(box3d_csr, _THETA)
    tentative = sparse_piecewise_constant_prolongation(aggregate, dtype=torch.float64)
    expected = native.smoothed_prolongation(narrowed, tentative, _OMEGA, ZERO_PIVOT_TOL)

    _assert_rows_ascend(box3d_prolongation)
    assert box3d_prolongation._nnz() == expected._nnz()
    _assert_csr_matches(box3d_prolongation, expected)


def test_galerkin_matches_torch(spd_csr: torch.Tensor, prolongation: torch.Tensor) -> None:
    narrowed = native.csr_operand(spd_csr)
    assert narrowed is not None

    got = native.galerkin(prolongation, narrowed)

    expected = galerkin._torch_galerkin(prolongation, spd_csr)
    _assert_csr_matches(got, expected)
    assert got._nnz() == expected._nnz()
    _assert_rows_ascend(got)


def test_smoothed_prolongation_zero_diagonal_row_matches_torch(
    isolated_csr: torch.Tensor,
) -> None:
    """Row 4 stores no diagonal and node 3 is isolated: the 1.0 substitute and empty rows."""
    aggregate = torch.tensor([0, 0, 0, -1, -1])
    tentative = sparse_piecewise_constant_prolongation(aggregate, dtype=torch.float64)
    narrowed = native.csr_operand(isolated_csr)
    assert narrowed is not None

    got = native.smoothed_prolongation(narrowed, tentative, _OMEGA, ZERO_PIVOT_TOL)

    _assert_csr_matches(
        got, aggregation._torch_smoothed_prolongation(isolated_csr, tentative, _OMEGA)
    )


def test_tensor_omega_matches_float_omega(
    spd_csr: torch.Tensor, tentative: torch.Tensor, prolongation: torch.Tensor
) -> None:
    got = aggregation.sparse_smoothed_prolongation(
        spd_csr, tentative, torch.tensor(_OMEGA, dtype=torch.float64)
    )

    _assert_csr_matches(got, prolongation)


@pytest.fixture
def native_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Names of the native S16 and S17 kernels called."""
    calls: list[str] = []
    for name in ("smoothed_prolongation", "galerkin"):
        real = getattr(native, name)

        def spy(*args: object, _real: Callable[..., torch.Tensor] = real, _name: str = name):
            calls.append(_name)
            return _real(*args)

        monkeypatch.setattr(native, name, spy)
    return calls


def test_float64_csr_goes_native(
    spd_csr: torch.Tensor,
    tentative: torch.Tensor,
    prolongation: torch.Tensor,
    native_calls: list[str],
) -> None:
    aggregation.sparse_smoothed_prolongation(spd_csr, tentative, _OMEGA)
    galerkin.form_sparse_sparse(prolongation, spd_csr)

    assert native_calls == ["smoothed_prolongation", "galerkin"]


def test_float32_stays_torch(
    spd_csr: torch.Tensor,
    tentative: torch.Tensor,
    prolongation: torch.Tensor,
    native_calls: list[str],
) -> None:
    single = spd_csr.to(torch.float32)
    aggregation.sparse_smoothed_prolongation(single, tentative.to(torch.float32), _OMEGA)
    galerkin.form_sparse_sparse(prolongation.to(torch.float32), single)

    assert native_calls == []
