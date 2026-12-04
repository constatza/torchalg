"""Native ``sparse_diagonal`` and CR independent set against their Python oracles (``torch.equal``)."""

from __future__ import annotations

import pytest
import torch

import torchalg.sparse.kernels.diagonal as diagonal_module
from tests.native.conftest import _kron_sum, _laplacian_1d
from tests.support.reference_native import torch_independent_set
from torchalg import pcg
from torchalg.sparse.kernels.diagonal import _torch_diagonal, sparse_diagonal
from torchalg.sparse.preconditioners.amg._compatible_relaxation import _independent_set_of
from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner

_LEVEL_FIXTURES = ["lap2d_dense", "box3d_setup_dense"]
_PCG_RTOL = 1e-8
_PCG_MAXITER = 200
_PRIORITY_SEED = 11


def _csr_with(dense: torch.Tensor, index_dtype: torch.dtype) -> torch.Tensor:
    csr = dense.to_sparse_csr()
    return torch.sparse_csr_tensor(
        csr.crow_indices().to(index_dtype),
        csr.col_indices().to(index_dtype),
        csr.values(),
        csr.shape,
        check_invariants=False,
    )


@pytest.fixture
def missing_diagonal_csr(spd_dense: torch.Tensor, index_dtype: torch.dtype) -> torch.Tensor:
    """``spd_dense`` with every fifth diagonal entry removed from storage."""
    dense = spd_dense.clone()
    idx = torch.arange(0, dense.shape[0], 5)
    dense[idx, idx] = 0.0
    return _csr_with(dense, index_dtype)


@pytest.fixture
def box3d_setup_dense() -> torch.Tensor:
    """7-point 3-D Laplacian on a 10^3 grid: the 6^3 ``box3d_dense`` is too small for CR to coarsen."""
    return _kron_sum(*[_laplacian_1d(10)] * 3)


@pytest.fixture
def priority(spd_csr: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(_PRIORITY_SEED)
    return torch.rand(spd_csr.shape[0], generator=generator, dtype=torch.float64)


def test_diagonal_matches_oracle(spd_csr: torch.Tensor) -> None:
    got = sparse_diagonal(spd_csr)

    assert got.dtype == torch.float64
    assert torch.equal(got, _torch_diagonal(spd_csr))


def test_diagonal_reads_zero_for_missing_entries(missing_diagonal_csr: torch.Tensor) -> None:
    got = sparse_diagonal(missing_diagonal_csr)

    assert torch.equal(got, _torch_diagonal(missing_diagonal_csr))
    assert got[0] == 0.0


def test_diagonal_keeps_explicit_zeros(explicit_zero_csr: torch.Tensor) -> None:
    assert torch.equal(sparse_diagonal(explicit_zero_csr), _torch_diagonal(explicit_zero_csr))


def test_diagonal_of_empty_rows(isolated_csr: torch.Tensor) -> None:
    assert torch.equal(sparse_diagonal(isolated_csr), _torch_diagonal(isolated_csr))


def test_diagonal_float32_keeps_torch_path(spd_csr: torch.Tensor) -> None:
    single = spd_csr.to(torch.float32)

    assert sparse_diagonal(single).dtype == torch.float32
    assert torch.equal(sparse_diagonal(single), _torch_diagonal(single))


def test_independent_set_matches_oracle(spd_csr: torch.Tensor, priority: torch.Tensor) -> None:
    candidates = torch.ones(spd_csr.shape[0], dtype=torch.bool)
    candidates[::3] = False

    fine = torch.ones_like(candidates)
    fine[::5] = False
    candidates &= fine

    got = _independent_set_of(candidates, spd_csr, priority, fine, guidance_graph=spd_csr)

    assert got.dtype == torch.bool
    assert torch.equal(got, torch_independent_set(candidates, spd_csr, priority, fine))


def test_independent_set_with_default_graph(spd_csr: torch.Tensor, priority: torch.Tensor) -> None:
    from torchalg.sparse.kernels.depth_neighborhood import sparse_depth_neighborhood

    candidates = torch.ones(spd_csr.shape[0], dtype=torch.bool)

    got = _independent_set_of(candidates, spd_csr, priority, candidates)

    expected = torch_independent_set(
        candidates, sparse_depth_neighborhood(spd_csr, 1), priority, candidates
    )
    assert torch.equal(got, expected)


@pytest.mark.parametrize("fixture_name", _LEVEL_FIXTURES)
def test_bootstrap_hierarchy_and_iterations_match_oracle(
    fixture_name: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torchalg.sparse.preconditioners.amg._compatible_relaxation as cr_module

    csr = request.getfixturevalue(fixture_name).to_sparse_csr()
    rhs = torch.rand(csr.shape[0], generator=torch.Generator().manual_seed(3), dtype=torch.float64)

    native_sizes, native_iterations = _solve(csr, rhs)

    monkeypatch.setattr(diagonal_module, "DIAGONAL_BY_DEVICE", {})
    monkeypatch.setattr(
        cr_module,
        "_independent_set_of",
        lambda candidates, matrix, measure, fine, guidance_graph=None: torch_independent_set(
            candidates,
            guidance_graph if guidance_graph is not None else _default_graph(matrix),
            measure,
            fine,
        ),
    )

    assert _solve(csr, rhs) == (native_sizes, native_iterations)


def _default_graph(matrix: torch.Tensor) -> torch.Tensor:
    from torchalg.sparse.kernels.depth_neighborhood import sparse_depth_neighborhood

    return sparse_depth_neighborhood(matrix, 1)


def _solve(csr: torch.Tensor, rhs: torch.Tensor) -> tuple[list[int], int]:
    preconditioner = BootstrapAMGPreconditioner(
        k_r=6, eta=2, n_bootstrap_cycles=1, nu=3, caliber=3, max_levels=4, max_coarse=30, seed=5
    )
    preconditioner.setup(csr)
    _, info = pcg(csr, rhs, preconditioner=preconditioner, rtol=_PCG_RTOL, maxiter=_PCG_MAXITER)
    sizes = [matrix.shape[0] for matrix in preconditioner.result.matrices]
    assert len(sizes) > 1
    return sizes, info.iterations
