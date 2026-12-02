"""Native LS candidates and row-parallel depth neighbourhood against the torch spec.

Exact class: the fused kernel must return the pairs the torch spec gets by filtering the
torch reference neighbourhood (``tests/support/reference_native.py``), bit for bit, at one
and at six threads.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager

import pytest
import torch

from tests.support.reference_native import torch_depth_neighborhood
from torchalg.sparse.kernels.depth_neighborhood import (
    _torch_ls_candidates,
    sparse_depth_neighborhood,
    sparse_ls_candidates,
)

_THREAD_COUNTS = [1, 6]
_COARSE_FRACTION = 0.35


@pytest.fixture(params=["lap2d", "box3d"])
def stencil_csr(request: pytest.FixtureRequest, index_dtype: torch.dtype) -> torch.Tensor:
    """The lap2d or box3d fixture as CSR with ``index_dtype`` indices."""
    csr = request.getfixturevalue(f"{request.param}_dense").to_sparse_csr()
    return torch.sparse_csr_tensor(
        csr.crow_indices().to(index_dtype),
        csr.col_indices().to(index_dtype),
        csr.values(),
        csr.shape,
        check_invariants=False,
    )


@pytest.fixture
def coarse_mask(stencil_csr: torch.Tensor, test_seed: int) -> torch.Tensor:
    """Seeded random coarse mask over ``stencil_csr``'s rows."""
    generator = torch.Generator().manual_seed(test_seed)
    return torch.rand(stencil_csr.shape[0], generator=generator) < _COARSE_FRACTION


@pytest.mark.parametrize("threads", _THREAD_COUNTS)
@pytest.mark.parametrize("depth", [1, 3])
def test_ls_candidates_match_the_torch_spec(
    stencil_csr: torch.Tensor,
    coarse_mask: torch.Tensor,
    with_threads: Callable[[int], AbstractContextManager[None]],
    threads: int,
    depth: int,
) -> None:
    expected_row, expected_col = _torch_ls_candidates(
        stencil_csr, coarse_mask, depth, torch_depth_neighborhood
    )

    with with_threads(threads):
        got_row, got_col = sparse_ls_candidates(stencil_csr, coarse_mask, depth)

    assert torch.equal(got_row, expected_row)
    assert torch.equal(got_col, expected_col)


@pytest.mark.parametrize("threads", _THREAD_COUNTS)
def test_depth_neighborhood_matches_the_oracle_on_any_thread_count(
    stencil_csr: torch.Tensor,
    with_threads: Callable[[int], AbstractContextManager[None]],
    threads: int,
) -> None:
    expected = torch_depth_neighborhood(stencil_csr, 3)

    with with_threads(threads):
        got = sparse_depth_neighborhood(stencil_csr, 3)

    assert torch.equal(got.crow_indices(), expected.crow_indices())
    assert torch.equal(got.col_indices(), expected.col_indices())


def test_ls_candidates_of_an_all_coarse_mask_are_empty(stencil_csr: torch.Tensor) -> None:
    mask = torch.ones(stencil_csr.shape[0], dtype=torch.bool)

    row, col = sparse_ls_candidates(stencil_csr, mask, 3)

    assert row.numel() == 0 and col.numel() == 0
