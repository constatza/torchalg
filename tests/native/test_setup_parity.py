"""Native setup kernels against the torch/Python oracle (exact rows: ``torch.equal``)."""

from __future__ import annotations

from typing import Literal

import pytest
import torch

from tests.support.reference_native import recurrence_schedule, torch_depth_neighborhood
from torchalg.sparse.kernels.depth_neighborhood import sparse_depth_neighborhood
from torchalg.sparse.kernels.triangular import level_schedule


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_level_schedule_matches_recurrence_oracle(
    spd_csr: torch.Tensor, direction: Literal["forward", "backward"]
) -> None:
    n = spd_csr.shape[0]
    row = torch.repeat_interleave(torch.arange(n), spd_csr.crow_indices().diff().long())
    col = spd_csr.col_indices().long()
    strict = col < row if direction == "forward" else col > row
    order, sizes = recurrence_schedule(row[strict], col[strict], n, direction)

    schedule = level_schedule(spd_csr, direction=direction)

    assert torch.equal(schedule.row_order, order)
    assert torch.equal(schedule.level_sizes, sizes)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_depth_neighborhood_matches_torch_oracle(spd_csr: torch.Tensor, depth: int) -> None:
    expected = torch_depth_neighborhood(spd_csr, depth)

    got = sparse_depth_neighborhood(spd_csr, depth)

    assert got.layout == torch.sparse_csr
    assert got.values().dtype == expected.values().dtype
    assert torch.equal(got.crow_indices(), expected.crow_indices())
    assert torch.equal(got.col_indices(), expected.col_indices())
    assert torch.equal(got.values(), expected.values())


@pytest.mark.parametrize("depth", [1, 3])
def test_depth_neighborhood_keeps_isolated_nodes(isolated_csr: torch.Tensor, depth: int) -> None:
    expected = torch_depth_neighborhood(isolated_csr, depth)

    got = sparse_depth_neighborhood(isolated_csr, depth)

    assert torch.equal(got.crow_indices(), expected.crow_indices())
    assert torch.equal(got.col_indices(), expected.col_indices())
