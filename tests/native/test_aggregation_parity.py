"""Native greedy aggregation against the Python oracle (exact: ``torch.equal``)."""

from __future__ import annotations

import pytest
import torch

import torchalg.sparse.preconditioners.amg.aggregation as aggregation_module
from tests.support.reference_native import torch_standard_aggregation
from torchalg.multigrid.hierarchy import build_hierarchy
from torchalg.sparse.kernels.strength import sparse_strength_of_connection
from torchalg.sparse.preconditioners.amg.aggregation import sparse_standard_aggregation
from torchalg.sparse.preconditioners.amg.coarsening import AggregationCoarsening

_THETA = 0.25
_N_LEVELS = 3
_LEVEL_THETA = 0.05
_LEVEL_FIXTURES = ["lap2d_dense", "box3d_dense"]


def test_aggregation_matches_oracle(spd_csr: torch.Tensor) -> None:
    strength = sparse_strength_of_connection(spd_csr, _THETA)

    got = sparse_standard_aggregation(strength)

    assert got.dtype == torch.long
    assert torch.equal(got, torch_standard_aggregation(strength))


def test_aggregation_marks_isolated_nodes(isolated_csr: torch.Tensor) -> None:
    strength = sparse_strength_of_connection(isolated_csr, _THETA)
    expected = torch_standard_aggregation(strength)

    got = sparse_standard_aggregation(strength)

    assert torch.equal(got, expected)
    assert got[3] == -1
    assert got[4] == -1


@pytest.mark.parametrize("fixture_name", _LEVEL_FIXTURES)
def test_hierarchy_level_sizes_match_oracle(
    fixture_name: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    csr = request.getfixturevalue(fixture_name).to_sparse_csr()
    native_sizes = _level_sizes(csr)

    monkeypatch.setattr(
        aggregation_module,
        "STRONG_AGGREGATION_BY_DEVICE",
        {
            "cpu": lambda matrix, theta: torch_standard_aggregation(
                sparse_strength_of_connection(matrix, theta)
            )
        },
    )

    assert _level_sizes(csr) == native_sizes


def _level_sizes(csr: torch.Tensor) -> list[int]:
    hierarchy = build_hierarchy(csr, AggregationCoarsening(theta=_LEVEL_THETA), n_levels=_N_LEVELS)
    return [level.matrix.shape[0] for level in hierarchy.levels]
