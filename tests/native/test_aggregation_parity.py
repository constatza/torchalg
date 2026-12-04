"""Native greedy aggregation against the Python oracle (exact: ``torch.equal``)."""

from __future__ import annotations

import torch

from tests.support.reference_native import torch_standard_aggregation
from torchalg.sparse.kernels.strength import sparse_strength_of_connection
from torchalg.sparse.preconditioners.amg.aggregation import sparse_standard_aggregation

_THETA = 0.25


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
