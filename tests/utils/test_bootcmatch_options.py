"""Pure-function tests for ``torchalg.utils.bootcmatch_options``."""

from __future__ import annotations

import torch

from torchalg.utils.bootcmatch_options import (
    SLOW_COARSENING_FACTOR,
    CoarseBound,
    CoarseSizeRule,
    MatchingWeights,
    matching_weight_values,
)


def test_log_product_keeps_non_edges_and_takes_the_log_of_the_magnitude() -> None:
    values = torch.tensor([float("-inf"), 0.5, 1.5, -2.0], dtype=torch.float64)

    transformed = matching_weight_values(values, MatchingWeights.LOG_PRODUCT)

    expected = torch.tensor([float("-inf"), 0.5, 1.5, 2.0], dtype=torch.float64).log()
    expected[0] = float("-inf")
    torch.testing.assert_close(transformed, expected)
    assert matching_weight_values(values, MatchingWeights.RAW) is values


def test_fixed_bound_never_stops_the_sweeps() -> None:
    bound = CoarseBound(max_coarse=10, rule=CoarseSizeRule.FIXED)

    assert bound.sweep_done(1000, 999) == (bound, False)
    assert bound.sweep_done(20, 5) == (bound, False)
    assert bound.limit == 10


def test_slow_coarsening_raises_the_bound_for_the_rest_of_the_hierarchy() -> None:
    bound = CoarseBound(max_coarse=10, rule=CoarseSizeRule.SLOW_COARSENING)

    bound, stop = bound.sweep_done(1000, 500)
    assert not stop
    assert bound.limit == 10
    bound, stop = bound.sweep_done(110, 100)
    assert stop
    assert bound.limit == 10 * SLOW_COARSENING_FACTOR
    bound, stop = bound.sweep_done(100, 50)
    assert stop
    assert bound.limit == 10 * SLOW_COARSENING_FACTOR
