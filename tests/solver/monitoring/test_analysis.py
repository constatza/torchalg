"""Tests for ``torchalg.monitoring.analysis``."""

from __future__ import annotations

import math

import pytest

from torchalg.monitoring.analysis import golub_meurant_error_bound


class TestGolubMeurantErrorBound:
    """Tests for ``golub_meurant_error_bound``."""

    def test_matches_hand_computed_windowed_sum(self) -> None:
        """Each entry is sqrt of the forward-windowed sum of decrements."""
        decrements = [1.0, 0.5, 0.25, 0.125]

        bound = golub_meurant_error_bound(decrements, delay=2)

        expected = (
            math.sqrt(1.0 + 0.5),
            math.sqrt(0.5 + 0.25),
            math.sqrt(0.25 + 0.125),
            math.sqrt(0.125),
        )
        assert bound == pytest.approx(expected)

    def test_full_delay_sums_all_remaining_decrements(self) -> None:
        """A delay covering the whole tail reduces to a single cumulative sum per index."""
        decrements = [1.0, 2.0, 3.0]

        bound = golub_meurant_error_bound(decrements, delay=10)

        assert bound == pytest.approx((math.sqrt(6.0), math.sqrt(5.0), math.sqrt(3.0)))

    def test_empty_decrements_returns_empty_tuple(self) -> None:
        """No recorded decrements means no bound values."""
        assert golub_meurant_error_bound([], delay=5) == ()
