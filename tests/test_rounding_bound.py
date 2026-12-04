"""The rounding bound the parity tests compare continuous results with."""

from __future__ import annotations

import numpy as np
import pytest

from tests.support.rounding import (
    EPS,
    assert_within_rounding,
    condition_number,
    hierarchy_conditions,
)

SIZE = 100
COND = 10.0
ACCEPTED = 50.0
"""An error of ``ACCEPTED * n * eps * cond * max|ref|``: inside the default ``c = 100``."""
REJECTED = 200.0


@pytest.fixture
def reference() -> np.ndarray:
    """A reference result with ``max |ref| = 2``."""
    return np.array([2.0, -1.0, 0.5])


@pytest.fixture
def semidefinite_with_zero_row() -> np.ndarray:
    """``diag(4, 0, 1)``: condition number 4 on its support."""
    return np.diag([4.0, 0.0, 1.0])


@pytest.fixture
def zero_level() -> np.ndarray:
    """An all-zero coarse level (PyAMG drops every candidate of a degenerate aggregate)."""
    return np.zeros((2, 2))


def _perturbed(reference: np.ndarray, multiple: float) -> np.ndarray:
    return reference + multiple * SIZE * EPS * COND * np.abs(reference).max()


def test_accepts_a_difference_inside_the_bound(reference: np.ndarray) -> None:
    assert_within_rounding(_perturbed(reference, ACCEPTED), reference, n=SIZE, cond=COND)


def test_rejects_a_difference_outside_the_bound(reference: np.ndarray) -> None:
    with pytest.raises(AssertionError, match="exceeds"):
        assert_within_rounding(_perturbed(reference, REJECTED), reference, n=SIZE, cond=COND)


def test_condition_number_ignores_zero_rows(semidefinite_with_zero_row: np.ndarray) -> None:
    assert condition_number(semidefinite_with_zero_row) == pytest.approx(4.0)


def test_zero_matrix_has_condition_one_and_levels_take_the_running_maximum(
    semidefinite_with_zero_row: np.ndarray, zero_level: np.ndarray
) -> None:
    assert condition_number(zero_level) == 1.0
    assert hierarchy_conditions([semidefinite_with_zero_row, zero_level]) == [4.0, 4.0]
