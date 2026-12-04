"""Fixtures for ``torchalg.models`` tests.

Modular, composable fixtures per project convention - no inline test data.
Builds on the session-wide ``torch_dtype`` fixture from ``tests/conftest.py``.
"""

from __future__ import annotations

import pytest
import torch

from torchalg.models.history import DirectionHistory, ResidualHistory

STATE_VECTOR_SIZE = 5


# =============================================================================
# history.py fixtures
# =============================================================================


@pytest.fixture
def empty_direction_history() -> DirectionHistory:
    """An empty ``DirectionHistory`` with a window size of 2.

    Returns:
        DirectionHistory: Empty history, ``max_size=2`` (small enough to
            exercise truncation with only 3 ``add`` calls).
    """
    return DirectionHistory.empty(max_size=2)


@pytest.fixture
def empty_residual_history() -> ResidualHistory:
    """An empty ``ResidualHistory``.

    Returns:
        ResidualHistory: History with no recorded norms.
    """
    return ResidualHistory.empty()


@pytest.fixture
def direction_vector_sequence(
    torch_dtype: torch.dtype,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Three distinct ``(d, q)`` pairs for exercising ``DirectionHistory.add``.

    Returns:
        list[tuple[torch.Tensor, torch.Tensor]]: Three ``(d, q)`` pairs,
            each vector a distinct constant fill so truncation/ordering is
            unambiguous to assert on.
    """
    n = STATE_VECTOR_SIZE
    return [
        (
            torch.full((n,), float(i), dtype=torch_dtype),
            torch.full((n,), float(i + 100), dtype=torch_dtype),
        )
        for i in range(3)
    ]
