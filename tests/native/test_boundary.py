"""The compiled extension's build profile and input validation."""

from __future__ import annotations

import numpy as np
import pytest

from torchalg import _rust


def test_extension_is_a_release_build() -> None:
    assert _rust.build_profile() == "release"


@pytest.fixture
def chain_edges() -> tuple[np.ndarray, np.ndarray]:
    """Strict forward dependencies of a 3-row chain: row 1 on 0, row 2 on 1."""
    return np.array([1, 2], dtype=np.int64), np.array([0, 1], dtype=np.int64)


def test_level_schedule_rejects_a_non_strict_dependency(
    chain_edges: tuple[np.ndarray, np.ndarray],
) -> None:
    dep_row, dep_col = chain_edges
    with pytest.raises(ValueError, match="column index out of range"):
        _rust.level_schedule(dep_row, dep_col, 3, "backward")


def test_level_schedule_rejects_mixed_index_widths(
    chain_edges: tuple[np.ndarray, np.ndarray],
) -> None:
    dep_row, dep_col = chain_edges
    with pytest.raises(ValueError, match="share one index dtype"):
        _rust.level_schedule(dep_row, dep_col.astype(np.int32), 3, "forward")


def test_level_schedule_rejects_a_negative_index(
    chain_edges: tuple[np.ndarray, np.ndarray],
) -> None:
    dep_row, _ = chain_edges
    with pytest.raises(ValueError, match="negative index"):
        _rust.level_schedule(dep_row, np.array([0, -1], dtype=np.int64), 3, "forward")


@pytest.fixture
def unsorted_row_csr() -> tuple[np.ndarray, np.ndarray]:
    """A 2 x 2 CSR whose first row lists its columns in descending order."""
    return np.array([0, 2, 2], dtype=np.int64), np.array([1, 0], dtype=np.int64)


def test_depth_neighborhood_rejects_unsorted_columns(
    unsorted_row_csr: tuple[np.ndarray, np.ndarray],
) -> None:
    crow, col = unsorted_row_csr
    with pytest.raises(ValueError, match="not strictly ascending"):
        _rust.depth_neighborhood(crow, col, 2, 1)


def test_depth_neighborhood_rejects_mixed_index_widths(
    unsorted_row_csr: tuple[np.ndarray, np.ndarray],
) -> None:
    crow, col = unsorted_row_csr
    with pytest.raises(ValueError, match="share one index dtype"):
        _rust.depth_neighborhood(crow, col.astype(np.int32), 2, 1)


def test_depth_neighborhood_rejects_a_negative_index(
    unsorted_row_csr: tuple[np.ndarray, np.ndarray],
) -> None:
    crow, _ = unsorted_row_csr
    with pytest.raises(ValueError, match="negative index"):
        _rust.depth_neighborhood(crow, np.array([-1, 0], dtype=np.int64), 2, 1)
