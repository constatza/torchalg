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
    with pytest.raises(ValueError, match="dependency edge at position 0"):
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


@pytest.fixture
def diagonal_csr() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(crow, col, values)`` of ``diag(2, 4)``: both a lower and an upper triangle."""
    return (
        np.array([0, 1, 2], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        np.array([2.0, 4.0]),
    )


def _pcg(
    matrix: tuple[np.ndarray, np.ndarray, np.ndarray],
    pair: tuple[_rust.TriangularSolver, _rust.TriangularSolver],
) -> None:
    crow, col, values = matrix
    n = crow.size - 1
    _rust.pcg(
        (crow, col, values, n, n), np.ones(n), None, pair, float(np.sqrt(n)), 1e-8, 0.0, 10, 1
    )


def test_pcg_rejects_a_swapped_triangular_pair(
    diagonal_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    forward = _rust.triangular_solver(*diagonal_csr, 2, "forward")
    backward = _rust.triangular_solver(*diagonal_csr, 2, "backward")
    with pytest.raises(ValueError, match="forward substitution solves the upper triangle"):
        _pcg(diagonal_csr, (backward, forward))


@pytest.fixture
def identity3_csr() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(crow, col, values)`` of the 3 x 3 identity."""
    return np.array([0, 1, 2, 3]), np.array([0, 1, 2]), np.ones(3)


def test_pcg_rejects_a_triangular_pair_of_another_size(
    diagonal_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
    identity3_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    forward = _rust.triangular_solver(*identity3_csr, 3, "forward")
    backward = _rust.triangular_solver(*identity3_csr, 3, "backward")
    with pytest.raises(ValueError, match="forward rows has length 3, expected 2"):
        _pcg(diagonal_csr, (forward, backward))


def test_independent_set_rejects_an_out_of_range_order() -> None:
    crow, col = np.array([0, 0], dtype=np.int64), np.array([], dtype=np.int64)
    with pytest.raises(ValueError, match="order entry out of range"):
        _rust.independent_set(np.array([1]), np.array([True]), crow, col)


def test_level_schedule_raises_memory_error_on_an_unallocatable_size() -> None:
    empty = np.array([], dtype=np.int64)
    with pytest.raises(MemoryError):
        _rust.level_schedule(empty, empty, 2**62, "forward")


def test_level_schedule_raises_memory_error_when_the_size_overflows() -> None:
    empty = np.array([], dtype=np.int64)
    with pytest.raises(MemoryError):
        _rust.level_schedule(empty, empty, 2**64 - 1, "forward")


def test_arnoldi_raises_memory_error_on_an_unallocatable_basis(
    diagonal_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    crow, col, values = diagonal_csr
    with pytest.raises(MemoryError):
        _rust.arnoldi((crow, col, values, 2, 2), np.array([1.0, 0.0]), 2**62, 1)
