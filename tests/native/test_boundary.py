"""The compiled extension's build profile and input validation."""

from __future__ import annotations

import numpy as np
import pytest

from torchalg import _rust


def test_extension_is_a_release_build() -> None:
    assert _rust.build_profile() == "release"


def test_extension_aligns_its_loops() -> None:
    # .cargo/config.toml's flag; an exported RUSTFLAGS would silently replace it.
    assert "-align-loops=64" in _rust.build_rustflags()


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
        _rust.depth_neighborhood(crow, col, 2, 1, 1)


def test_depth_neighborhood_rejects_mixed_index_widths(
    unsorted_row_csr: tuple[np.ndarray, np.ndarray],
) -> None:
    crow, col = unsorted_row_csr
    with pytest.raises(ValueError, match="share one index dtype"):
        _rust.depth_neighborhood(crow, col.astype(np.int32), 2, 1, 1)


def test_depth_neighborhood_rejects_a_negative_index(
    unsorted_row_csr: tuple[np.ndarray, np.ndarray],
) -> None:
    crow, _ = unsorted_row_csr
    with pytest.raises(ValueError, match="negative index"):
        _rust.depth_neighborhood(crow, np.array([-1, 0], dtype=np.int64), 2, 1, 1)


def test_ls_candidates_reject_a_mask_that_disagrees_with_the_matrix() -> None:
    """The mask sets ``n``, so a mismatch surfaces as the row pointer's length."""
    crow, col = np.array([0, 1, 2], dtype=np.int64), np.array([1, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="crow has length 4, expected 3"):
        _rust.ls_candidates(
            np.array([0, 1, 2, 2], dtype=np.int64), col, np.zeros(2, dtype=bool), 1, 1
        )
    with pytest.raises(ValueError, match="thread"):
        _rust.ls_candidates(crow, col, np.zeros(2, dtype=bool), 1, 0)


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
        (crow, col, values, n, n),
        np.ones(n),
        None,
        pair,
        (float(np.sqrt(n)), 1e-8, 0.0, 10),
        None,
        None,
        1,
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


def test_independent_set_rejects_a_short_measure() -> None:
    crow, col = np.array([0, 0], dtype=np.int64), np.array([], dtype=np.int64)
    with pytest.raises(ValueError, match="measure has length 0, expected 1"):
        _rust.independent_set(np.array([]), np.array([True]), np.array([True]), crow, col)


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


@pytest.fixture
def laplacian_csr() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(crow, col, values)`` of the 4 x 4 ``tridiag(-1, 2, -1)`` with int32 indices."""
    return (
        np.array([0, 2, 5, 8, 10], dtype=np.int32),
        np.array([0, 1, 0, 1, 2, 1, 2, 3, 2, 3], dtype=np.int32),
        np.array([2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0]),
    )


@pytest.fixture
def pair_transfers() -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
    """``(crow, col, values)`` of ``P`` (4 x 2, rows paired) and ``R = P^T``, int32 indices."""
    return (
        (
            np.array([0, 1, 2, 3, 4], dtype=np.int32),
            np.array([0, 0, 1, 1], dtype=np.int32),
            np.ones(4),
        ),
        (np.array([0, 2, 4], dtype=np.int32), np.array([0, 1, 2, 3], dtype=np.int32), np.ones(4)),
    )


def _as_index(
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray], dtype: type[np.integer]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    crow, col, values = arrays
    return crow.astype(dtype), col.astype(dtype), values


@pytest.mark.parametrize("dtype", [np.int32, np.int64], ids=["int32", "int64"])
def test_pcg_accepts_either_index_width(
    laplacian_csr: tuple[np.ndarray, np.ndarray, np.ndarray], dtype: type[np.integer]
) -> None:
    crow, col, values = _as_index(laplacian_csr, dtype)
    run = _rust.pcg(
        (crow, col, values, 4, 4), np.ones(4), None, None, (2.0, 1e-12, 0.0, 10), None, None, 1
    )
    assert run.status == "converged"
    assert run.iterations <= 4
    np.testing.assert_allclose(run.x, [2.0, 3.0, 3.0, 2.0], rtol=1e-12)


def test_pcg_matches_bitwise_across_index_widths(
    laplacian_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    runs = [
        _rust.pcg(
            (*_as_index(laplacian_csr, dtype), 4, 4),
            np.ones(4),
            None,
            None,
            (2.0, 1e-12, 0.0, 10),
            None,
            None,
            1,
        )
        for dtype in (np.int32, np.int64)
    ]
    assert np.array_equal(runs[0].x, runs[1].x)
    assert np.array_equal(runs[0].residual_norms, runs[1].residual_norms)


def test_arnoldi_matches_bitwise_across_index_widths(
    laplacian_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    first = np.full(4, 0.5)
    narrow, wide = (
        _rust.arnoldi((*_as_index(laplacian_csr, dtype), 4, 4), first, 3, 1)
        for dtype in (np.int32, np.int64)
    )
    assert np.array_equal(narrow[0], wide[0])
    assert np.array_equal(narrow[1], wide[1])


def test_multigrid_matches_bitwise_across_index_widths(
    laplacian_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
    pair_transfers: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...],
) -> None:
    prolongation, restriction = pair_transfers
    # (R A P)^-1 = [[2, -1], [-1, 2]]^-1.
    inverse = np.array([[2.0, 1.0], [1.0, 2.0]]) / 3.0
    rhs = np.array([1.0, -2.0, 0.5, 3.0])
    narrow, wide = (
        _rust.multigrid(
            [
                (
                    ("gauss_seidel", (*_as_index(laplacian_csr, dtype), 4, 4), 1e-14, "natural"),
                    (
                        (*_as_index(prolongation, dtype), 4, 2),
                        (*_as_index(restriction, dtype), 2, 4),
                    ),
                )
            ],
            inverse,
            1,
            1,
            1,
        ).apply(rhs, 1)
        for dtype in (np.int32, np.int64)
    )
    assert np.array_equal(narrow, wide)


def test_multigrid_rejects_an_unknown_smoother_kind(
    laplacian_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
    pair_transfers: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...],
) -> None:
    prolongation, restriction = pair_transfers
    level = (
        ("chebyshev", (*laplacian_csr, 4, 4), 1e-14),
        ((*prolongation, 4, 2), (*restriction, 2, 4)),
    )
    with pytest.raises(TypeError, match="LevelArg") as raised:
        _rust.multigrid([level], np.eye(2), 1, 1, 1)  # ty: ignore[invalid-argument-type]
    assert str(raised.value.__cause__) == 'unknown smoother "chebyshev"'


def test_pcg_rejects_mixed_index_widths(
    laplacian_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    crow, col, values = laplacian_csr
    with pytest.raises(ValueError, match="share one index dtype"):
        _rust.pcg(
            (crow, col.astype(np.int64), values, 4, 4),
            np.ones(4),
            None,
            None,
            (2.0, 1e-12, 0.0, 10),
            None,
            None,
            1,
        )


def test_arnoldi_of_an_empty_matrix_returns_a_zero_hessenberg() -> None:
    empty = np.array([], dtype=np.int32)
    basis, hessenberg = _rust.arnoldi(
        (np.zeros(1, dtype=np.int32), empty, np.array([]), 0, 0), np.array([]), 2, 1
    )
    assert basis.size == 0
    assert np.array_equal(hessenberg, np.zeros(6))


@pytest.fixture
def tridiagonal_system() -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, int, int], np.ndarray]:
    """``(crow, col, values, 3, 3)`` of ``tridiag(-1, 2, -1)`` and a right-hand side."""
    crow = np.array([0, 2, 5, 7], dtype=np.int32)
    col = np.array([0, 1, 0, 1, 2, 1, 2], dtype=np.int32)
    values = np.array([2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0])
    return (crow, col, values, 3, 3), np.array([1.0, 0.0, 1.0])


def test_pcg_returns_a_named_run(
    tridiagonal_system: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, int, int], np.ndarray],
) -> None:
    matrix, b = tridiagonal_system
    stop = (float(np.linalg.norm(b)), 1e-12, 0.0, 10)
    run = _rust.pcg(matrix, b, None, None, stop, None, None, 1)
    assert isinstance(run, _rust.PcgRun)
    assert run.status == "converged"
    assert run.iterations == len(run.residual_norms) - 1
    np.testing.assert_allclose(run.x, [1.0, 1.0, 1.0])
    assert run.error_norms.size == 0


def test_pcg_rejects_a_deflation_of_the_wrong_shape(
    laplacian_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    crow, col, values = laplacian_csr
    block = np.ones((4, 2))
    with pytest.raises(ValueError, match="E factor"):
        _rust.pcg(
            (crow, col, values, 4, 4),
            np.ones(4),
            None,
            None,
            (2.0, 1e-12, 0.0, 10),
            None,
            (block, block, np.ones((3, 3))),
            1,
        )


@pytest.fixture(
    params=[
        ("A Z columns", np.ones((2, 4)), np.ones((2, 2))),
        ("E factor rows", np.ones((4, 2)), np.ones((4, 1))),
    ],
    ids=["transposed-az", "flat-factor"],
)
def misshapen_deflation(
    request: pytest.FixtureRequest,
) -> tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """A deflation whose blocks have the right totals but the wrong shapes."""
    what, az, factor = request.param
    return what, (az, np.ones((4, 2)), factor)


def test_pcg_rejects_a_deflation_with_the_right_totals_but_wrong_shapes(
    laplacian_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
    misshapen_deflation: tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    crow, col, values = laplacian_csr
    what, deflation = misshapen_deflation
    with pytest.raises(ValueError, match=what):
        _rust.pcg(
            (crow, col, values, 4, 4),
            np.ones(4),
            None,
            None,
            (2.0, 1e-12, 0.0, 10),
            None,
            deflation,
            1,
        )
