"""Exact-eigenvector ceiling: dense ``eigh`` at small ``n``, ``torch.lobpcg`` beyond."""

from __future__ import annotations

import pytest
import torch
from benchmarks.cases import lap2d_case
from benchmarks.studies.eigen_ceiling.run import LOBPCG_TOLERANCE, climb, exact_eigenvector_basis

LOBPCG_SUBSPACE_TOLERANCE = 1e-6
"""LOBPCG stops at a residual tolerance, so its subspace matches eigh to about that."""

EIGH_RESIDUAL_BOUND = 1e-12
"""Dense ``eigh`` is backward stable: its relative residual is a small multiple of eps."""

ROUNDING_SLACK = 1e-6
"""Relative slack above ``LOBPCG_TOLERANCE`` for rounding.

LOBPCG stops on its own residual and the row recomputes that residual after it returns, so the
recomputed value can sit an ulp-level amount above the tolerance LOBPCG stopped on."""

UNCONVERGED_ITERATIONS = 1
"""One LOBPCG step cannot reach ``LOBPCG_TOLERANCE`` from a random block."""


def _projector(basis: torch.Tensor) -> torch.Tensor:
    return basis @ basis.T


def test_lobpcg_spans_the_dense_eigenvectors(
    ceiling_matrix: torch.Tensor, eigenvector_count: int
) -> None:
    """Past the dense limit, LOBPCG finds the subspace dense ``eigh`` gives."""
    dense = exact_eigenvector_basis(ceiling_matrix, eigenvector_count)
    iterative = exact_eigenvector_basis(ceiling_matrix, eigenvector_count, dense_limit=0)
    _, eigenvectors = torch.linalg.eigh(ceiling_matrix.to_dense())
    torch.testing.assert_close(_projector(dense), _projector(eigenvectors[:, :eigenvector_count]))
    torch.testing.assert_close(
        _projector(iterative),
        _projector(dense),
        rtol=0.0,
        atol=LOBPCG_SUBSPACE_TOLERANCE,
    )


def test_climb_records_the_largest_size_within_budget(
    ceiling_sizes: tuple[int, ...], eigenvector_count: int
) -> None:
    """A generous budget reaches every size; a zero budget reaches none."""
    reached = climb(ceiling_sizes, lap2d_case, eigenvector_count, budget_seconds=600.0)
    assert reached.largest_n == lap2d_case(ceiling_sizes[-1]).n
    assert [row.n for row in reached.rows] == [lap2d_case(n).n for n in ceiling_sizes]

    stopped = climb(ceiling_sizes, lap2d_case, eigenvector_count, budget_seconds=0.0)
    assert stopped.largest_n is None
    assert len(stopped.rows) == 1


def test_lobpcg_row_reports_its_relative_residual(
    ceiling_sizes: tuple[int, ...], eigenvector_count: int
) -> None:
    """The LOBPCG row carries the relative residual ``torch.lobpcg`` stops on, within tol."""
    report = climb(
        ceiling_sizes[-1:], lap2d_case, eigenvector_count, budget_seconds=600.0, dense_limit=0
    )
    (row,) = report.rows
    assert row.method == "lobpcg"
    assert row.residual <= LOBPCG_TOLERANCE * (1 + ROUNDING_SLACK)


def test_eigh_row_reports_a_rounding_level_residual(
    ceiling_sizes: tuple[int, ...], eigenvector_count: int
) -> None:
    """The dense route's relative residual is at rounding level."""
    report = climb(ceiling_sizes[-1:], lap2d_case, eigenvector_count, budget_seconds=600.0)
    (row,) = report.rows
    assert row.method == "eigh"
    assert row.residual <= EIGH_RESIDUAL_BOUND


def test_unconverged_lobpcg_raises(ceiling_matrix: torch.Tensor, eigenvector_count: int) -> None:
    """Hitting the iteration cap above tolerance raises instead of returning a loose basis."""
    with pytest.raises(RuntimeError, match="relative residual"):
        exact_eigenvector_basis(
            ceiling_matrix,
            eigenvector_count,
            dense_limit=0,
            max_iterations=UNCONVERGED_ITERATIONS,
        )
