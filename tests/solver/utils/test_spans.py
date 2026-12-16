"""Tests for the validated span types of ``torchalg.utils.spans``."""

from __future__ import annotations

from dataclasses import fields

import pytest
import torch

from torchalg.utils.grad_mode import AutogradUnsupported
from torchalg.utils.spans import CoarseBasis, Snapshots, TrialSpan


class TestSnapshots:
    """``Snapshots`` validates its rows once."""

    def test_accepts_finite_nonzero_rows(self, poisson_snapshots: torch.Tensor) -> None:
        """A finite nonzero strided matrix is held as is."""
        assert Snapshots(poisson_snapshots).rows is poisson_snapshots

    def test_refuses_invalid_rows(self, invalid_snapshot_rows: torch.Tensor) -> None:
        """Non-2-D, empty, non-finite, all-zero and sparse rows raise ``ValueError``."""
        with pytest.raises(ValueError, match="snapshots"):
            Snapshots(invalid_snapshot_rows)

    def test_refuses_autograd(self, grad_snapshot_rows: torch.Tensor) -> None:
        """Rows that require grad are refused at the boundary."""
        with pytest.raises(AutogradUnsupported):
            Snapshots(grad_snapshot_rows)

    def test_scaled_multiplies_each_row(
        self, poisson_snapshots: torch.Tensor, snapshot_row_scales: torch.Tensor
    ) -> None:
        """``scaled`` returns new snapshots with row ``k`` times ``row_scales[k]``."""
        scaled = Snapshots(poisson_snapshots).scaled(snapshot_row_scales)
        torch.testing.assert_close(
            scaled.rows, poisson_snapshots * snapshot_row_scales.unsqueeze(-1)
        )

    def test_scaled_casts_the_scales_to_the_rows_dtype(
        self, poisson_snapshots: torch.Tensor, float32_row_scales: torch.Tensor
    ) -> None:
        """Float32 scales do not downcast float64 rows."""
        assert Snapshots(poisson_snapshots).scaled(float32_row_scales).rows.dtype == torch.float64

    def test_scaled_revalidates(
        self, poisson_snapshots: torch.Tensor, invalid_row_scales: torch.Tensor
    ) -> None:
        """A wrong length, all-zero or NaN scale raises ``ValueError`` instead of broadcasting."""
        with pytest.raises(ValueError, match=r"row_scales|snapshots"):
            Snapshots(poisson_snapshots).scaled(invalid_row_scales)


class TestTrialSpan:
    """``TrialSpan`` holds a full-column-rank basis and nothing else."""

    def test_holds_only_the_basis(self, skewed_full_span_basis: torch.Tensor) -> None:
        """The Gram factor depends on the Ritz metric, so the span carries none."""
        span = TrialSpan(skewed_full_span_basis)
        assert span.basis is skewed_full_span_basis
        assert [field.name for field in fields(TrialSpan)] == ["basis"]

    def test_names_dependent_columns(self, dependent_columns: torch.Tensor) -> None:
        """A repeated column makes ``Q^T Q`` singular; the message says which one."""
        with pytest.raises(ValueError, match=r"dependent columns: column 4"):
            TrialSpan(dependent_columns)

    def test_refuses_nonfinite_basis(self, nonfinite_basis: torch.Tensor) -> None:
        """A NaN or Inf entry is refused."""
        with pytest.raises(ValueError, match="basis"):
            TrialSpan(nonfinite_basis)

    def test_refuses_invalid_layout(self, invalid_basis_layout: torch.Tensor) -> None:
        """Non-2-D, empty and sparse bases are refused."""
        with pytest.raises(ValueError, match="basis"):
            TrialSpan(invalid_basis_layout)

    def test_refuses_integer_basis(self, integer_matrix: torch.Tensor) -> None:
        """A non-floating basis is refused before the Cholesky."""
        with pytest.raises(ValueError, match="floating"):
            TrialSpan(integer_matrix)

    def test_refuses_autograd(self, grad_basis: torch.Tensor) -> None:
        """A basis that requires grad is refused."""
        with pytest.raises(AutogradUnsupported):
            TrialSpan(grad_basis)


class TestCoarseBasis:
    """``CoarseBasis`` is a finite strided ``(n, r)`` matrix with ``1 <= r <= n``."""

    def test_accepts_orthonormal_columns(self, orthonormal_columns: torch.Tensor) -> None:
        """A tall finite matrix is held as is."""
        assert CoarseBasis(orthonormal_columns).basis is orthonormal_columns

    def test_refuses_more_columns_than_dofs(self, wide_basis: torch.Tensor) -> None:
        """``r > n`` is refused."""
        with pytest.raises(ValueError, match=r"r <= n"):
            CoarseBasis(wide_basis)

    def test_refuses_nonfinite_basis(self, nonfinite_basis: torch.Tensor) -> None:
        """A NaN or Inf entry is refused."""
        with pytest.raises(ValueError, match="finite"):
            CoarseBasis(nonfinite_basis)

    def test_refuses_invalid_layout(self, invalid_basis_layout: torch.Tensor) -> None:
        """Non-2-D, empty and sparse bases are refused."""
        with pytest.raises(ValueError, match="coarse basis"):
            CoarseBasis(invalid_basis_layout)

    def test_refuses_autograd(self, grad_basis: torch.Tensor) -> None:
        """A basis that requires grad is refused at construction."""
        with pytest.raises(AutogradUnsupported):
            CoarseBasis(grad_basis)
