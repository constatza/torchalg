"""Tests for ``torchalg.utils.span_selection.select_ritz`` and its pairing with ``span_of``."""

from __future__ import annotations

import pytest
import torch

from torchalg.preconditioners.base import Preconditioner, PreconditionerNotReadyError
from torchalg.utils.grad_mode import AutogradUnsupported
from torchalg.utils.pod_basis import FixedRank, RouteFloor, TrialRoute, span_of
from torchalg.utils.span_selection import Diagonal, Euclidean, Preconditioned, select_ritz
from torchalg.utils.spans import Snapshots, TrialSpan

RANK = FixedRank(3)
TRIAL_WIDTH = 5
SPAN_ATOL = 1e-8
"""Projector difference allowed between two computations of the same span."""
DIAGONAL_RTOL = 1e-10
"""Off-diagonal size of ``Z^T A Z`` relative to its largest entry. At the Gram floor the
measured ratio is 9e-16 (rounding in ``eigh`` of a ``C`` of norm 8)."""
FLOOR_ORTHONORMAL_ATOL = 1e-12
"""Entry bound of ``Z^T Z - I`` at the Gram floor. ``Z = Q R^-1 V`` with ``V`` orthonormal, so
``Z^T Z - I`` is rounding in ``R^-T (Q^T Q) R^-1``, about ``eps * cond(Q^T Q)``; the trial
columns deviate from orthonormal by about ``2e-3`` at the floor, so ``cond ~ 1`` and the
measured error is 2.6e-15. ``1e-12`` keeps a margin of 400."""
METRIC_NORMALISATION_ATOL = 1e-10
"""Entry bound of ``Z^T G Z - I`` (``G`` the metric) for a full span of ``variable_poisson_1d``,
whose condition number is about 1e3; the reduction loses about ``eps * cond``."""
DISTINCT_SPAN_GAP = 1e-2
"""Projector gap that proves two metrics select different spans (rounding is about 1e-14)."""


def _projector(basis: torch.Tensor) -> torch.Tensor:
    """Orthogonal projector onto the column span of ``basis``."""
    q, _ = torch.linalg.qr(basis)
    return q @ q.mT


def _assert_same_span(first: torch.Tensor, second: torch.Tensor) -> None:
    gap = _projector(first) - _projector(second)
    assert torch.linalg.matrix_norm(gap, ord=2) <= SPAN_ATOL


class TestAgainstDenseRitzOracle:
    """``span_of`` plus ``select_ritz`` spans the Ritz space of a dense QR and ``eigh``."""

    @pytest.mark.parametrize("route", [TrialRoute.SVD, TrialRoute.GRAM])
    def test_matches_dense_oracle_span(
        self,
        poisson_snapshots: torch.Tensor,
        pod_poisson_1d: torch.Tensor,
        poisson_ritz_oracle: torch.Tensor,
        route: TrialRoute,
    ) -> None:
        """Span equality by projector difference, not column equality."""
        span = span_of(Snapshots(poisson_snapshots), route, RouteFloor())
        selected = select_ritz(span, pod_poisson_1d, RANK, Euclidean())
        assert selected.basis.shape == poisson_ritz_oracle.shape
        _assert_same_span(selected.basis, poisson_ritz_oracle)


class TestGeneralisedForm:
    """The Gram factor makes the reduction exact for a non-orthonormal trial basis."""

    def test_ritz_vectors_diagonalise_the_matrix(
        self, skewed_full_span_basis: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """``Z^T A Z`` is diagonal and ``Z^T Z = I`` although the columns of ``Q`` are skewed."""
        span = TrialSpan(skewed_full_span_basis)
        z = select_ritz(span, pod_poisson_1d, FixedRank(5), Euclidean()).basis
        projected = z.mT @ pod_poisson_1d @ z
        off_diagonal = projected - torch.diag(projected.diagonal())
        assert off_diagonal.abs().max() <= DIAGONAL_RTOL * projected.abs().max()
        torch.testing.assert_close(z.mT @ z, torch.eye(5, dtype=z.dtype), atol=1e-10, rtol=0.0)

    def test_full_span_recovers_the_smallest_eigenvectors(
        self,
        skewed_full_span_basis: torch.Tensor,
        pod_poisson_1d: torch.Tensor,
        lowest_eigenvectors: torch.Tensor,
    ) -> None:
        """Dense oracle: a full trial space gives the ``rank`` smallest eigenvectors of ``A``."""
        span = TrialSpan(skewed_full_span_basis)
        z = select_ritz(span, pod_poisson_1d, RANK, Euclidean()).basis
        _assert_same_span(z, lowest_eigenvectors)

    def test_gram_route_span(
        self, spanning_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """``TrialRoute.GRAM`` of full-rank snapshots also gives the exact eigenspace."""
        span = span_of(Snapshots(spanning_snapshots), TrialRoute.GRAM, RouteFloor())
        z = select_ritz(span, pod_poisson_1d, RANK, Euclidean()).basis
        _, vectors = torch.linalg.eigh(pod_poisson_1d)
        _assert_same_span(z, vectors[:, : RANK.count])


class TestRefusals:
    """Invalid requests raise ``ValueError``."""

    def test_rank_above_trial_dimension(
        self, orthonormal_columns: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """The trial dimension is 5; a rank of 6 is refused (``FixedRank`` refuses below 1)."""
        with pytest.raises(ValueError, match="rank"):
            select_ritz(
                TrialSpan(orthonormal_columns),
                pod_poisson_1d,
                FixedRank(TRIAL_WIDTH + 1),
                Euclidean(),
            )

    def test_wrong_matrix_shape(
        self, orthonormal_columns: torch.Tensor, spanning_snapshots: torch.Tensor
    ) -> None:
        """A 25x20 matrix against 20 dofs is refused."""
        with pytest.raises(ValueError, match="matrix must have shape"):
            select_ritz(
                TrialSpan(orthonormal_columns), spanning_snapshots, FixedRank(2), Euclidean()
            )

    def test_asymmetric_matrix(
        self, orthonormal_columns: torch.Tensor, asymmetric_weight: torch.Tensor
    ) -> None:
        """A matrix with one broken off-diagonal entry is not symmetric on the span."""
        with pytest.raises(ValueError, match="symmetric"):
            select_ritz(
                TrialSpan(orthonormal_columns), asymmetric_weight, FixedRank(2), Euclidean()
            )


class TestAtTheGramFloor:
    """The Gram trial columns are not orthonormal at the floor; ``select_ritz`` absorbs that."""

    def test_ritz_vectors_are_orthonormal_and_diagonalise_the_matrix(
        self, graded_gaussian_snapshots: torch.Tensor, laplacian_2d: torch.Tensor
    ) -> None:
        """``Z^T Z = I`` and ``Z^T A Z`` diagonal for the full Ritz basis of a floor-cut GRAM span."""
        span = span_of(Snapshots(graded_gaussian_snapshots), TrialRoute.GRAM, RouteFloor())
        trial = span.basis
        gram_deviation = torch.linalg.matrix_norm(
            trial.mT @ trial - torch.eye(trial.shape[1], dtype=trial.dtype), ord=2
        )
        assert gram_deviation > FLOOR_ORTHONORMAL_ATOL  # the trial columns are skewed

        z = select_ritz(span, laplacian_2d, FixedRank(trial.shape[1]), Euclidean()).basis

        identity = torch.eye(z.shape[1], dtype=z.dtype)
        torch.testing.assert_close(z.mT @ z, identity, atol=FLOOR_ORTHONORMAL_ATOL, rtol=0.0)
        projected = z.mT @ laplacian_2d @ z
        off_diagonal = projected - torch.diag(projected.diagonal())
        assert off_diagonal.abs().max() <= DIAGONAL_RTOL * projected.abs().max()


class TestDiagonalMetric:
    """``Diagonal(d)`` solves ``Q^T A Q y = mu Q^T D Q y``: the low modes of ``D^-1 A``."""

    def test_full_span_recovers_the_smallest_eigenvectors_of_d_inverse_a(
        self,
        skewed_full_span_basis: torch.Tensor,
        variable_poisson_1d: torch.Tensor,
        jacobi_metric_diagonal: torch.Tensor,
        diagonal_ritz_oracle: torch.Tensor,
    ) -> None:
        """Dense oracle: a full trial space gives the smallest eigenvectors of ``D^-1 A``."""
        span = TrialSpan(skewed_full_span_basis)
        z = select_ritz(span, variable_poisson_1d, RANK, Diagonal(jacobi_metric_diagonal)).basis
        _assert_same_span(z, diagonal_ritz_oracle)

    def test_differs_from_the_euclidean_selection(
        self,
        skewed_full_span_basis: torch.Tensor,
        variable_poisson_1d: torch.Tensor,
        jacobi_metric_diagonal: torch.Tensor,
    ) -> None:
        """The oracle is not vacuous: on a varying diagonal the D-Ritz span is not A's."""
        span = TrialSpan(skewed_full_span_basis)
        d_ritz = select_ritz(span, variable_poisson_1d, RANK, Diagonal(jacobi_metric_diagonal))
        plain = select_ritz(span, variable_poisson_1d, RANK, Euclidean())
        gap = _projector(d_ritz.basis) - _projector(plain.basis)
        assert torch.linalg.matrix_norm(gap, ord=2) > DISTINCT_SPAN_GAP

    def test_ritz_vectors_are_d_orthonormal(
        self,
        skewed_full_span_basis: torch.Tensor,
        variable_poisson_1d: torch.Tensor,
        jacobi_metric_diagonal: torch.Tensor,
    ) -> None:
        """``Z^T D Z = I`` and ``Z^T A Z`` diagonal."""
        span = TrialSpan(skewed_full_span_basis)
        rank = FixedRank(5)
        z = select_ritz(span, variable_poisson_1d, rank, Diagonal(jacobi_metric_diagonal)).basis
        identity = torch.eye(rank.count, dtype=z.dtype)
        metric_gram = z.mT @ (jacobi_metric_diagonal.unsqueeze(-1) * z)
        torch.testing.assert_close(metric_gram, identity, atol=METRIC_NORMALISATION_ATOL, rtol=0.0)
        projected = z.mT @ variable_poisson_1d @ z
        off_diagonal = projected - torch.diag(projected.diagonal())
        assert off_diagonal.abs().max() <= DIAGONAL_RTOL * projected.abs().max()

    def test_refuses_an_invalid_entry(self, invalid_metric_diagonal: torch.Tensor) -> None:
        """Zero, negative, NaN and Inf entries are refused at construction."""
        with pytest.raises(ValueError, match="positive"):
            Diagonal(invalid_metric_diagonal)

    def test_refuses_an_invalid_layout(self, invalid_metric_diagonal_layout: torch.Tensor) -> None:
        """A 2-D, empty, integer or sparse diagonal is refused at construction."""
        with pytest.raises(ValueError, match="diagonal"):
            Diagonal(invalid_metric_diagonal_layout)

    def test_refuses_a_tracked_diagonal(self, grad_metric_diagonal: torch.Tensor) -> None:
        """A diagonal tracked by autograd is refused at construction."""
        with pytest.raises(AutogradUnsupported):
            Diagonal(grad_metric_diagonal)

    def test_refuses_a_diagonal_that_underflows_in_the_span_dtype(
        self,
        float32_orthonormal_columns: torch.Tensor,
        variable_poisson_1d: torch.Tensor,
        float32_underflowing_diagonal: torch.Tensor,
    ) -> None:
        """``1e-50`` is positive in float64 but 0 in a float32 span: refused after the cast."""
        with pytest.raises(ValueError, match="span's dtype"):
            select_ritz(
                TrialSpan(float32_orthonormal_columns),
                variable_poisson_1d,
                FixedRank(2),
                Diagonal(float32_underflowing_diagonal),
            )

    def test_refuses_a_length_mismatch(
        self,
        orthonormal_columns: torch.Tensor,
        variable_poisson_1d: torch.Tensor,
        short_metric_diagonal: torch.Tensor,
    ) -> None:
        """A 19-entry diagonal against 20 dofs is refused."""
        with pytest.raises(ValueError, match="diagonal"):
            select_ritz(
                TrialSpan(orthonormal_columns),
                variable_poisson_1d,
                FixedRank(2),
                Diagonal(short_metric_diagonal),
            )


class TestPreconditionedMetric:
    """``Preconditioned(M)`` solves ``(AQ)^T M (AQ) y = mu Q^T A Q y``: the low modes of ``MA``."""

    def test_full_span_recovers_the_smallest_eigenvectors_of_m_a(
        self,
        skewed_full_span_basis: torch.Tensor,
        variable_poisson_1d: torch.Tensor,
        dense_spd_preconditioner: Preconditioner,
        preconditioned_ritz_oracle: torch.Tensor,
    ) -> None:
        """Dense oracle: a full trial space gives the smallest eigenvectors of ``M A``."""
        span = TrialSpan(skewed_full_span_basis)
        metric = Preconditioned(dense_spd_preconditioner)
        z = select_ritz(span, variable_poisson_1d, RANK, metric).basis
        _assert_same_span(z, preconditioned_ritz_oracle)

    def test_differs_from_the_euclidean_and_diagonal_selections(
        self,
        skewed_full_span_basis: torch.Tensor,
        variable_poisson_1d: torch.Tensor,
        jacobi_metric_diagonal: torch.Tensor,
        dense_spd_preconditioner: Preconditioner,
    ) -> None:
        """The oracle is not vacuous: the ``M A`` span is neither ``A``'s nor ``D^-1 A``'s."""
        span = TrialSpan(skewed_full_span_basis)
        m_ritz = select_ritz(
            span, variable_poisson_1d, RANK, Preconditioned(dense_spd_preconditioner)
        )
        for other in (Euclidean(), Diagonal(jacobi_metric_diagonal)):
            selected = select_ritz(span, variable_poisson_1d, RANK, other)
            gap = _projector(m_ritz.basis) - _projector(selected.basis)
            assert torch.linalg.matrix_norm(gap, ord=2) > DISTINCT_SPAN_GAP

    def test_ritz_vectors_are_a_orthonormal(
        self,
        skewed_full_span_basis: torch.Tensor,
        variable_poisson_1d: torch.Tensor,
        dense_spd_preconditioner: Preconditioner,
        dense_spd_preconditioner_matrix: torch.Tensor,
    ) -> None:
        """``Z^T A Z = I`` and ``(AZ)^T M (AZ)`` diagonal."""
        span = TrialSpan(skewed_full_span_basis)
        rank = FixedRank(5)
        z = select_ritz(
            span, variable_poisson_1d, rank, Preconditioned(dense_spd_preconditioner)
        ).basis
        identity = torch.eye(rank.count, dtype=z.dtype)
        energy_gram = z.mT @ variable_poisson_1d @ z
        torch.testing.assert_close(energy_gram, identity, atol=METRIC_NORMALISATION_ATOL, rtol=0.0)
        image = variable_poisson_1d @ z
        projected = image.mT @ dense_spd_preconditioner_matrix @ image
        off_diagonal = projected - torch.diag(projected.diagonal())
        assert off_diagonal.abs().max() <= DIAGONAL_RTOL * projected.abs().max()

    def test_jacobi_preconditioner_matches_its_dense_pencil(
        self,
        orthonormal_columns: torch.Tensor,
        variable_poisson_1d: torch.Tensor,
        jacobi_preconditioner: Preconditioner,
    ) -> None:
        """On a partial span, ``M = D^-1`` gives the Ritz space of the dense pencil
        ``(AQ)^T D^-1 (AQ) y = mu Q^T A Q y``, reduced here through ``Q^T A Q = L L^T``.

        Pins that ``Preconditioned`` applies ``M`` to the block ``A Q``, not to ``Q``.
        """
        span = TrialSpan(orthonormal_columns)
        z = select_ritz(span, variable_poisson_1d, RANK, Preconditioned(jacobi_preconditioner))
        image = variable_poisson_1d @ orthonormal_columns
        stiffness = image.mT @ (image / variable_poisson_1d.diagonal().unsqueeze(-1))
        energy = orthonormal_columns.mT @ variable_poisson_1d @ orthonormal_columns
        energy_root = torch.linalg.cholesky(energy)
        reduced = torch.linalg.solve_triangular(
            energy_root,
            torch.linalg.solve_triangular(energy_root, stiffness, upper=False).mT,
            upper=False,
        )
        _, vectors = torch.linalg.eigh(reduced)
        coefficients = torch.linalg.solve_triangular(
            energy_root.mT, vectors[:, : RANK.count], upper=True
        )
        _assert_same_span(z.basis, orthonormal_columns @ coefficients)

    def test_accepts_a_symmetric_vcycle_on_a_partial_span(
        self,
        graded_gaussian_snapshots: torch.Tensor,
        laplacian_2d: torch.Tensor,
        laplacian_2d_vcycle: Preconditioner,
    ) -> None:
        """An SA V-cycle with symmetric smoothing passes the symmetry check; ``Z^T A Z = I``."""
        span = span_of(Snapshots(graded_gaussian_snapshots), TrialRoute.SVD, RouteFloor())
        z = select_ritz(span, laplacian_2d, RANK, Preconditioned(laplacian_2d_vcycle)).basis
        identity = torch.eye(RANK.count, dtype=z.dtype)
        energy_gram = z.mT @ laplacian_2d @ z
        torch.testing.assert_close(energy_gram, identity, atol=METRIC_NORMALISATION_ATOL, rtol=0.0)

    def test_refuses_a_preconditioner_that_is_not_set_up(
        self, unready_preconditioner: Preconditioner
    ) -> None:
        """``M`` must be set up when the metric is built."""
        with pytest.raises(PreconditionerNotReadyError):
            Preconditioned(unready_preconditioner)

    def test_refuses_a_nonlinear_preconditioner(
        self, nonlinear_preconditioner: Preconditioner
    ) -> None:
        """A preconditioner that requires flexible CG is no fixed matrix ``M``."""
        with pytest.raises(ValueError, match="flexible"):
            Preconditioned(nonlinear_preconditioner)

    def test_refuses_an_asymmetric_preconditioner(
        self,
        orthonormal_columns: torch.Tensor,
        variable_poisson_1d: torch.Tensor,
        asymmetric_preconditioner: Preconditioner,
    ) -> None:
        """A linear ``M`` with a skew part is not symmetric on ``A Q``."""
        with pytest.raises(ValueError, match="preconditioner must be symmetric"):
            select_ritz(
                TrialSpan(orthonormal_columns),
                variable_poisson_1d,
                FixedRank(2),
                Preconditioned(asymmetric_preconditioner),
            )

    def test_refuses_an_asymmetric_matrix(
        self,
        orthonormal_columns: torch.Tensor,
        asymmetric_weight: torch.Tensor,
        dense_spd_preconditioner: Preconditioner,
    ) -> None:
        """``G = Q^T A Q`` must be symmetric: the matrix check still runs under this metric."""
        with pytest.raises(ValueError, match="matrix must be symmetric"):
            select_ritz(
                TrialSpan(orthonormal_columns),
                asymmetric_weight,
                FixedRank(2),
                Preconditioned(dense_spd_preconditioner),
            )

    def test_refuses_a_preconditioner_of_another_dtype(
        self,
        float32_orthonormal_columns: torch.Tensor,
        variable_poisson_1d: torch.Tensor,
        jacobi_preconditioner: Preconditioner,
    ) -> None:
        """A float64 Jacobi ``M`` on a float32 span would promote ``M A Q``; it is refused."""
        with pytest.raises(ValueError, match="preconditioner output"):
            select_ritz(
                TrialSpan(float32_orthonormal_columns),
                variable_poisson_1d,
                FixedRank(2),
                Preconditioned(jacobi_preconditioner),
            )

    def test_refuses_a_matrix_singular_on_the_span(
        self,
        constant_column: torch.Tensor,
        neumann_laplacian_1d: torch.Tensor,
        dense_spd_preconditioner: Preconditioner,
    ) -> None:
        """``G = Q^T A Q = 0`` on the Neumann null space: no Cholesky factor exists."""
        with pytest.raises(ValueError, match="positive definite"):
            select_ritz(
                TrialSpan(constant_column),
                neumann_laplacian_1d,
                FixedRank(1),
                Preconditioned(dense_spd_preconditioner),
            )
