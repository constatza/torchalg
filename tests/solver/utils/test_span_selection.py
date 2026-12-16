"""Tests for ``torchalg.utils.span_selection.select_ritz`` and its pairing with ``span_of``."""

from __future__ import annotations

import pytest
import torch

from torchalg.utils.pod_basis import FixedRank, RouteFloor, TrialRoute, span_of
from torchalg.utils.span_selection import Euclidean, select_ritz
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
