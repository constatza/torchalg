"""Tests for ``torchalg.utils.pod_basis.compute_pod_basis``.

Promoted alongside the source module out of
``tests/solver/preconditioners/implementations/test_pod.py`` because
``compute_pod_basis`` is a dependency-free leaf that
never touches the fine-grid matrix, so its tests live here, mirroring
``tests/solver/utils/test_spectral.py``'s convention for the other promoted
leaf (``torchalg.utils.spectral``), rather than under the preconditioners
test tree.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import pytest
import torch

from torchalg.utils.pod_basis import _svd_basis, compute_pod_basis, compute_ritz_basis

if TYPE_CHECKING:
    from collections.abc import Callable


class TestComputePodBasis:
    def test_output_shape(self, poisson_snapshots: torch.Tensor) -> None:
        """Basis shape must be (n_dofs, rank)."""
        basis = compute_pod_basis(poisson_snapshots, rank=10)
        assert basis.shape == (20, 10)

    def test_basis_is_contiguous_and_owns_only_its_modes(
        self, poisson_snapshots: torch.Tensor
    ) -> None:
        """The basis is a compact (n_dofs, rank) array, not a view into the SVD factor.

        Prolongation and restriction multiply by it every cycle; a transposed view
        measured 1.4-3x slower there and keeps the whole ``(m, n_dofs)`` factor alive.
        """
        basis = compute_pod_basis(poisson_snapshots, rank=5)

        assert basis.is_contiguous()
        assert basis.untyped_storage().nbytes() == basis.numel() * basis.element_size()

    def test_columns_orthonormal(self, pod_basis: torch.Tensor) -> None:
        """Phi_r^T Phi_r must equal the identity (snapshot-method POD property)."""
        gram = pod_basis.T @ pod_basis
        torch.testing.assert_close(gram, torch.eye(10, dtype=pod_basis.dtype), atol=1e-8, rtol=0.0)

    def test_rank_exceeds_samples_raises(self, poisson_snapshots: torch.Tensor) -> None:
        """rank > n_samples must raise ValueError."""
        with pytest.raises(ValueError, match="rank"):
            compute_pod_basis(poisson_snapshots, rank=poisson_snapshots.shape[0] + 1)

    def test_dtype_preserved_float32(self, poisson_snapshots: torch.Tensor) -> None:
        """float32 input must produce a float32 basis (no silent upcast)."""
        basis = compute_pod_basis(poisson_snapshots.to(torch.float32), rank=10)
        assert basis.dtype == torch.float32

    def test_dtype_preserved_float64(self, poisson_snapshots: torch.Tensor) -> None:
        """float64 input must produce a float64 basis (no silent downcast)."""
        basis = compute_pod_basis(poisson_snapshots.to(torch.float64), rank=10)
        assert basis.dtype == torch.float64

    def test_explicit_dtype_override(self, poisson_snapshots: torch.Tensor) -> None:
        """An explicit dtype argument must override the input tensor's dtype."""
        basis = compute_pod_basis(poisson_snapshots.to(torch.float64), rank=10, dtype=torch.float32)
        assert basis.dtype == torch.float32

    def test_energy_threshold_selects_fewer_modes_than_full_rank(
        self, poisson_snapshots: torch.Tensor
    ) -> None:
        """A energy threshold < 1.0 must retain strictly fewer modes than the full rank."""
        basis = compute_pod_basis(poisson_snapshots, rank=0.999)
        assert 0 < basis.shape[1] < poisson_snapshots.shape[0]

    def test_energy_threshold_one_retains_full_rank(self, poisson_snapshots: torch.Tensor) -> None:
        """rank=1.0 (100% energy) must retain min(n_samples, n_dofs) modes."""
        basis = compute_pod_basis(poisson_snapshots, rank=1.0)
        assert basis.shape[1] == min(poisson_snapshots.shape)

    def test_energy_threshold_one_ignores_rounded_away_tail(
        self, rounding_tail_snapshots: torch.Tensor
    ) -> None:
        """rank=1.0 stops where the cumulative energy stops growing, whatever ``sum()`` rounds to.

        Normalizing by ``sum()`` instead of the last cumulative entry left every ratio
        an ulp below ``1.0``, so the count jumped to ``max_rank``. Whether that happened
        depended on BLAS summation order, so the Gram and SVD routes disagreed per platform.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            basis = compute_pod_basis(rounding_tail_snapshots, rank=1.0)
        assert basis.shape[1] == 1

    def test_energy_threshold_out_of_range_raises(self, poisson_snapshots: torch.Tensor) -> None:
        """An energy threshold outside (0, 1] must raise ValueError."""
        with pytest.raises(ValueError, match="energy threshold"):
            compute_pod_basis(poisson_snapshots, rank=1.5)

    def test_row_scales_none_matches_unweighted_basis(
        self, poisson_snapshots: torch.Tensor
    ) -> None:
        """``row_scales=None`` must reproduce today's exact unweighted basis."""
        weighted = compute_pod_basis(poisson_snapshots, rank=10, row_scales=None)
        unweighted = compute_pod_basis(poisson_snapshots, rank=10)
        torch.testing.assert_close(weighted, unweighted)

    def test_uniform_row_scales_leave_basis_unchanged(
        self, poisson_snapshots: torch.Tensor
    ) -> None:
        """A constant row scale rescales the covariance uniformly - same basis, up to sign."""
        uniform = torch.full((poisson_snapshots.shape[0],), 3.0, dtype=poisson_snapshots.dtype)
        weighted = compute_pod_basis(poisson_snapshots, rank=10, row_scales=uniform)
        unweighted = compute_pod_basis(poisson_snapshots, rank=10)
        torch.testing.assert_close(weighted.abs(), unweighted.abs(), atol=1e-6, rtol=1e-6)

    def test_row_scales_still_orthonormal(
        self, poisson_snapshots: torch.Tensor, snapshot_row_scales: torch.Tensor
    ) -> None:
        """Weighted-covariance POD must still return an orthonormal basis."""
        basis = compute_pod_basis(poisson_snapshots, rank=10, row_scales=snapshot_row_scales)
        gram = basis.T @ basis
        torch.testing.assert_close(gram, torch.eye(10, dtype=basis.dtype), atol=1e-6, rtol=0.0)

    def test_row_scales_reweight_the_svd(
        self, poisson_snapshots: torch.Tensor, single_dominant_row_scales: torch.Tensor
    ) -> None:
        """Concentrating weight on one snapshot must align the leading mode with it.

        Directly exercises the write-up's central claim: row scaling changes
        *which* directions the SVD favors (unlike normalizing a snapshot's own
        magnitude, which does not preferentially amplify any component).
        """
        basis = compute_pod_basis(poisson_snapshots, rank=1, row_scales=single_dominant_row_scales)
        dominant_direction = poisson_snapshots[0] / poisson_snapshots[0].norm()
        cosine = (basis[:, 0] @ dominant_direction).abs()
        assert cosine > 0.999

    def test_row_scales_shape_mismatch_raises(self, poisson_snapshots: torch.Tensor) -> None:
        """``row_scales`` with the wrong length must raise ValueError, not broadcast silently."""
        wrong_length = torch.ones(poisson_snapshots.shape[0] + 1, dtype=poisson_snapshots.dtype)
        with pytest.raises(ValueError, match="row_scales"):
            compute_pod_basis(poisson_snapshots, rank=10, row_scales=wrong_length)


def _svd_reference(
    snapshots: torch.Tensor, rank: float, svd: Callable[..., tuple[torch.Tensor, ...]] | None = None
) -> torch.Tensor:
    """The thin-SVD basis the Gram route must reproduce: leading right singular vectors."""
    _, s, vh = (svd or torch.linalg.svd)(snapshots, full_matrices=False)
    if isinstance(rank, float):
        cumulative = torch.cumsum(s.square(), dim=0)
        cumulative = cumulative / cumulative[-1]
        rank = min(int((cumulative < rank).sum()) + 1, len(s))
    return vh[:rank].T.contiguous()


def _min_principal_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Smallest cosine of the principal angles between two orthonormal column spans."""
    return float(torch.linalg.svdvals(a.mT @ b).min())


SAME_SUBSPACE = 1.0 - 1e-12


def _gram_route_subspace_error_bound(spectrum: list[float], selected: int) -> float:
    """``eps / q`` with ``q = sigma_k^2 / sigma_1^2``: the Gram route's documented accuracy.

    Eigenvalues of ``G = S S^T`` are only accurate to ``eps * sigma_1^2``, so the deviation
    of the Gram basis from the SVD basis grows with the squared conditioning of the kept
    modes and varies with the BLAS kernel and thread count; a fixed bound is either loose
    for mild spectra or fails on another machine for steeper ones.
    """
    eps = torch.finfo(torch.float64).eps
    return eps * (spectrum[0] / spectrum[selected - 1]) ** 2


FALLBACK_WARNING = "falls back to the thin SVD"


class TestGramRoute:
    """The unweighted fit works in the smaller Gram matrix and falls back to the SVD."""

    @pytest.mark.parametrize("rank", [10, 0.999, 0.99999])
    def test_well_conditioned_matches_svd_without_calling_svd(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        forbid_svd: Callable[..., tuple[torch.Tensor, ...]],
        rank: float,
    ) -> None:
        """Mild decay: same subspace, same selected k, and no SVD is computed."""
        spectrum = [0.8**i for i in range(40)]
        snapshots = snapshots_with_spectrum(spectrum, 40)
        basis = compute_pod_basis(snapshots, rank)
        reference = _svd_reference(snapshots, rank, svd=forbid_svd)
        assert basis.shape == reference.shape
        bound = _gram_route_subspace_error_bound(spectrum, basis.shape[1])
        assert 1.0 - _min_principal_cosine(basis, reference) <= bound
        torch.testing.assert_close(
            basis.T @ basis, torch.eye(basis.shape[1], dtype=basis.dtype), atol=1e-10, rtol=0.0
        )

    @pytest.mark.parametrize("rank", [30, 40, 0.9999999999])
    def test_ill_conditioned_falls_back_to_svd(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        rank: float,
    ) -> None:
        """Modes past the Gram matrix's accuracy limit are taken from the SVD instead."""
        spectrum = [10.0 ** (-8 * i / 39) for i in range(40)]
        snapshots = snapshots_with_spectrum(spectrum, 40)
        with pytest.warns(RuntimeWarning, match=FALLBACK_WARNING):
            basis = compute_pod_basis(snapshots, rank)
        reference = _svd_reference(snapshots, rank)
        assert basis.shape == reference.shape
        assert _min_principal_cosine(basis, reference) >= SAME_SUBSPACE

    def test_ill_conditioned_energy_truncation_stays_on_gram_route(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        forbid_svd: Callable[..., tuple[torch.Tensor, ...]],
    ) -> None:
        """A large singular-value gap truncated above it is accurate: no fallback needed."""
        spectrum = [0.5**i for i in range(10)] + [1e-9] * 30
        snapshots = snapshots_with_spectrum(spectrum, 40)
        basis = compute_pod_basis(snapshots, 0.9999)
        assert basis.shape[1] <= 10

    @pytest.mark.parametrize("rank", [8, 12, 1.0])
    def test_rank_deficient_matches_svd(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        rank: float,
    ) -> None:
        """Exactly 8 nonzero modes: a count beyond 8 needs the SVD's null-space vectors."""
        snapshots = snapshots_with_spectrum([1.0 - 0.1 * i for i in range(8)], 20)
        basis = compute_pod_basis(snapshots, rank)
        reference = _svd_reference(snapshots, rank)
        assert basis.shape == reference.shape
        assert _min_principal_cosine(basis[:, :8], reference[:, :8]) >= SAME_SUBSPACE
        torch.testing.assert_close(
            basis.T @ basis, torch.eye(basis.shape[1], dtype=basis.dtype), atol=1e-10, rtol=0.0
        )

    @pytest.mark.parametrize("n_samples", [200, 300], ids=["N_eq_n", "N_gt_n"])
    @pytest.mark.parametrize("rank", [10, 0.999])
    def test_more_samples_than_dofs_matches_svd(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        forbid_svd: Callable[..., tuple[torch.Tensor, ...]],
        n_samples: int,
        rank: float,
    ) -> None:
        """``N >= n_dofs``: ``eigh(S^T S)`` gives the modes directly, with no SVD.

        Same subspace and the same retained singular values (``||S phi_i||``) as the
        thin SVD, to the Gram route's documented accuracy.
        """
        spectrum = [0.8**i for i in range(40)]
        snapshots = snapshots_with_spectrum(spectrum, n_samples)
        basis = compute_pod_basis(snapshots, rank)
        _, singular_values, _ = forbid_svd(snapshots, full_matrices=False)
        reference = _svd_reference(snapshots, rank, svd=forbid_svd)
        assert basis.shape == reference.shape
        bound = _gram_route_subspace_error_bound(spectrum, basis.shape[1])
        assert 1.0 - _min_principal_cosine(basis, reference) <= bound
        retained = torch.linalg.vector_norm(snapshots @ basis, dim=0)
        torch.testing.assert_close(
            retained, singular_values[: basis.shape[1]], atol=0.0, rtol=bound
        )
        torch.testing.assert_close(
            basis.T @ basis, torch.eye(basis.shape[1], dtype=basis.dtype), atol=1e-10, rtol=0.0
        )

    def test_ill_conditioned_more_samples_than_dofs_falls_back_and_warns(
        self, snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor]
    ) -> None:
        """``N > n_dofs`` uses the same accuracy guard: too-small modes take the SVD, loudly."""
        spectrum = [10.0 ** (-8 * i / 39) for i in range(40)]
        snapshots = snapshots_with_spectrum(spectrum, 300)
        with pytest.warns(RuntimeWarning, match=FALLBACK_WARNING):
            basis = compute_pod_basis(snapshots, 30)
        reference = _svd_reference(snapshots, 30)
        assert basis.shape == reference.shape
        assert _min_principal_cosine(basis, reference) >= SAME_SUBSPACE

    def test_float32_never_trusts_the_gram_matrix(
        self, snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor]
    ) -> None:
        """float32 can never pass the Gram guard, so the SVD runs directly, silently; dtype is kept."""
        snapshots = snapshots_with_spectrum([0.8**i for i in range(40)], 40).to(torch.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            basis = compute_pod_basis(snapshots, 10)
        assert basis.dtype == torch.float32
        reference = _svd_reference(snapshots, 10)
        assert _min_principal_cosine(basis, reference) >= 1.0 - 1e-5


class TestSvdBasisLayout:
    """Factoring ``S^T`` instead of ``S`` is the same SVD, only faster."""

    RESOLVED = 1e-10  # sigma_i / sigma_1 above which a direction counts as resolved

    @staticmethod
    def resolved_count(s: torch.Tensor) -> int:
        return int((s > TestSvdBasisLayout.RESOLVED * s[0]).sum())

    def test_matches_the_row_factorisation(self, layout_snapshots: torch.Tensor) -> None:
        _, s, vh = torch.linalg.svd(layout_snapshots, full_matrices=False)
        count = self.resolved_count(s)
        old = vh[:count].T.contiguous()
        new = _svd_basis(layout_snapshots, self.resolved_count)
        assert new.shape == old.shape
        assert new.is_contiguous()
        # A direction with sigma_k is fixed only to about eps * sigma_1 / sigma_k by either
        # factorisation, so a graded set needs that bound; 1e-12 holds for well-scaled modes.
        eps = torch.finfo(torch.float64).eps
        tolerance = max(1e-12, 10 * eps * float(s[0] / s[count - 1]))
        torch.testing.assert_close(_projector(new), _projector(old), rtol=0.0, atol=tolerance)


def _projector(basis: torch.Tensor) -> torch.Tensor:
    """The sign-free projector ``Phi Phi^T`` a basis defines."""
    return basis @ basis.T


class TestWeightedPodBasis:
    """``inner_product=W``: POD in the ``W``-norm, fitted in the snapshot subspace."""

    def test_identity_weight_reproduces_euclidean_basis(
        self, poisson_snapshots: torch.Tensor
    ) -> None:
        identity = torch.eye(poisson_snapshots.shape[1], dtype=poisson_snapshots.dtype)

        weighted = compute_pod_basis(poisson_snapshots, rank=5, inner_product=identity)

        torch.testing.assert_close(
            _projector(weighted), _projector(compute_pod_basis(poisson_snapshots, rank=5))
        )

    def test_modes_are_weight_orthonormal_and_contiguous(
        self,
        poisson_snapshots: torch.Tensor,
        energy_weight: torch.Tensor,
        pod_poisson_1d: torch.Tensor,
    ) -> None:
        basis = compute_pod_basis(poisson_snapshots, rank=5, inner_product=energy_weight)

        assert basis.is_contiguous()
        gram = basis.T @ pod_poisson_1d @ basis
        torch.testing.assert_close(gram, torch.eye(5, dtype=gram.dtype))

    def test_matches_the_full_cholesky_reference(
        self,
        poisson_snapshots: torch.Tensor,
        energy_weight: torch.Tensor,
        pod_poisson_1d: torch.Tensor,
    ) -> None:
        """Same W-projector as ``Phi = L^{-T} V_r`` from ``W = L L^T``, ``svd(S L) = U S V^T``.

        Run for a strided and a CSR ``W`` against one dense reference, so both layouts
        also give the same projector.
        """
        lower = torch.linalg.cholesky(pod_poisson_1d)
        _, _, vh = torch.linalg.svd(poisson_snapshots @ lower, full_matrices=False)
        reference = torch.linalg.solve_triangular(lower.T, vh[:5].T, upper=True)

        basis = compute_pod_basis(poisson_snapshots, rank=5, inner_product=energy_weight)

        torch.testing.assert_close(
            _projector(basis) @ pod_poisson_1d, _projector(reference) @ pod_poisson_1d
        )

    def test_weighted_projection_error_is_the_trailing_weighted_energy(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """Optimality: the W-error equals sum_{i>r} sigma_i(S L)^2 and beats the Euclidean basis."""
        weight = pod_poisson_1d
        sigma = torch.linalg.svdvals(poisson_snapshots @ torch.linalg.cholesky(weight))

        def weighted_error(basis: torch.Tensor) -> torch.Tensor:
            coarse = basis.T @ weight @ basis
            projected = basis @ torch.linalg.solve(coarse, basis.T @ weight @ poisson_snapshots.T)
            residual = poisson_snapshots.T - projected
            return torch.einsum("ij,ik,kj->", residual, weight, residual)

        weighted = compute_pod_basis(poisson_snapshots, rank=5, inner_product=weight)
        euclidean = compute_pod_basis(poisson_snapshots, rank=5)

        torch.testing.assert_close(weighted_error(weighted), sigma[5:].pow(2).sum())
        assert weighted_error(weighted) <= weighted_error(euclidean)

    def test_energy_threshold_uses_weighted_singular_values(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        energy = torch.linalg.svdvals(
            poisson_snapshots @ torch.linalg.cholesky(pod_poisson_1d)
        ).pow(2)
        expected = int((torch.cumsum(energy, 0) / energy.sum() < 0.99).sum()) + 1

        basis = compute_pod_basis(poisson_snapshots, rank=0.99, inner_product=pod_poisson_1d)

        assert basis.shape[1] == expected

    def test_row_scales_combine_with_weight(
        self,
        poisson_snapshots: torch.Tensor,
        pod_poisson_1d: torch.Tensor,
        snapshot_row_scales: torch.Tensor,
    ) -> None:
        combined = compute_pod_basis(
            poisson_snapshots, rank=5, row_scales=snapshot_row_scales, inner_product=pod_poisson_1d
        )
        prescaled = compute_pod_basis(
            poisson_snapshots * snapshot_row_scales.unsqueeze(-1),
            rank=5,
            inner_product=pod_poisson_1d,
        )

        torch.testing.assert_close(_projector(combined), _projector(prescaled))

    def test_wrong_weight_shape_is_rejected(self, poisson_snapshots: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="inner_product must have shape"):
            compute_pod_basis(poisson_snapshots, rank=5, inner_product=torch.eye(3))

    def test_coo_weight_is_rejected(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        with pytest.raises(ValueError, match="strided or sparse CSR"):
            compute_pod_basis(poisson_snapshots, rank=5, inner_product=pod_poisson_1d.to_sparse())

    def test_asymmetric_weight_is_rejected(
        self, poisson_snapshots: torch.Tensor, asymmetric_weight: torch.Tensor
    ) -> None:
        with pytest.raises(ValueError, match="symmetric"):
            compute_pod_basis(poisson_snapshots, rank=5, inner_product=asymmetric_weight)

    def test_indefinite_weight_raises_linalg_error(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        with pytest.raises(torch.linalg.LinAlgError):
            compute_pod_basis(poisson_snapshots, rank=5, inner_product=-pod_poisson_1d)


class TestComputeRitzBasis:
    def test_spanning_snapshots_give_smallest_eigenvectors(
        self, spanning_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """When ``S`` spans the space, the Ritz basis is the smallest ``c`` eigenvectors."""
        basis = compute_ritz_basis(spanning_snapshots, pod_poisson_1d, rank=4)
        _, eigenvectors = torch.linalg.eigh(pod_poisson_1d)
        torch.testing.assert_close(_projector(basis), _projector(eigenvectors[:, :4]))

    def test_ritz_pairs_of_the_snapshot_space(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """Columns are orthonormal and ``Z^T A Z`` holds the smallest eigenvalues of ``Q^T A Q``."""
        basis = compute_ritz_basis(poisson_snapshots, pod_poisson_1d, rank=5)
        orthonormal, _ = torch.linalg.qr(poisson_snapshots.T)
        ritz_values = torch.linalg.eigvalsh(orthonormal.T @ pod_poisson_1d @ orthonormal)[:5]
        identity = torch.eye(5, dtype=basis.dtype)
        torch.testing.assert_close(basis.T @ basis, identity)
        torch.testing.assert_close(basis.T @ pod_poisson_1d @ basis, torch.diag(ritz_values))

    def test_rank_deficient_snapshots_do_not_warn(
        self, rank_deficient_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """The span cutoff is near eps, below the Gram route's reach: valid input, no warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            compute_ritz_basis(rank_deficient_snapshots, pod_poisson_1d, rank=3)

    def test_rank_deficient_snapshots_stay_in_their_span(
        self, rank_deficient_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """Duplicated and zero rows add no direction: ``Z`` is orthonormal, inside span(S),
        and holds the Ritz values of the 5-dimensional span."""
        basis = compute_ritz_basis(rank_deficient_snapshots, pod_poisson_1d, rank=3)
        span, _ = torch.linalg.qr(rank_deficient_snapshots[:5].T)
        ritz_values = torch.linalg.eigvalsh(span.T @ pod_poisson_1d @ span)[:3]
        torch.testing.assert_close(basis.T @ basis, torch.eye(3, dtype=basis.dtype))
        torch.testing.assert_close(span @ (span.T @ basis), basis)
        torch.testing.assert_close(basis.T @ pod_poisson_1d @ basis, torch.diag(ritz_values))

    def test_rank_above_span_dimension_is_rejected(
        self, rank_deficient_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """``rank`` may not exceed the dimension of the snapshot span, here 5."""
        with pytest.raises(ValueError, match="trial space dimension"):
            compute_ritz_basis(rank_deficient_snapshots, pod_poisson_1d, rank=6)

    def test_csr_matrix_matches_dense(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """A CSR matrix gives the dense matrix's Ritz space."""
        dense = compute_ritz_basis(poisson_snapshots, pod_poisson_1d, rank=5)
        sparse = compute_ritz_basis(poisson_snapshots, pod_poisson_1d.to_sparse_csr(), rank=5)
        torch.testing.assert_close(_projector(sparse), _projector(dense))

    def test_rank_above_snapshot_count_is_rejected(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        with pytest.raises(ValueError, match="rank"):
            compute_ritz_basis(poisson_snapshots, pod_poisson_1d, rank=16)

    def test_graded_snapshots_stay_in_resolved_span(
        self, graded_snapshots: torch.Tensor, poisson_200: torch.Tensor
    ) -> None:
        """Modes with ``sigma / sigma_1`` above 1.49e-3 span the trial space.

        The spectrum is ``[1, 0.1, 1e-2, 5e-3, 1e-4, 1e-8]``: the first four pass the cutoff,
        the 1e-4 and 1e-8 directions do not and must not reach the Ritz vectors.
        """
        basis = compute_ritz_basis(graded_snapshots, poisson_200, rank=3)
        _, _, vh = torch.linalg.svd(graded_snapshots, full_matrices=False)
        resolved = vh[:4].T
        assert torch.linalg.norm(basis - resolved @ (resolved.T @ basis)) < 1e-10

    def test_rank_above_trial_dimension_is_rejected(
        self, trial_limited_snapshots: torch.Tensor, poisson_200: torch.Tensor
    ) -> None:
        """Only the three modes above the cutoff form the trial space, so rank 4 is refused."""
        with pytest.raises(ValueError, match="trial space dimension"):
            compute_ritz_basis(trial_limited_snapshots, poisson_200, rank=4)

    def test_resolved_snapshots_match_full_span_oracle(
        self, resolved_spectrum_snapshots: torch.Tensor, poisson_200: torch.Tensor
    ) -> None:
        """With every mode above the cutoff, the trial space is the whole snapshot span.

        The oracle keeps all thin-SVD modes and runs Rayleigh-Ritz on them directly.
        """
        basis = compute_ritz_basis(resolved_spectrum_snapshots, poisson_200, rank=3)
        _, _, vh = torch.linalg.svd(resolved_spectrum_snapshots, full_matrices=False)
        full = vh.T
        _, eigenvectors = torch.linalg.eigh(full.T @ poisson_200 @ full)
        oracle = full @ eigenvectors[:, :3]
        sign = torch.sign(torch.sum(oracle * basis, dim=0))
        torch.testing.assert_close(basis, oracle * sign, rtol=0.0, atol=1e-10)

    def test_zero_snapshots_are_rejected_without_warning(
        self, zero_snapshots: torch.Tensor, poisson_200: torch.Tensor
    ) -> None:
        """Zero snapshots are refused up front: the Gram fallback warning must not fire first."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="snapshots are zero or non-finite"):
                compute_ritz_basis(zero_snapshots, poisson_200, rank=1)

    def test_nonfinite_snapshots_are_rejected_without_warning(
        self, nonfinite_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="snapshots are zero or non-finite"):
                compute_ritz_basis(nonfinite_snapshots, pod_poisson_1d, rank=3)

    def test_tiny_nonsymmetric_matrix_is_rejected(
        self, poisson_snapshots: torch.Tensor, tiny_asymmetric_weight: torch.Tensor
    ) -> None:
        """Scaling the matrix by 1e-12 must not hide its asymmetry."""
        with pytest.raises(ValueError, match="matrix must be symmetric"):
            compute_ritz_basis(poisson_snapshots, tiny_asymmetric_weight, rank=3)

    def test_tiny_symmetric_matrix_gives_the_same_ritz_space(
        self,
        poisson_snapshots: torch.Tensor,
        pod_poisson_1d: torch.Tensor,
        tiny_pod_poisson_1d: torch.Tensor,
    ) -> None:
        """A symmetric matrix scaled by 1e-12 is accepted and keeps its Ritz space."""
        scaled = compute_ritz_basis(poisson_snapshots, tiny_pod_poisson_1d, rank=5)
        reference = compute_ritz_basis(poisson_snapshots, pod_poisson_1d, rank=5)
        torch.testing.assert_close(_projector(scaled), _projector(reference))

    def test_rank_zero_is_rejected(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        with pytest.raises(ValueError, match="rank"):
            compute_ritz_basis(poisson_snapshots, pod_poisson_1d, rank=0)

    def test_nonsymmetric_matrix_is_rejected(
        self, poisson_snapshots: torch.Tensor, asymmetric_weight: torch.Tensor
    ) -> None:
        with pytest.raises(ValueError, match="matrix must be symmetric"):
            compute_ritz_basis(poisson_snapshots, asymmetric_weight, rank=3)

    def test_float32_snapshots_match_float64_oracle(
        self,
        graded_snapshots: torch.Tensor,
        graded_float32_snapshots: torch.Tensor,
        poisson_200: torch.Tensor,
    ) -> None:
        """Float32 snapshots with a float64 matrix: the result is float32 and matches the oracle."""
        oracle = compute_ritz_basis(graded_snapshots, poisson_200, rank=3)
        basis = compute_ritz_basis(graded_float32_snapshots, poisson_200, rank=3)
        assert basis.dtype == torch.float32
        torch.testing.assert_close(
            _projector(basis.double()), _projector(oracle), atol=1e-4, rtol=0.0
        )
