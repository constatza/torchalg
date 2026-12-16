"""Tests for ``fit_pod``, ``span_of`` and the typed arguments of ``torchalg.utils.pod_basis``.

Promoted alongside the source module out of
``tests/solver/preconditioners/implementations/test_pod.py`` because
``fit_pod`` is a dependency-free leaf that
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

from tests.solver.utils.conftest import MILD_SAMPLES
from torchalg.utils.grad_mode import AutogradUnsupported
from torchalg.utils.pod_basis import (
    BasisMethod,
    BasisRoute,
    EnergyFraction,
    FixedRank,
    RankSpec,
    RouteFloor,
    SigmaCutoff,
    SigmaRatio,
    TrialRoute,
    WeightedInnerProduct,
    fit_pod,
    gram_min_sigma_ratio,
    span_of,
)
from torchalg.utils.span_selection import Euclidean, select_ritz
from torchalg.utils.spans import Snapshots

if TYPE_CHECKING:
    from collections.abc import Callable

UNORTHOGONALIZED_ATOL = 1e-12
"""Absolute tolerance of the unorthogonalized Gram modes against a dense ``eigh`` oracle.

Measured: the largest deviation from the dense ``eigh`` oracle is 9.7e-17 on this spectrum. The
route's own loss at the 10th mode, ``eps / q`` with ``q = 0.8**18 = 1.8e-2``, is about 1.2e-14.
``1e-12`` keeps a margin of 1e4 over the measurement."""

ROUTE_FLOOR = RouteFloor()


def _fit(
    snapshots: torch.Tensor,
    rank: RankSpec,
    method: BasisMethod = BasisRoute.SVD,
    row_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """The POD basis tensor of ``fit_pod`` for raw snapshots, optionally row-scaled first."""
    ensemble = Snapshots(snapshots)
    if row_scales is not None:
        ensemble = ensemble.scaled(row_scales)
    return fit_pod(ensemble, rank, method).basis


def _ritz(
    snapshots: torch.Tensor,
    matrix: torch.Tensor,
    rank: int,
    route: TrialRoute = TrialRoute.SVD,
    cutoff: SigmaCutoff = ROUTE_FLOOR,
) -> torch.Tensor:
    """The Ritz basis tensor of ``select_ritz`` on the ``span_of`` trial space."""
    span = span_of(Snapshots(snapshots), route, cutoff)
    return select_ritz(span, matrix, FixedRank(rank), Euclidean()).basis


@pytest.fixture
def ill_spectrum() -> list[float]:
    """Singular values spread over ten decades: past the Gram floor at rank 30 (3.6e-8 < 1e-7)."""
    return [10.0 ** (-10 * i / (MILD_SAMPLES - 1)) for i in range(MILD_SAMPLES)]


@pytest.fixture
def gap_spectrum() -> list[float]:
    """Ten resolved modes, then a rounding-level tail: a large gap above the truncation."""
    return [0.5**i for i in range(10)] + [1e-9] * 30


@pytest.fixture
def rank_deficient_spectrum() -> list[float]:
    """Exactly eight nonzero singular values."""
    return [1.0 - 0.1 * i for i in range(8)]


class TestFitPod:
    def test_basis_is_contiguous_and_owns_only_its_modes(
        self, poisson_snapshots: torch.Tensor
    ) -> None:
        """The basis is a compact (n_dofs, rank) array, not a view into the SVD factor.

        Prolongation and restriction multiply by it every cycle; a transposed view
        measured 1.4-3x slower there and keeps the whole ``(m, n_dofs)`` factor alive.
        """
        basis = _fit(poisson_snapshots, FixedRank(5))

        assert basis.is_contiguous()
        assert basis.untyped_storage().nbytes() == basis.numel() * basis.element_size()

    def test_columns_orthonormal(self, pod_basis: torch.Tensor) -> None:
        """Phi_r^T Phi_r must equal the identity (snapshot-method POD property)."""
        gram = pod_basis.T @ pod_basis
        torch.testing.assert_close(gram, torch.eye(10, dtype=pod_basis.dtype), atol=1e-8, rtol=0.0)

    def test_rank_exceeds_samples_raises(self, poisson_snapshots: torch.Tensor) -> None:
        """rank > n_samples must raise ValueError."""
        with pytest.raises(ValueError, match="rank"):
            _fit(poisson_snapshots, FixedRank(poisson_snapshots.shape[0] + 1))

    @pytest.mark.parametrize("count", [0, -3])
    def test_fixed_rank_below_one_raises_at_construction(self, count: int) -> None:
        """A ``FixedRank`` below 1 is refused when built, not when resolved."""
        with pytest.raises(ValueError, match="at least 1"):
            FixedRank(count)

    def test_dtype_preserved_float32(self, poisson_snapshots: torch.Tensor) -> None:
        """float32 input must produce a float32 basis (no silent upcast)."""
        basis = _fit(poisson_snapshots.to(torch.float32), FixedRank(10))
        assert basis.dtype == torch.float32

    def test_energy_threshold_selects_fewer_modes_than_full_rank(
        self, poisson_snapshots: torch.Tensor
    ) -> None:
        """A energy threshold < 1.0 must retain strictly fewer modes than the full rank."""
        basis = _fit(poisson_snapshots, EnergyFraction(0.999))
        assert 0 < basis.shape[1] < poisson_snapshots.shape[0]

    def test_energy_threshold_one_retains_full_rank(self, poisson_snapshots: torch.Tensor) -> None:
        """rank=1.0 (100% energy) must retain min(n_samples, n_dofs) modes."""
        basis = _fit(poisson_snapshots, EnergyFraction(1.0))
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
            basis = _fit(rounding_tail_snapshots, EnergyFraction(1.0))
        assert basis.shape[1] == 1

    @pytest.mark.parametrize("threshold", [0.0, 1.5])
    def test_energy_threshold_out_of_range_raises(self, threshold: float) -> None:
        """An energy threshold outside (0, 1] is refused when built."""
        with pytest.raises(ValueError, match="energy threshold"):
            EnergyFraction(threshold)

    def test_uniform_row_scales_leave_basis_unchanged(
        self, poisson_snapshots: torch.Tensor
    ) -> None:
        """A constant row scale rescales the covariance uniformly - same basis, up to sign."""
        uniform = torch.full((poisson_snapshots.shape[0],), 3.0, dtype=poisson_snapshots.dtype)
        weighted = _fit(poisson_snapshots, FixedRank(10), row_scales=uniform)
        unweighted = _fit(poisson_snapshots, FixedRank(10))
        torch.testing.assert_close(weighted.abs(), unweighted.abs(), atol=1e-6, rtol=1e-6)

    def test_row_scales_still_orthonormal(
        self, poisson_snapshots: torch.Tensor, snapshot_row_scales: torch.Tensor
    ) -> None:
        """Weighted-covariance POD must still return an orthonormal basis."""
        basis = _fit(poisson_snapshots, FixedRank(10), row_scales=snapshot_row_scales)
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
        basis = _fit(poisson_snapshots, FixedRank(1), row_scales=single_dominant_row_scales)
        dominant_direction = poisson_snapshots[0] / poisson_snapshots[0].norm()
        cosine = (basis[:, 0] @ dominant_direction).abs()
        assert cosine > 0.999

    def test_row_scales_shape_mismatch_raises(self, poisson_snapshots: torch.Tensor) -> None:
        """``row_scales`` with the wrong length must raise ValueError, not broadcast silently."""
        wrong_length = torch.ones(poisson_snapshots.shape[0] + 1, dtype=poisson_snapshots.dtype)
        with pytest.raises(ValueError, match="row_scales"):
            _fit(poisson_snapshots, FixedRank(10), row_scales=wrong_length)


def _svd_reference(
    snapshots: torch.Tensor,
    rank: RankSpec,
    svd: Callable[..., tuple[torch.Tensor, ...]] | None = None,
) -> torch.Tensor:
    """The thin-SVD basis the Gram route must reproduce: leading right singular vectors."""
    _, s, vh = (svd or torch.linalg.svd)(snapshots, full_matrices=False)
    match rank:
        case FixedRank(count):
            kept = count
        case EnergyFraction(threshold):
            cumulative = torch.cumsum(s.square(), dim=0)
            cumulative = cumulative / cumulative[-1]
            kept = min(int((cumulative < threshold).sum()) + 1, len(s))
    return vh[:kept].T.contiguous()


def _min_principal_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Smallest cosine of the principal angles between two orthonormal column spans."""
    return float(torch.linalg.svdvals(a.mT @ b).min())


SAME_SUBSPACE = 1.0 - 1e-12
SPAN_BOUND = 1e-9
"""Largest sine of the principal angle between a fitted span and the dense SVD span.

Measured on the mild spectrum (ratios ``0.8``): below 1e-12 for every route, since the gap
``sigma_k - sigma_{k+1}`` of the kept modes is 20% of ``sigma_k``."""


def _gram_route_subspace_error_bound(spectrum: list[float], selected: int) -> float:
    """``eps / q`` with ``q = sigma_k^2 / sigma_1^2``: the Gram route's documented accuracy.

    Eigenvalues of ``G = S S^T`` are only accurate to ``eps * sigma_1^2``, so the deviation
    of the Gram basis from the SVD basis grows with the squared conditioning of the kept
    modes and varies with the BLAS kernel and thread count; a fixed bound is either loose
    for mild spectra or fails on another machine for steeper ones.
    """
    eps = torch.finfo(torch.float64).eps
    return eps * (spectrum[0] / spectrum[selected - 1]) ** 2


class TestGramRoute:
    """``BasisRoute.GRAM`` solves the Gram eigenproblem and refuses inputs it cannot trust."""

    @pytest.mark.parametrize("rank", [FixedRank(10), EnergyFraction(0.999)])
    def test_well_conditioned_matches_svd_without_calling_svd(
        self,
        mild_snapshots: torch.Tensor,
        mild_spectrum: list[float],
        forbid_svd: Callable[..., tuple[torch.Tensor, ...]],
        rank: RankSpec,
    ) -> None:
        """Mild decay: same subspace, same selected k, and no SVD is computed."""
        basis = _fit(mild_snapshots, rank, BasisRoute.GRAM)
        reference = _svd_reference(mild_snapshots, rank, svd=forbid_svd)
        assert basis.shape == reference.shape
        bound = _gram_route_subspace_error_bound(mild_spectrum, basis.shape[1])
        assert 1.0 - _min_principal_cosine(basis, reference) <= bound
        torch.testing.assert_close(
            basis.T @ basis, torch.eye(basis.shape[1], dtype=basis.dtype), atol=1e-10, rtol=0.0
        )

    @pytest.mark.parametrize(
        ("route", "n_samples"),
        [
            (BasisRoute.GRAM, MILD_SAMPLES),
            (BasisRoute.GRAM, 300),
            (BasisRoute.GRAM_UNORTHOGONALIZED, MILD_SAMPLES),
        ],
    )
    def test_ill_conditioned_raises_and_names_the_svd_route(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        ill_spectrum: list[float],
        route: BasisRoute,
        n_samples: int,
    ) -> None:
        """Modes past the Gram matrix's accuracy limit are refused: no silent or warned fallback.

        ``N > n_dofs`` uses the same guard; the refusal names the route that ran.
        """
        snapshots = snapshots_with_spectrum(ill_spectrum, n_samples)
        with pytest.raises(ValueError, match=r"BasisRoute\.SVD") as refusal:
            _fit(snapshots, FixedRank(30), route)
        assert f"BasisRoute.{route.name}" in str(refusal.value)

    def test_gram_route_output_is_orthonormal(self, mild_snapshots: torch.Tensor) -> None:
        """The Cholesky-QR pass takes the Gram modes to orthonormal columns to rounding."""
        basis = _fit(mild_snapshots, FixedRank(10), BasisRoute.GRAM)
        gram = basis.mT @ basis
        assert torch.linalg.matrix_norm(gram - torch.eye(10, dtype=basis.dtype), ord=2) <= 1e-13

    def test_unorthogonalized_gram_route_matches_dense_eigh_oracle(
        self, mild_snapshots: torch.Tensor
    ) -> None:
        """``GRAM_UNORTHOGONALIZED`` equals the dense ``eigh`` of ``S S^T``, back-projected.

        The oracle shares no helper with the route: ``N <= n`` here, so the smaller Gram matrix
        is ``S S^T``; its top eigenvectors ``u_i`` (ascending ``eigh``, reversed) give the modes
        ``S^T u_i / sigma_i``. Compared up to each column's sign.
        """
        eigenvalues, eigenvectors = torch.linalg.eigh(mild_snapshots @ mild_snapshots.T)
        leading = eigenvectors[:, -10:].flip(1)
        sigma = eigenvalues[-10:].flip(0).sqrt()
        expected = (mild_snapshots.T @ leading) / sigma
        basis = _fit(mild_snapshots, FixedRank(10), BasisRoute.GRAM_UNORTHOGONALIZED)
        signs = torch.sign((basis * expected).sum(dim=0))
        torch.testing.assert_close(basis, expected * signs, atol=UNORTHOGONALIZED_ATOL, rtol=0.0)

    @pytest.mark.parametrize("rank", [FixedRank(30), EnergyFraction(0.9999999999)])
    def test_ill_conditioned_svd_route_takes_the_modes(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        ill_spectrum: list[float],
        rank: RankSpec,
    ) -> None:
        """The same input the Gram route refuses is served by the SVD route."""
        snapshots = snapshots_with_spectrum(ill_spectrum, MILD_SAMPLES)
        basis = _fit(snapshots, rank, BasisRoute.SVD)
        reference = _svd_reference(snapshots, rank)
        assert basis.shape == reference.shape
        assert _min_principal_cosine(basis, reference) >= SAME_SUBSPACE

    def test_ill_conditioned_energy_truncation_stays_on_gram_route(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        gap_spectrum: list[float],
        forbid_svd: Callable[..., tuple[torch.Tensor, ...]],
    ) -> None:
        """A large singular-value gap truncated above it is accurate: the Gram route accepts it."""
        snapshots = snapshots_with_spectrum(gap_spectrum, MILD_SAMPLES)
        basis = _fit(snapshots, EnergyFraction(0.9999), BasisRoute.GRAM)
        assert basis.shape[1] <= 10

    @pytest.mark.parametrize("rank", [FixedRank(12), EnergyFraction(1.0)])
    def test_rank_deficient_svd_route_matches_reference(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        rank_deficient_spectrum: list[float],
        rank: RankSpec,
    ) -> None:
        """Exactly 8 nonzero modes: a count beyond 8 needs the SVD's null-space vectors."""
        snapshots = snapshots_with_spectrum(rank_deficient_spectrum, 20)
        basis = _fit(snapshots, rank, BasisRoute.SVD)
        reference = _svd_reference(snapshots, rank)
        assert basis.shape == reference.shape
        assert _min_principal_cosine(basis[:, :8], reference[:, :8]) >= SAME_SUBSPACE
        torch.testing.assert_close(
            basis.T @ basis, torch.eye(basis.shape[1], dtype=basis.dtype), atol=1e-10, rtol=0.0
        )

    @pytest.mark.parametrize(
        ("n_samples", "rank"),
        [(200, FixedRank(10)), (300, EnergyFraction(0.999))],
        ids=["N_eq_n", "N_gt_n"],
    )
    def test_more_samples_than_dofs_matches_svd(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        mild_spectrum: list[float],
        forbid_svd: Callable[..., tuple[torch.Tensor, ...]],
        n_samples: int,
        rank: RankSpec,
    ) -> None:
        """``N >= n_dofs``: ``eigh(S^T S)`` gives the modes directly, with no SVD.

        Same subspace and the same retained singular values (``||S phi_i||``) as the
        thin SVD, to the Gram route's documented accuracy.
        """
        snapshots = snapshots_with_spectrum(mild_spectrum, n_samples)
        basis = _fit(snapshots, rank, BasisRoute.GRAM)
        _, singular_values, _ = forbid_svd(snapshots, full_matrices=False)
        reference = _svd_reference(snapshots, rank, svd=forbid_svd)
        assert basis.shape == reference.shape
        bound = _gram_route_subspace_error_bound(mild_spectrum, basis.shape[1])
        assert 1.0 - _min_principal_cosine(basis, reference) <= bound
        retained = torch.linalg.vector_norm(snapshots @ basis, dim=0)
        torch.testing.assert_close(
            retained, singular_values[: basis.shape[1]], atol=0.0, rtol=bound
        )
        torch.testing.assert_close(
            basis.T @ basis, torch.eye(basis.shape[1], dtype=basis.dtype), atol=1e-10, rtol=0.0
        )

    def test_float32_gram_routes_are_refused(self, mild_snapshots: torch.Tensor) -> None:
        """float32 can never pass the Gram guard, so a Gram route is refused up front."""
        route = BasisRoute.GRAM_UNORTHOGONALIZED
        snapshots = mild_snapshots.to(torch.float32)
        with pytest.raises(ValueError, match=r"BasisRoute\.SVD"):
            _fit(snapshots, FixedRank(10), route)

    def test_float32_svd_route_keeps_dtype(self, mild_snapshots: torch.Tensor) -> None:
        snapshots = mild_snapshots.to(torch.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            basis = _fit(snapshots, FixedRank(10), BasisRoute.SVD)
        assert basis.dtype == torch.float32
        reference = _svd_reference(snapshots, FixedRank(10))
        assert _min_principal_cosine(basis, reference) >= 1.0 - 1e-5


def _projector(basis: torch.Tensor) -> torch.Tensor:
    """The sign-free projector ``Phi Phi^T`` a basis defines."""
    return basis @ basis.T


class TestRitzRouteDispatch:
    def test_gram_ritz_route_calls_only_its_path(
        self,
        pod_route_calls: list[str],
        resolved_spectrum_snapshots: torch.Tensor,
        poisson_200: torch.Tensor,
    ) -> None:
        """The Gram trial route runs its own helper only: no SVD, no Cholesky-QR."""
        _ritz(resolved_spectrum_snapshots, poisson_200, 3, TrialRoute.GRAM)
        assert pod_route_calls == ["_gram_trial_basis"]


class TestWeightedPodBasis:
    """``inner_product=W``: POD in the ``W``-norm, fitted in the snapshot subspace."""

    def test_identity_weight_reproduces_euclidean_basis(
        self, poisson_snapshots: torch.Tensor
    ) -> None:
        identity = torch.eye(poisson_snapshots.shape[1], dtype=poisson_snapshots.dtype)

        weighted = _fit(poisson_snapshots, FixedRank(5), WeightedInnerProduct(identity))

        torch.testing.assert_close(
            _projector(weighted), _projector(_fit(poisson_snapshots, FixedRank(5)))
        )

    def test_modes_are_weight_orthonormal_and_contiguous(
        self,
        poisson_snapshots: torch.Tensor,
        energy_weight: torch.Tensor,
        pod_poisson_1d: torch.Tensor,
    ) -> None:
        basis = _fit(poisson_snapshots, FixedRank(5), WeightedInnerProduct(energy_weight))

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

        basis = _fit(poisson_snapshots, FixedRank(5), WeightedInnerProduct(energy_weight))

        torch.testing.assert_close(
            _projector(basis) @ pod_poisson_1d, _projector(reference) @ pod_poisson_1d
        )

    def test_energy_threshold_uses_weighted_singular_values(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        energy = torch.linalg.svdvals(
            poisson_snapshots @ torch.linalg.cholesky(pod_poisson_1d)
        ).pow(2)
        expected = int((torch.cumsum(energy, 0) / energy.sum() < 0.99).sum()) + 1

        basis = _fit(poisson_snapshots, EnergyFraction(0.99), WeightedInnerProduct(pod_poisson_1d))

        assert basis.shape[1] == expected

    def test_row_scales_combine_with_weight(
        self,
        poisson_snapshots: torch.Tensor,
        pod_poisson_1d: torch.Tensor,
        snapshot_row_scales: torch.Tensor,
    ) -> None:
        combined = _fit(
            poisson_snapshots,
            FixedRank(5),
            WeightedInnerProduct(pod_poisson_1d),
            snapshot_row_scales,
        )
        prescaled = _fit(
            poisson_snapshots * snapshot_row_scales.unsqueeze(-1),
            FixedRank(5),
            WeightedInnerProduct(pod_poisson_1d),
        )

        torch.testing.assert_close(_projector(combined), _projector(prescaled))

    def test_asymmetric_weight_is_rejected(
        self, poisson_snapshots: torch.Tensor, asymmetric_weight: torch.Tensor
    ) -> None:
        with pytest.raises(ValueError, match="symmetric"):
            _fit(poisson_snapshots, FixedRank(5), WeightedInnerProduct(asymmetric_weight))

    def test_indefinite_weight_raises_linalg_error(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        with pytest.raises(torch.linalg.LinAlgError):
            _fit(poisson_snapshots, FixedRank(5), WeightedInnerProduct(-pod_poisson_1d))


class TestComputeRitzBasis:
    def test_spanning_snapshots_give_smallest_eigenvectors(
        self, spanning_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """When ``S`` spans the space, the Ritz basis is the smallest ``c`` eigenvectors."""
        basis = _ritz(spanning_snapshots, pod_poisson_1d, 4)
        _, eigenvectors = torch.linalg.eigh(pod_poisson_1d)
        torch.testing.assert_close(_projector(basis), _projector(eigenvectors[:, :4]))

    def test_ritz_pairs_of_the_snapshot_space(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """Columns are orthonormal and ``Z^T A Z`` holds the smallest eigenvalues of ``Q^T A Q``."""
        basis = _ritz(poisson_snapshots, pod_poisson_1d, 5)
        orthonormal, _ = torch.linalg.qr(poisson_snapshots.T)
        ritz_values = torch.linalg.eigvalsh(orthonormal.T @ pod_poisson_1d @ orthonormal)[:5]
        identity = torch.eye(5, dtype=basis.dtype)
        torch.testing.assert_close(basis.T @ basis, identity)
        torch.testing.assert_close(basis.T @ pod_poisson_1d @ basis, torch.diag(ritz_values))

    def test_rank_deficient_snapshots_stay_in_their_span(
        self, rank_deficient_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """Duplicated and zero rows add no direction: ``Z`` is orthonormal, inside span(S),
        and holds the Ritz values of the 5-dimensional span. The span cutoff is near eps,
        below the Gram route's reach: valid input, no warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            basis = _ritz(rank_deficient_snapshots, pod_poisson_1d, 3)
        span, _ = torch.linalg.qr(rank_deficient_snapshots[:5].T)
        ritz_values = torch.linalg.eigvalsh(span.T @ pod_poisson_1d @ span)[:3]
        torch.testing.assert_close(basis.T @ basis, torch.eye(3, dtype=basis.dtype))
        torch.testing.assert_close(span @ (span.T @ basis), basis)
        torch.testing.assert_close(basis.T @ pod_poisson_1d @ basis, torch.diag(ritz_values))

    def test_rank_above_span_dimension_is_rejected(
        self, rank_deficient_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """``rank`` may not exceed the dimension of the snapshot span, here 5."""
        with pytest.raises(ValueError, match="trial dimension"):
            _ritz(rank_deficient_snapshots, pod_poisson_1d, 6)

    def test_csr_matrix_matches_dense(
        self, poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """A CSR matrix gives the dense matrix's Ritz space."""
        dense = _ritz(poisson_snapshots, pod_poisson_1d, 5)
        sparse = _ritz(poisson_snapshots, pod_poisson_1d.to_sparse_csr(), 5)
        torch.testing.assert_close(_projector(sparse), _projector(dense))

    def test_graded_snapshots_stay_in_resolved_span(
        self, graded_snapshots: torch.Tensor, poisson_200: torch.Tensor
    ) -> None:
        """Modes with ``sigma / sigma_1`` above ``1e-3`` span the trial space.

        The spectrum is ``[1, 0.1, 1e-2, 5e-3, 1e-4, 1e-8]``: the first four pass the cutoff,
        the 1e-4 and 1e-8 directions do not and must not reach the Ritz vectors.
        """
        basis = _ritz(graded_snapshots, poisson_200, 3, cutoff=SigmaRatio(1e-3))
        _, _, vh = torch.linalg.svd(graded_snapshots, full_matrices=False)
        resolved = vh[:4].T
        assert torch.linalg.norm(basis - resolved @ (resolved.T @ basis)) < 1e-10

    @pytest.mark.parametrize("route", [TrialRoute.SVD, TrialRoute.GRAM])
    def test_rank_above_trial_dimension_is_rejected(
        self, trial_limited_snapshots: torch.Tensor, poisson_200: torch.Tensor, route: TrialRoute
    ) -> None:
        """Only the three modes above ``1e-3`` form the trial space, so rank 4 is refused."""
        with pytest.raises(ValueError, match="trial dimension"):
            _ritz(trial_limited_snapshots, poisson_200, 4, route, SigmaRatio(1e-3))

    def test_resolved_snapshots_match_full_span_oracle(
        self, resolved_spectrum_snapshots: torch.Tensor, poisson_200: torch.Tensor
    ) -> None:
        """With every mode above the cutoff, the trial space is the whole snapshot span.

        The oracle keeps all thin-SVD modes and runs Rayleigh-Ritz on them directly.
        """
        basis = _ritz(resolved_spectrum_snapshots, poisson_200, 3)
        _, _, vh = torch.linalg.svd(resolved_spectrum_snapshots, full_matrices=False)
        full = vh.T
        _, eigenvectors = torch.linalg.eigh(full.T @ poisson_200 @ full)
        oracle = full @ eigenvectors[:, :3]
        sign = torch.sign(torch.sum(oracle * basis, dim=0))
        torch.testing.assert_close(basis, oracle * sign, rtol=0.0, atol=1e-10)

    def test_tiny_nonsymmetric_matrix_is_rejected(
        self, poisson_snapshots: torch.Tensor, tiny_asymmetric_weight: torch.Tensor
    ) -> None:
        """Scaling the matrix by 1e-12 must not hide its asymmetry."""
        with pytest.raises(ValueError, match="matrix must be symmetric"):
            _ritz(poisson_snapshots, tiny_asymmetric_weight, 3)

    def test_tiny_symmetric_matrix_gives_the_same_ritz_space(
        self,
        poisson_snapshots: torch.Tensor,
        pod_poisson_1d: torch.Tensor,
        tiny_pod_poisson_1d: torch.Tensor,
    ) -> None:
        """A symmetric matrix scaled by 1e-12 is accepted and keeps its Ritz space."""
        scaled = _ritz(poisson_snapshots, tiny_pod_poisson_1d, 5)
        reference = _ritz(poisson_snapshots, pod_poisson_1d, 5)
        torch.testing.assert_close(_projector(scaled), _projector(reference))

    def test_float32_snapshots_match_float64_oracle(
        self,
        graded_snapshots: torch.Tensor,
        graded_float32_snapshots: torch.Tensor,
        poisson_200: torch.Tensor,
    ) -> None:
        """Float32 snapshots with a float64 matrix: the result is float32 and matches the oracle."""
        oracle = _ritz(graded_snapshots, poisson_200, 3, cutoff=SigmaRatio(1e-3))
        basis = _ritz(graded_float32_snapshots, poisson_200, 3, cutoff=SigmaRatio(1e-3))
        assert basis.dtype == torch.float32
        torch.testing.assert_close(
            _projector(basis.double()), _projector(oracle), atol=1e-4, rtol=0.0
        )


def _trial_dimension_from(sigma: torch.Tensor, ratio: float) -> int:
    """Modes with ``sigma_i / sigma_1 > ratio``, given the singular values."""
    return int((sigma > ratio * sigma[0]).sum())


def _trial_dimension(snapshots: torch.Tensor, ratio: float) -> int:
    """Modes with ``sigma_i / sigma_1 > ratio``, from the thin SVD."""
    return _trial_dimension_from(torch.linalg.svdvals(snapshots), ratio)


def _subspace_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Sine of the largest principal angle between span(a) and span(b), both orthonormal."""
    return float(torch.linalg.matrix_norm(a - b @ (b.mT @ a), ord=2))


FLOOR_SUBSPACE_BOUND = 1e-2
"""Largest sine of the principal angle between the Gram and SVD trial spaces at the Gram floor.

Measured on the graded Gaussian set (64 snapshots, 900 dofs) at its Gram floor
(``gram_min_sigma_ratio``, 5.5e-7, 33 modes): 3.6e-5. The Gram eigenvectors of the last kept
mode carry about ``eps / q`` = 7e-4 error (``q = 3e-13`` its eigenvalue ratio), so the bound
keeps a margin of 14 above that estimate and 300 above the measurement.
"""

MODERATE_SUBSPACE_BOUND = 1e-8
"""Largest sine of the principal angle between the two trial spaces at ``SigmaRatio(1e-4)``.

Measured on the same set at that cutoff (19 modes): 5.9e-10, the ``eps / q`` scaling with
``q = 1e-8``.
"""

ORTHONORMAL_BOUND = 1e-12
"""Largest ``|Z^T Z - I|`` entry accepted from the Gram route's Ritz basis."""


class TestRitzGraded:
    """Ritz trial spaces on the graded Gaussian set: the cutoff is exercised there."""

    @pytest.mark.parametrize(
        ("ratio", "bound"),
        [(None, FLOOR_SUBSPACE_BOUND), (1e-4, MODERATE_SUBSPACE_BOUND)],
        ids=["floor", "moderate_cutoff"],
    )
    def test_gram_trial_space_matches_svd_trial_space(
        self,
        graded_gaussian_snapshots: torch.Tensor,
        laplacian_2d: torch.Tensor,
        ratio: float | None,
        bound: float,
    ) -> None:
        """Ritz vectors at full trial dimension span the same space under both routes.

        ``ratio=None`` cuts at the Gram floor of the snapshots.
        """
        if ratio is None:
            ratio = gram_min_sigma_ratio(Snapshots(graded_gaussian_snapshots))
        trial = _trial_dimension(graded_gaussian_snapshots, ratio)
        cutoff = SigmaRatio(ratio)
        svd = _ritz(graded_gaussian_snapshots, laplacian_2d, trial, TrialRoute.SVD, cutoff)
        gram = _ritz(graded_gaussian_snapshots, laplacian_2d, trial, TrialRoute.GRAM, cutoff)
        assert _subspace_distance(gram, svd) <= bound
        torch.testing.assert_close(
            gram.T @ gram, torch.eye(trial, dtype=gram.dtype), atol=ORTHONORMAL_BOUND, rtol=0.0
        )

    @pytest.mark.parametrize(("route", "ratio"), [(TrialRoute.GRAM, 1e-8), (TrialRoute.SVD, 1e-14)])
    def test_sigma_ratio_below_the_route_floor_is_rejected(
        self,
        graded_gaussian_snapshots: torch.Tensor,
        laplacian_2d: torch.Tensor,
        route: TrialRoute,
        ratio: float,
    ) -> None:
        with pytest.raises(ValueError, match="sigma ratio must be at least"):
            _ritz(graded_gaussian_snapshots, laplacian_2d, 3, route, SigmaRatio(ratio))


class TestRitzRouteAgreement:
    def test_routes_span_the_same_space_on_well_conditioned_snapshots(
        self, random_rhs_snapshots: torch.Tensor, laplacian_2d: torch.Tensor
    ) -> None:
        rank = random_rhs_snapshots.shape[0]
        svd = _ritz(random_rhs_snapshots, laplacian_2d, rank, TrialRoute.SVD)
        gram = _ritz(random_rhs_snapshots, laplacian_2d, rank, TrialRoute.GRAM)
        assert _subspace_distance(gram, svd) <= 1e-12

    def test_gram_trial_span_loses_orthonormality_on_graded_set(
        self, graded_gaussian_snapshots: torch.Tensor
    ) -> None:
        """At the floor the bare Gram trial columns are measurably non-orthonormal; the SVD's are not.

        ``select_ritz`` removes the loss through the Gram matrix of the trial basis, so it shows
        only in the trial basis.
        """
        snapshots = Snapshots(graded_gaussian_snapshots)

        def orthonormality_error(route: TrialRoute) -> float:
            basis = span_of(snapshots, route, ROUTE_FLOOR).basis
            identity = torch.eye(basis.shape[1], dtype=basis.dtype)
            return float(torch.linalg.matrix_norm(basis.mT @ basis - identity, ord=2))

        svd_error = orthonormality_error(TrialRoute.SVD)
        gram_error = orthonormality_error(TrialRoute.GRAM)
        assert svd_error <= ORTHONORMAL_BOUND
        assert gram_error > svd_error
        assert gram_error > ORTHONORMAL_BOUND


def _kept_modes(singular_values: torch.Tensor, rank: RankSpec) -> int:
    """Mode count a dense SVD gives ``rank``: the oracle of the truncation."""
    match rank:
        case FixedRank(count):
            return count
        case EnergyFraction(threshold):
            cumulative = torch.cumsum(singular_values.square(), dim=0)
            return int((cumulative / cumulative[-1] < threshold).sum()) + 1


class TestAgainstDenseSvdOracle:
    """Every route, both rank kinds and ``row_scales`` against ``torch.linalg.svd`` of the data."""

    @pytest.mark.parametrize(
        "route", [BasisRoute.SVD, BasisRoute.GRAM, BasisRoute.GRAM_UNORTHOGONALIZED]
    )
    @pytest.mark.parametrize("rank", [FixedRank(10), EnergyFraction(0.99)])
    def test_euclidean_routes_span_the_leading_right_singular_vectors(
        self,
        mild_snapshots: torch.Tensor,
        mild_singular_values: torch.Tensor,
        mild_right_vectors: torch.Tensor,
        route: BasisRoute,
        rank: RankSpec,
    ) -> None:
        """Same mode count and the same span as the dense SVD, whatever the column signs."""
        kept = _kept_modes(mild_singular_values, rank)
        fitted = _fit(mild_snapshots, rank, route)
        assert fitted.shape[1] == kept
        span = torch.linalg.qr(fitted).Q
        assert _subspace_distance(span, mild_right_vectors[:, :kept]) <= SPAN_BOUND

    def test_row_scales_span_the_scaled_snapshots_singular_vectors(
        self,
        poisson_snapshots: torch.Tensor,
        snapshot_row_scales: torch.Tensor,
        scaled_poisson_right_vectors: torch.Tensor,
    ) -> None:
        """Row scaling equals the dense SVD of ``row_scales[:, None] * S``."""
        fitted = _fit(poisson_snapshots, FixedRank(6), row_scales=snapshot_row_scales)
        assert _subspace_distance(fitted, scaled_poisson_right_vectors[:, :6]) <= SPAN_BOUND


class TestWeightedInnerProduct:
    """The weight is validated at construction."""

    def test_refuses_unsupported_layout(self, pod_poisson_1d: torch.Tensor) -> None:
        """A COO tensor is neither strided nor CSR."""
        with pytest.raises(ValueError, match="strided or sparse CSR"):
            WeightedInnerProduct(pod_poisson_1d.to_sparse())

    def test_refuses_non_square_weight(self, spanning_snapshots: torch.Tensor) -> None:
        """A rectangular weight is refused."""
        with pytest.raises(ValueError, match="square"):
            WeightedInnerProduct(spanning_snapshots)

    def test_refuses_integer_weight(self, integer_weight: torch.Tensor) -> None:
        """A non-floating weight is refused."""
        with pytest.raises(ValueError, match="floating"):
            WeightedInnerProduct(integer_weight)

    def test_refuses_autograd(self, grad_square_weight: torch.Tensor) -> None:
        """A weight that requires grad is refused."""
        with pytest.raises(AutogradUnsupported):
            WeightedInnerProduct(grad_square_weight)

    def test_shape_is_checked_against_dofs_in_fit_pod(
        self, mild_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
    ) -> None:
        """A 20x20 weight against 200-dof snapshots is refused by ``fit_pod``."""
        with pytest.raises(ValueError, match=r"shape \(200, 200\)"):
            _fit(mild_snapshots, FixedRank(3), WeightedInnerProduct(pod_poisson_1d))


class TestSigmaRatio:
    """``SigmaRatio`` lies in (0, 1); ``span_of`` also enforces the route floor."""

    @pytest.mark.parametrize("ratio", [0.0, -0.1, 1.0, 2.0])
    def test_refuses_ratio_outside_unit_interval(self, ratio: float) -> None:
        """Zero, negative, one and larger ratios are refused."""
        with pytest.raises(ValueError, match=r"\(0, 1\)"):
            SigmaRatio(ratio)

    def test_larger_ratio_shrinks_the_span(
        self, mild_snapshots: torch.Tensor, mild_singular_values: torch.Tensor
    ) -> None:
        """The trial dimension is the dense SVD's count above the ratio (``0.8**i > 0.1``: 11)."""
        span = span_of(Snapshots(mild_snapshots), TrialRoute.SVD, SigmaRatio(0.1))
        assert span.basis.shape[1] == _trial_dimension_from(mild_singular_values, 0.1) == 11


class TestSingleGramFloor:
    """One size-aware floor, ``gram_min_sigma_ratio``, guards the POD Gram routes."""

    @pytest.mark.parametrize("route", [BasisRoute.GRAM, BasisRoute.GRAM_UNORTHOGONALIZED])
    def test_pod_gram_accepts_ratio_1e5(
        self, two_mode_snapshots_1e5: torch.Tensor, route: BasisRoute
    ) -> None:
        """``sigma_2 / sigma_1 = 1e-5`` is above the floor; the SVD span is reproduced."""
        gram = _fit(two_mode_snapshots_1e5, FixedRank(2), route)
        reference = _fit(two_mode_snapshots_1e5, FixedRank(2), BasisRoute.SVD)
        assert gram.shape == reference.shape
        projector_gap = gram @ torch.linalg.pinv(gram) - reference @ reference.mT
        assert torch.linalg.matrix_norm(projector_gap, ord=2) <= 1e-3

    @pytest.mark.parametrize("route", [BasisRoute.GRAM, BasisRoute.GRAM_UNORTHOGONALIZED])
    def test_pod_gram_refuses_ratio_below_floor(
        self, two_mode_snapshots_1e8: torch.Tensor, route: BasisRoute
    ) -> None:
        """``1e-8`` is below the floor; the message names the SVD route."""
        with pytest.raises(ValueError, match=r"BasisRoute\.SVD"):
            _fit(two_mode_snapshots_1e8, FixedRank(2), route)

    @pytest.mark.parametrize("route", [BasisRoute.GRAM, BasisRoute.GRAM_UNORTHOGONALIZED])
    def test_pod_gram_refuses_ratio_between_the_floors_of_small_and_large_k(
        self, two_mode_snapshots_2e7: torch.Tensor, route: BasisRoute
    ) -> None:
        """``2e-7`` passes the ``K = 1`` floor (``1e-7``) but not the ``K = 200`` one (3.8e-7)."""
        assert gram_min_sigma_ratio(Snapshots(two_mode_snapshots_2e7)) > 2e-7
        with pytest.raises(ValueError, match=r"BasisRoute\.SVD"):
            _fit(two_mode_snapshots_2e7, FixedRank(2), route)

    def test_span_of_gram_floor_is_the_same_function(
        self, two_mode_snapshots_2e7: torch.Tensor
    ) -> None:
        """The Ritz trial floor is the POD floor: a ratio below it is refused."""
        snapshots = Snapshots(two_mode_snapshots_2e7)
        below = SigmaRatio(0.5 * gram_min_sigma_ratio(snapshots))
        with pytest.raises(ValueError, match="sigma ratio must be at least"):
            span_of(snapshots, TrialRoute.GRAM, below)


class TestGramMinSigmaRatio:
    """``sqrt(45 sqrt(K) eps)``: the Gram eigenvalue error grows with ``K = max(N, n)``."""

    def test_equals_1e7_at_k_one_in_float64(self, unit_snapshots: torch.Tensor) -> None:
        """``sqrt(45 eps) = 1.0e-7`` for ``eps = 2.2e-16``."""
        assert gram_min_sigma_ratio(Snapshots(unit_snapshots)) == pytest.approx(1e-7, rel=1e-2)

    def test_grows_as_the_fourth_root_of_k(
        self, unit_snapshots: torch.Tensor, large_snapshots: torch.Tensor
    ) -> None:
        """``K = 50176`` gives ``50176 ** 0.25 = 15`` times the ``K = 1`` floor (about 1.5e-6)."""
        small = gram_min_sigma_ratio(Snapshots(unit_snapshots))
        large = gram_min_sigma_ratio(Snapshots(large_snapshots))
        assert large == pytest.approx(small * 50176**0.25)
        assert large == pytest.approx(1.5e-6, rel=5e-2)
