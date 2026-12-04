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

from torchalg.utils.pod_basis import (
    _GRAM_MIN_SIGMA_RATIO,
    DEFAULT_BASIS_ROUTE,
    BasisRoute,
    FixedRank,
    _svd_basis,
    compute_pod_basis,
    compute_ritz_basis,
)

if TYPE_CHECKING:
    from collections.abc import Callable

MILD_SAMPLES = 40
"""Snapshot count of the well-conditioned Gram fixtures (their dofs are 200)."""
UNORTHOGONALIZED_ATOL = 1e-12
"""Absolute tolerance of the unorthogonalized Gram modes against a dense ``eigh`` oracle.

Measured: the largest deviation from the dense ``eigh`` oracle is 9.7e-17 on this spectrum. The
route's own loss at the 10th mode, ``eps / q`` with ``q = 0.8**18 = 1.8e-2``, is about 1.2e-14.
``1e-12`` keeps a margin of 1e4 over the measurement."""


@pytest.fixture
def mild_spectrum() -> list[float]:
    """Geometric singular values ``0.8**i``: the Gram route's accuracy bound holds."""
    return [0.8**i for i in range(MILD_SAMPLES)]


@pytest.fixture
def mild_snapshots(
    snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
    mild_spectrum: list[float],
) -> torch.Tensor:
    """``MILD_SAMPLES`` snapshots of ``mild_spectrum``."""
    return snapshots_with_spectrum(mild_spectrum, MILD_SAMPLES)


@pytest.fixture
def ill_spectrum() -> list[float]:
    """Singular values spread over eight decades: past the Gram route's accuracy limit."""
    return [10.0 ** (-8 * i / (MILD_SAMPLES - 1)) for i in range(MILD_SAMPLES)]


@pytest.fixture
def gap_spectrum() -> list[float]:
    """Ten resolved modes, then a rounding-level tail: a large gap above the truncation."""
    return [0.5**i for i in range(10)] + [1e-9] * 30


@pytest.fixture
def rank_deficient_spectrum() -> list[float]:
    """Exactly eight nonzero singular values."""
    return [1.0 - 0.1 * i for i in range(8)]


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

    def test_integer_rank_below_one_raises(self, poisson_snapshots: torch.Tensor) -> None:
        """A zero or negative mode count must raise, not return an empty basis."""
        with pytest.raises(ValueError, match="at least 1"):
            compute_pod_basis(poisson_snapshots, rank=0)

    @pytest.mark.parametrize("count", [0, -3])
    def test_fixed_rank_below_one_raises_at_construction(self, count: int) -> None:
        """A ``FixedRank`` below 1 is refused when built, not when resolved."""
        with pytest.raises(ValueError, match="at least 1"):
            FixedRank(count)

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


class TestGramRoute:
    """``BasisRoute.GRAM`` solves the Gram eigenproblem and refuses inputs it cannot trust."""

    @pytest.mark.parametrize("rank", [10, 0.999, 0.99999])
    def test_well_conditioned_matches_svd_without_calling_svd(
        self,
        mild_snapshots: torch.Tensor,
        mild_spectrum: list[float],
        forbid_svd: Callable[..., tuple[torch.Tensor, ...]],
        rank: float,
    ) -> None:
        """Mild decay: same subspace, same selected k, and no SVD is computed."""
        basis = compute_pod_basis(mild_snapshots, rank, route=BasisRoute.GRAM)
        reference = _svd_reference(mild_snapshots, rank, svd=forbid_svd)
        assert basis.shape == reference.shape
        bound = _gram_route_subspace_error_bound(mild_spectrum, basis.shape[1])
        assert 1.0 - _min_principal_cosine(basis, reference) <= bound
        torch.testing.assert_close(
            basis.T @ basis, torch.eye(basis.shape[1], dtype=basis.dtype), atol=1e-10, rtol=0.0
        )

    @pytest.mark.parametrize("route", [BasisRoute.GRAM, BasisRoute.GRAM_UNORTHOGONALIZED])
    def test_ill_conditioned_raises_and_names_the_svd_route(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        ill_spectrum: list[float],
        route: BasisRoute,
    ) -> None:
        """Modes past the Gram matrix's accuracy limit are refused: no silent or warned fallback."""
        snapshots = snapshots_with_spectrum(ill_spectrum, MILD_SAMPLES)
        with pytest.raises(ValueError, match=r"BasisRoute\.SVD"):
            compute_pod_basis(snapshots, 30, route=route)

    def test_gram_route_output_is_orthonormal(self, mild_snapshots: torch.Tensor) -> None:
        """The Cholesky-QR pass takes the Gram modes to orthonormal columns to rounding."""
        basis = compute_pod_basis(mild_snapshots, 10, route=BasisRoute.GRAM)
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
        basis = compute_pod_basis(mild_snapshots, 10, route=BasisRoute.GRAM_UNORTHOGONALIZED)
        signs = torch.sign((basis * expected).sum(dim=0))
        torch.testing.assert_close(basis, expected * signs, atol=UNORTHOGONALIZED_ATOL, rtol=0.0)

    @pytest.mark.parametrize("rank", [30, 40, 0.9999999999])
    def test_ill_conditioned_svd_route_takes_the_modes(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        ill_spectrum: list[float],
        rank: float,
    ) -> None:
        """The same input the Gram route refuses is served by the SVD route."""
        snapshots = snapshots_with_spectrum(ill_spectrum, MILD_SAMPLES)
        basis = compute_pod_basis(snapshots, rank, route=BasisRoute.SVD)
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
        basis = compute_pod_basis(snapshots, 0.9999, route=BasisRoute.GRAM)
        assert basis.shape[1] <= 10

    @pytest.mark.parametrize("rank", [8, 12, 1.0])
    def test_rank_deficient_svd_route_matches_reference(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        rank_deficient_spectrum: list[float],
        rank: float,
    ) -> None:
        """Exactly 8 nonzero modes: a count beyond 8 needs the SVD's null-space vectors."""
        snapshots = snapshots_with_spectrum(rank_deficient_spectrum, 20)
        basis = compute_pod_basis(snapshots, rank, route=BasisRoute.SVD)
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
        mild_spectrum: list[float],
        forbid_svd: Callable[..., tuple[torch.Tensor, ...]],
        n_samples: int,
        rank: float,
    ) -> None:
        """``N >= n_dofs``: ``eigh(S^T S)`` gives the modes directly, with no SVD.

        Same subspace and the same retained singular values (``||S phi_i||``) as the
        thin SVD, to the Gram route's documented accuracy.
        """
        snapshots = snapshots_with_spectrum(mild_spectrum, n_samples)
        basis = compute_pod_basis(snapshots, rank, route=BasisRoute.GRAM)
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

    @pytest.mark.parametrize("route", [BasisRoute.GRAM, BasisRoute.GRAM_UNORTHOGONALIZED])
    def test_ill_conditioned_more_samples_than_dofs_raises(
        self,
        snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
        ill_spectrum: list[float],
        route: BasisRoute,
    ) -> None:
        """``N > n_dofs`` uses the same accuracy guard; the refusal names the route that ran."""
        snapshots = snapshots_with_spectrum(ill_spectrum, 300)
        with pytest.raises(ValueError, match=r"BasisRoute\.SVD") as refusal:
            compute_pod_basis(snapshots, 30, route=route)
        assert f"BasisRoute.{route.name}" in str(refusal.value)

    @pytest.mark.parametrize("route", [BasisRoute.GRAM, BasisRoute.GRAM_UNORTHOGONALIZED])
    def test_float32_gram_routes_are_refused(
        self, mild_snapshots: torch.Tensor, route: BasisRoute
    ) -> None:
        """float32 can never pass the Gram guard, so both Gram routes are refused up front."""
        snapshots = mild_snapshots.to(torch.float32)
        with pytest.raises(ValueError, match=r"BasisRoute\.SVD"):
            compute_pod_basis(snapshots, 10, route=route)

    def test_float32_svd_route_keeps_dtype(self, mild_snapshots: torch.Tensor) -> None:
        snapshots = mild_snapshots.to(torch.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            basis = compute_pod_basis(snapshots, 10, route=BasisRoute.SVD)
        assert basis.dtype == torch.float32
        reference = _svd_reference(snapshots, 10)
        assert _min_principal_cosine(basis, reference) >= 1.0 - 1e-5


class TestRouteDispatch:
    """Each route runs its own helper and nothing else: no mixed scheme."""

    @pytest.mark.parametrize(
        ("route", "calls"),
        [
            (BasisRoute.SVD, ["_svd_basis"]),
            (BasisRoute.GRAM, ["_gram_basis", "_cholesky_qr"]),
            (BasisRoute.GRAM_UNORTHOGONALIZED, ["_gram_basis"]),
        ],
    )
    def test_pod_route_calls_only_its_path(
        self,
        pod_route_calls: list[str],
        mild_snapshots: torch.Tensor,
        route: BasisRoute,
        calls: list[str],
    ) -> None:
        compute_pod_basis(mild_snapshots, 10, route=route)
        assert pod_route_calls == calls

    def test_default_pod_route_is_svd(
        self, pod_route_calls: list[str], poisson_snapshots: torch.Tensor
    ) -> None:
        assert DEFAULT_BASIS_ROUTE is BasisRoute.SVD
        compute_pod_basis(poisson_snapshots, rank=5)
        assert pod_route_calls == ["_svd_basis"]

    @pytest.mark.parametrize(
        ("route", "calls"),
        [
            (BasisRoute.SVD, ["_svd_basis"]),
            (BasisRoute.GRAM, ["_gram_unorthogonalized_ritz_basis", "_cholesky_qr"]),
            (BasisRoute.GRAM_UNORTHOGONALIZED, ["_gram_unorthogonalized_ritz_basis"]),
        ],
    )
    def test_ritz_route_calls_only_its_path(
        self,
        pod_route_calls: list[str],
        resolved_spectrum_snapshots: torch.Tensor,
        poisson_200: torch.Tensor,
        route: BasisRoute,
        calls: list[str],
    ) -> None:
        compute_ritz_basis(resolved_spectrum_snapshots, poisson_200, rank=3, route=route)
        assert pod_route_calls == calls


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
        """Modes with ``sigma / sigma_1`` above ``1e-3`` span the trial space.

        The spectrum is ``[1, 0.1, 1e-2, 5e-3, 1e-4, 1e-8]``: the first four pass the cutoff,
        the 1e-4 and 1e-8 directions do not and must not reach the Ritz vectors.
        """
        basis = compute_ritz_basis(graded_snapshots, poisson_200, rank=3, min_sigma_ratio=1e-3)
        _, _, vh = torch.linalg.svd(graded_snapshots, full_matrices=False)
        resolved = vh[:4].T
        assert torch.linalg.norm(basis - resolved @ (resolved.T @ basis)) < 1e-10

    @pytest.mark.parametrize("route", list(BasisRoute))
    def test_rank_above_trial_dimension_is_rejected(
        self, trial_limited_snapshots: torch.Tensor, poisson_200: torch.Tensor, route: BasisRoute
    ) -> None:
        """Only the three modes above ``1e-3`` form the trial space, so rank 4 is refused."""
        with pytest.raises(ValueError, match="trial space dimension"):
            compute_ritz_basis(
                trial_limited_snapshots, poisson_200, rank=4, route=route, min_sigma_ratio=1e-3
            )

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
        oracle = compute_ritz_basis(graded_snapshots, poisson_200, rank=3, min_sigma_ratio=1e-3)
        basis = compute_ritz_basis(
            graded_float32_snapshots, poisson_200, rank=3, min_sigma_ratio=1e-3
        )
        assert basis.dtype == torch.float32
        torch.testing.assert_close(
            _projector(basis.double()), _projector(oracle), atol=1e-4, rtol=0.0
        )


def _trial_dimension(snapshots: torch.Tensor, min_sigma_ratio: float) -> int:
    """Modes with ``sigma_i / sigma_1 > min_sigma_ratio``, from the thin SVD."""
    sigma = torch.linalg.svdvals(snapshots)
    return int((sigma > min_sigma_ratio * sigma[0]).sum())


def _subspace_distance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Sine of the largest principal angle between span(a) and span(b), both orthonormal."""
    return float(torch.linalg.matrix_norm(a - b @ (b.mT @ a), ord=2))


OLD_GRAM_CUT = 1.49e-3
"""The ``sigma_i / sigma_1`` below which the previous Gram-based Ritz trial space dropped modes."""

FLOOR_SUBSPACE_BOUND = 1e-2
"""Largest sine of the principal angle between the Gram and SVD trial spaces at the Gram floor.

Measured on the graded Gaussian set (64 snapshots, 900 dofs) at ``_GRAM_MIN_SIGMA_RATIO``:
4.4e-3. The Gram eigenvectors of the last kept mode carry about ``eps / q`` = 0.02 error
(``q`` its eigenvalue ratio, 1e-14), and the Cholesky-QR step restores orthonormality but not
direction, so the bound keeps a margin above that measurement.
"""

MODERATE_SUBSPACE_BOUND = 1e-8
"""Largest sine of the principal angle between the two trial spaces at ``min_sigma_ratio=1e-4``.

Measured on the same set at that cutoff (19 modes): 5.9e-10, the ``eps / q`` scaling with
``q = 1e-8``.
"""

ORTHONORMAL_BOUND = 1e-12
"""Largest ``|Z^T Z - I|`` entry accepted from the Gram route's Ritz basis."""


class TestRitzGraded:
    """Ritz trial spaces on the graded Gaussian set: the cutoff is exercised there."""

    def test_svd_trial_space_exceeds_the_old_gram_cut(
        self, graded_gaussian_snapshots: torch.Tensor, laplacian_2d: torch.Tensor
    ) -> None:
        svd_floor = max(graded_gaussian_snapshots.shape) * torch.finfo(torch.float64).eps
        assert _trial_dimension(graded_gaussian_snapshots, OLD_GRAM_CUT) < _trial_dimension(
            graded_gaussian_snapshots, svd_floor
        )
        basis = compute_ritz_basis(
            graded_gaussian_snapshots, laplacian_2d, rank=16, route=BasisRoute.SVD
        )
        assert basis.shape == (laplacian_2d.shape[0], 16)

    @pytest.mark.parametrize(
        ("min_sigma_ratio", "bound"),
        [(_GRAM_MIN_SIGMA_RATIO, FLOOR_SUBSPACE_BOUND), (1e-4, MODERATE_SUBSPACE_BOUND)],
        ids=["floor", "moderate_cutoff"],
    )
    def test_gram_trial_space_matches_svd_trial_space(
        self,
        graded_gaussian_snapshots: torch.Tensor,
        laplacian_2d: torch.Tensor,
        min_sigma_ratio: float,
        bound: float,
    ) -> None:
        """Ritz vectors at full trial dimension span the same space under both routes."""
        trial = _trial_dimension(graded_gaussian_snapshots, min_sigma_ratio)
        svd = compute_ritz_basis(
            graded_gaussian_snapshots,
            laplacian_2d,
            rank=trial,
            route=BasisRoute.SVD,
            min_sigma_ratio=min_sigma_ratio,
        )
        gram = compute_ritz_basis(
            graded_gaussian_snapshots,
            laplacian_2d,
            rank=trial,
            route=BasisRoute.GRAM,
            min_sigma_ratio=min_sigma_ratio,
        )
        assert _subspace_distance(gram, svd) <= bound
        torch.testing.assert_close(
            gram.T @ gram, torch.eye(trial, dtype=gram.dtype), atol=ORTHONORMAL_BOUND, rtol=0.0
        )

    @pytest.mark.parametrize(
        ("route", "min_sigma_ratio"),
        [
            (BasisRoute.GRAM, 1e-8),
            (BasisRoute.GRAM_UNORTHOGONALIZED, 1e-8),
            (BasisRoute.SVD, 1e-14),
            (BasisRoute.GRAM, 1.0),
            (BasisRoute.GRAM_UNORTHOGONALIZED, 1.0),
            (BasisRoute.SVD, 1.0),
        ],
    )
    def test_min_sigma_ratio_outside_the_route_range_is_rejected(
        self,
        graded_gaussian_snapshots: torch.Tensor,
        laplacian_2d: torch.Tensor,
        route: BasisRoute,
        min_sigma_ratio: float,
    ) -> None:
        with pytest.raises(ValueError, match="min_sigma_ratio"):
            compute_ritz_basis(
                graded_gaussian_snapshots,
                laplacian_2d,
                rank=3,
                route=route,
                min_sigma_ratio=min_sigma_ratio,
            )


class TestRitzRouteAgreement:
    def test_routes_span_the_same_space_on_well_conditioned_snapshots(
        self, random_rhs_snapshots: torch.Tensor, laplacian_2d: torch.Tensor
    ) -> None:
        rank = random_rhs_snapshots.shape[0]
        svd = compute_ritz_basis(
            random_rhs_snapshots, laplacian_2d, rank=rank, route=BasisRoute.SVD
        )
        gram = compute_ritz_basis(
            random_rhs_snapshots, laplacian_2d, rank=rank, route=BasisRoute.GRAM
        )
        assert _subspace_distance(gram, svd) <= 1e-12

    def test_unorthogonalized_route_spans_the_gram_trial_space(
        self, random_rhs_snapshots: torch.Tensor, laplacian_2d: torch.Tensor
    ) -> None:
        """Without the Cholesky-QR pass the Ritz vectors still span the same trial space.

        ``Z = Q Y`` with ``Y`` square and invertible, so ``span(Z) = span(Q)``; the QR factor
        of ``Z`` is an orthonormal basis of that span for the distance test.
        """
        rank = random_rhs_snapshots.shape[0]
        gram = compute_ritz_basis(
            random_rhs_snapshots, laplacian_2d, rank=rank, route=BasisRoute.GRAM
        )
        unorthogonalized = compute_ritz_basis(
            random_rhs_snapshots,
            laplacian_2d,
            rank=rank,
            route=BasisRoute.GRAM_UNORTHOGONALIZED,
        )
        span = torch.linalg.qr(unorthogonalized).Q
        assert _subspace_distance(span, gram) <= 1e-12

    def test_unorthogonalized_route_loses_orthonormality_on_graded_set(
        self, graded_gaussian_snapshots: torch.Tensor, laplacian_2d: torch.Tensor
    ) -> None:
        """At the floor the bare Gram Ritz vectors are measurably non-orthonormal; the GRAM route is not."""
        trial = _trial_dimension(graded_gaussian_snapshots, _GRAM_MIN_SIGMA_RATIO)

        def orthonormality_error(route: BasisRoute) -> float:
            basis = compute_ritz_basis(
                graded_gaussian_snapshots,
                laplacian_2d,
                rank=trial,
                route=route,
                min_sigma_ratio=_GRAM_MIN_SIGMA_RATIO,
            )
            identity = torch.eye(trial, dtype=basis.dtype)
            return float(torch.linalg.matrix_norm(basis.mT @ basis - identity, ord=2))

        gram_error = orthonormality_error(BasisRoute.GRAM)
        unorthogonalized_error = orthonormality_error(BasisRoute.GRAM_UNORTHOGONALIZED)
        assert gram_error <= ORTHONORMAL_BOUND
        assert unorthogonalized_error > gram_error
        assert unorthogonalized_error > ORTHONORMAL_BOUND
