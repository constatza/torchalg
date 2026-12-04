"""POD and Ritz basis construction, each computed by one explicit route (SVD or Gram)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

import torch

from torchalg.utils.grad_mode import reject_autograd
from torchalg.utils.validation import is_symmetric_within_rounding, projection_rounding_scale


class BasisRoute(StrEnum):
    """How a basis of the snapshot span is computed. A call runs one route only.

    ``SVD``: the thin SVD of the snapshots, truncated at the cutoff. It never squares the
    condition number of ``S``, so it is the accuracy reference. Cost: the most flops and the
    deepest chain of the three (``6 K k^2 + 20 k^3`` for POD).

    ``GRAM``: the eigendecomposition of the smaller Gram matrix, back-projected, then one
    Cholesky-QR pass. The columns are orthonormal to about ``eps``. Cost: the Gram product,
    ``eigh``, and the Cholesky-QR (``3 n r^2 + r^3 / 3``) on top. Accuracy: the Gram
    eigenvalues are accurate only to ``eps * lambda_max``, so a selected mode with
    ``lambda_k / lambda_1 = q`` is refused below ``eps / 1e-10``; the Cholesky-QR pass removes
    the ``eps / q`` loss of the eigenvectors. Measured in the basis-route study: the largest
    loss of orthonormality is 5.1e-14 over its 48 deflation cells, the full span included.

    ``GRAM_UNORTHOGONALIZED``: the same Gram eigenproblem and back-projection with no
    Cholesky-QR. It is the cheapest route. Its columns carry an error of about ``eps / q``, so
    they are not orthonormal. POD refuses it under the same guard as ``GRAM``. The Ritz trial
    space has floor ``_GRAM_MIN_SIGMA_RATIO`` and its Rayleigh-Ritz vectors are not orthonormal
    (see ``compute_ritz_basis``).

    Cost:
        ``W = 6 K k^2 + 20 k^3``, ``Q = O(V (n N + k^2))``, ``D = 60 k``, ``L = 1``, ``S = 1`` for
        ``SVD``, with ``N`` snapshots of ``n`` dofs, ``k = min(N, n)``, ``K = max(N, n)``, ``r``
        kept modes and ``V = 8`` bytes per ``float64``.

        Breakdown: ``GRAM``: ``W = 2 K k^2 + 9 k^3 + 2 n N r + 3 n r^2 + r^3 / 3`` (Gram product,
        ``eigh``, back-projection when ``N <= n``, Cholesky-QR), ``D = O(k + r)``, ``L = 5`` and ``S
        = 3`` (unverified). ``GRAM_UNORTHOGONALIZED``: the same without the Cholesky-QR terms, ``L =
        3`` and ``S = 2`` (unverified).

        Complexity: ``O(K k^2)`` time, ``O(n N + k^2)`` memory, for every route.

        Roofline: ``W/Q`` is about ``0.75 k`` flop per byte for ``SVD`` and ``0.25 k`` for
        the Gram routes (compute-bound from ``k`` of a few tens).

        Work-depth: ``W/D = K k / 10`` for ``SVD`` (bidiagonalization chain); the Gram
        routes are about three times shallower and cost a third to 0.4 of the flops.
    """

    SVD = "svd"
    GRAM = "gram"
    GRAM_UNORTHOGONALIZED = "gram_unorthogonalized"


DEFAULT_BASIS_ROUTE = BasisRoute.SVD
"""Route used when a caller names none. A timing study sets the final default; change it here."""


@dataclass(frozen=True, slots=True)
class FixedRank:
    """Keep exactly ``count`` modes."""

    count: int

    def __post_init__(self) -> None:
        """Refuse a count below 1."""
        if self.count < 1:
            raise ValueError(f"rank must be at least 1, got {self.count}")


@dataclass(frozen=True, slots=True)
class EnergyFraction:
    """Keep the fewest modes whose cumulative captured energy reaches ``threshold``."""

    threshold: float

    def __post_init__(self) -> None:
        """Refuse a threshold outside (0, 1]."""
        if not (0.0 < self.threshold <= 1.0):
            raise ValueError(f"rank as an energy threshold must be in (0, 1], got {self.threshold}")


type RankSpec = FixedRank | EnergyFraction
"""How many modes a POD basis keeps."""


@dataclass(frozen=True, slots=True)
class WeightedInnerProduct:
    """A validated SPD weight ``W`` of shape ``(n_dofs, n_dofs)``, strided or sparse CSR."""

    weight: torch.Tensor


type BasisMethod = BasisRoute | WeightedInnerProduct
"""The one way a POD basis is computed: a Euclidean route or the weighted QR/SVD fit."""


def _parse_rank(rank: float) -> RankSpec:
    """A float is an energy threshold, anything else a mode count."""
    return EnergyFraction(rank) if isinstance(rank, float) else FixedRank(rank)


def _parse_method(
    inner_product: torch.Tensor | None, route: BasisRoute, n_dofs: int
) -> BasisMethod:
    """Validate ``inner_product`` once; without one the Euclidean ``route`` applies."""
    if inner_product is None:
        return route
    if inner_product.layout not in (torch.strided, torch.sparse_csr):
        raise ValueError(
            "inner_product must be a strided or sparse CSR tensor, "
            f"got layout {inner_product.layout}"
        )
    if inner_product.shape != (n_dofs, n_dofs):
        raise ValueError(
            f"inner_product must have shape ({n_dofs}, {n_dofs}), got {tuple(inner_product.shape)}"
        )
    return WeightedInnerProduct(inner_product)


_GRAM_ORTHOGONALITY_TOLERANCE = 1e-10
"""Largest loss of orthonormality accepted from the Gram route's POD basis.

An eigenvalue of the smaller Gram matrix ``G`` (``S S^T`` or ``S^T S``) is only accurate to
``eps * lambda_max``, so a mode with ``lambda_k / lambda_max = q`` has subspace error (and,
after the back-projection of the ``S S^T`` case, orthonormality error) about ``eps / q``. The
POD Gram route refuses a selection whose smallest mode exceeds this bound; it never falls
back to the SVD.
"""

_GRAM_MIN_SIGMA_RATIO = 1e-7
"""Smallest ``sigma_i / sigma_1`` the Gram Ritz routes keep in their trial space.

Shared by ``GRAM`` and ``GRAM_UNORTHOGONALIZED``. At this ratio the eigenvalue ratio is
``lambda_i / lambda_1 = 1e-14``, about ``45 eps``: the back-projected direction then carries an
error of about ``eps / 1e-14 = 0.02``. ``GRAM`` absorbs that with one ``_cholesky_qr`` step.
``GRAM_UNORTHOGONALIZED`` keeps it, and the floor is what bounds that loss: at ``1e-8`` the
measured loss reaches 4 and deflated PCG loses up to 312 iterations. Below ``sqrt(eps)``, about
``1.5e-8``, the Gram eigenvalues are rounding noise and ``Q^T Q`` loses definiteness.
"""


def _span_relative_tolerance(snapshots: torch.Tensor) -> float:
    """``sigma_i / sigma_1`` at or below which a snapshot direction counts as rounding.

    ``max(N, n) eps``, the default ``rtol`` of ``torch.linalg.matrix_rank``: the singular
    values of an exactly rank-deficient ``S`` computed in floating point are of that size
    relative to ``sigma_1``, so the cutoff drops them and keeps every direction the data
    resolves.
    """
    return max(snapshots.shape) * torch.finfo(snapshots.dtype).eps


def _resolve_rank(singular_values: torch.Tensor, rank: RankSpec, max_rank: int) -> int:
    """Resolve a mode count from a fixed count or an energy-capture threshold.

    Args:
        singular_values (torch.Tensor): Singular values, descending (from
            ``torch.linalg.svd``, or the square roots of the Gram eigenvalues).
        rank (RankSpec): Fixed mode count, or minimum cumulative captured energy in (0, 1],
            e.g. 0.9999 - matches Nikolopoulos et al. 2024, §4.1: "r=8 ... over 99.99% of
            the variance".
        max_rank (int): Upper bound (``min(n_samples, n_dofs)``).

    Returns:
        int: Resolved mode count, clamped to ``max_rank`` for an energy threshold.

    Raises:
        ValueError: If a fixed count is below 1 or exceeds ``max_rank``.
    """
    match rank:
        case EnergyFraction(threshold):
            cumulative = torch.cumsum(singular_values.pow(2), dim=0)
            # Normalize by the last cumulative entry, not ``sum()``: the two add in different
            # orders, and an ulp gap keeps every ratio below 1.0, so ``rank=1.0`` would pick
            # up eps-level tail modes depending on the platform's summation order.
            cumulative = cumulative / cumulative[-1]
            resolved = int((cumulative < threshold).sum().item()) + 1
            return min(resolved, max_rank)
        case FixedRank(count):
            if count > max_rank:
                raise ValueError(
                    f"rank ({count}) cannot exceed min(n_samples, n_dofs) ({max_rank})"
                )
            return count
        case _:
            assert_never(rank)


type _ModeCount = Callable[[torch.Tensor], int]
"""Number of modes to keep, from the descending singular values of the snapshots."""


_GRAM_ROUTE_NAMES = "The Gram routes (BasisRoute.GRAM, BasisRoute.GRAM_UNORTHOGONALIZED)"


def _gram_refusal(detail: str) -> ValueError:
    """Refusal shared by the Gram routes; it always names the SVD, which never squares ``cond(S)``."""
    return ValueError(f"{_GRAM_ROUTE_NAMES}{detail}; use BasisRoute.SVD")


def _gram_eigenpairs(snapshots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigenpairs of the smaller Gram matrix, as ``sigma^2`` and their eigenvectors.

    ``N <= n``: ``eigh(S S^T)`` (``N x N``), whose eigenvectors are the left singular vectors.
    ``N > n``: ``eigh(S^T S)`` (``n x n``), whose eigenvectors are the right singular vectors,
    which are the modes themselves.

    Cost:
        ``N`` = snapshots, ``n`` = dofs, ``m = min(N, n)``, ``M = max(N, n)``, ``V = 8`` bytes
        per ``float64``. ``W = 2 M m^2`` (Gram GEMM, one multiply-add per term; using the
        symmetry of the Gram matrix would halve it) ``+ ~9 m^3`` (``eigh`` with eigenvectors).
        ``Q = O(V (n N + m^2))``. ``D = O(m)``: the tridiagonalization in ``eigh`` is a chain
        of about a third the length of the SVD's bidiagonalization chain, plus
        ``ceil(log2 M) + 1`` per GEMM. ``L = O(1)`` and ``S = O(1)``.

    Args:
        snapshots (torch.Tensor): Snapshot matrix, shape ``(N, n)``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``sigma^2`` in descending order, shape ``(m,)``, and
            the matching eigenvectors as columns, shape ``(m, m)``.

    Raises:
        ValueError: If the dtype is too coarse for the Gram matrix (its eigenvalues would
            carry an error above ``_GRAM_ORTHOGONALITY_TOLERANCE``, float32 included).
    """
    if torch.finfo(snapshots.dtype).eps >= _GRAM_ORTHOGONALITY_TOLERANCE:
        raise _gram_refusal(
            f" cannot resolve {snapshots.dtype} snapshots (eps is not below "
            f"{_GRAM_ORTHOGONALITY_TOLERANCE:g})"
        )
    n_samples, n_dofs = snapshots.shape
    gram = snapshots @ snapshots.mT if n_samples <= n_dofs else snapshots.mT @ snapshots
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)  # ascending
    return eigenvalues.flip(0).clamp_min(0.0), eigenvectors.flip(1)


def _gram_modes(
    snapshots: torch.Tensor, energy: torch.Tensor, vectors: torch.Tensor, count: int
) -> torch.Tensor:
    """The leading ``count`` Gram eigenvectors as an ``(n, count)`` basis of span(S).

    ``N <= n``: each eigenvector ``u_i`` back-projects to ``phi_i = S^T u_i / sigma_i``. ``N > n``:
    the eigenvectors are the modes already. Columns are orthonormal only to the Gram accuracy
    ``eps / q``, where ``q`` is the eigenvalue ratio of the last kept mode.

    Cost:
        ``2 n N count`` flops for the back-projection when ``N <= n``; no flops otherwise.

    Args:
        snapshots (torch.Tensor): Snapshot matrix, shape ``(N, n)``.
        energy (torch.Tensor): Descending ``sigma^2`` from ``_gram_eigenpairs``.
        vectors (torch.Tensor): Matching eigenvectors from ``_gram_eigenpairs``.
        count (int): Number of modes to keep.

    Returns:
        torch.Tensor: Basis ``(n, count)``, contiguous.
    """
    leading = vectors[:, :count]
    if snapshots.shape[0] > snapshots.shape[1]:
        return leading.contiguous()
    # Scale the (N, k) factor, not the (n, k) result: u_i / sigma_i, then project onto S.
    scaled = leading / energy[:count].sqrt()
    return (snapshots.mT @ scaled).contiguous()


def _gram_basis(snapshots: torch.Tensor, mode_count: _ModeCount) -> torch.Tensor:
    """POD basis from the Gram eigenproblem, refused when its modes are too small to trust.

    Cost:
        ``W = 2 M m^2 + 9 m^3 + 2 n N r`` (``N <= n``), ``Q = O(V (n N + m^2))``,
        ``D = O(m)`` (the ``eigh`` chain), ``L = O(1)``, ``S = 2`` (the rank resolution and the
        accuracy test each read one value), with ``M``, ``m``, ``N``, ``n`` as in
        ``_gram_eigenpairs`` and ``r`` the kept modes.

        Complexity: ``O(M m^2 + n N r)`` time, ``O(n N + m^2)`` memory.

        Roofline: the Gram GEMM has ``W/Q`` of about ``m / 16`` flops per byte, so it is
        compute-bound from ``m`` of a few tens; the back-projection is memory-bound.

        Work-depth: ``W/D`` is large in the GEMMs and lowest in ``eigh``'s chain, which
        bounds the parallel speed-up of the fit.

    Args:
        snapshots (torch.Tensor): Snapshot matrix, shape ``(N, n)``.
        mode_count (Callable[[torch.Tensor], int]): Modes kept, from the singular values.

    Returns:
        torch.Tensor: Basis ``(n, k)`` spanning the leading modes, with orthonormal columns
            to the Gram accuracy.

    Raises:
        ValueError: If the last selected mode is too small relative to the leading one for
            squared conditioning to be safe (or the snapshots are zero or non-finite). The
            message names ``BasisRoute.SVD``, the route that never squares the conditioning.
    """
    energy, vectors = _gram_eigenpairs(snapshots)
    resolved_rank = mode_count(energy.sqrt())
    smallest_ratio = torch.finfo(snapshots.dtype).eps / _GRAM_ORTHOGONALITY_TOLERANCE
    if not energy[resolved_rank - 1] > smallest_ratio * energy[0]:
        raise _gram_refusal(
            ": the selected modes are too small for the Gram eigenproblem's "
            f"squared conditioning in {snapshots.dtype} (or the snapshots are zero or "
            "non-finite)"
        )
    return _gram_modes(snapshots, energy, vectors, resolved_rank)


def _cholesky_qr(q: torch.Tensor) -> torch.Tensor:
    """One Cholesky-QR pass: ``Q R^-1`` with ``R`` the upper Cholesky factor of ``Q^T Q``.

    For a nearly orthonormal ``Q`` (``||Q^T Q - I||`` well below one) the result has orthonormal
    columns to about ``eps`` and spans the same space. Raises rather than falls back when
    ``Q^T Q`` is not positive definite, i.e. the columns are numerically dependent.

    Cost:
        ``W = 2 n r^2`` (``Q^T Q``) ``+ r^3 / 3`` (Cholesky) ``+ n r^2`` (triangular solve);
        ``D = O(r)`` (the Cholesky chain), ``L = 2`` library calls, ``S = 1`` (the Cholesky
        failure check, a host read).

    Args:
        q (torch.Tensor): Basis ``(n, r)``.

    Returns:
        torch.Tensor: Basis ``(n, r)`` with orthonormal columns, contiguous.

    Raises:
        torch.linalg.LinAlgError: If ``Q^T Q`` is not positive definite.
    """
    upper = torch.linalg.cholesky(q.mT @ q, upper=True)
    return torch.linalg.solve_triangular(upper, q, upper=True, left=False).contiguous()


def _gram_unorthogonalized_ritz_basis(
    snapshots: torch.Tensor, mode_count: _ModeCount
) -> torch.Tensor:
    """Ritz trial directions from the Gram eigenproblem, without re-orthonormalisation.

    Each column is a combination of snapshots, so the span is exact. The columns are not
    orthonormal: they carry the ``eps / q`` loss of the Gram eigenvectors, where ``q`` is the
    eigenvalue ratio of the last kept direction (about ``0.02`` at the floor).

    Cost:
        ``W = 2 M m^2 + 9 m^3`` (``_gram_eigenpairs``) ``+ 2 n N r`` (back-projection, ``N <= n``).
        ``Q = O(V (n N + m^2))``, ``D = O(m)`` (the ``eigh`` chain), ``L = O(1)``, ``S = O(1)``.

    Args:
        snapshots (torch.Tensor): Snapshot ensemble, shape ``(N, n)``.
        mode_count (Callable[[torch.Tensor], int]): Directions kept, from the singular values.

    Returns:
        torch.Tensor: Basis ``(n, r)`` with full column rank inside span(S), not orthonormal.
    """
    energy, vectors = _gram_eigenpairs(snapshots)
    count = mode_count(energy.sqrt())
    return _gram_modes(snapshots, energy, vectors, count)


def _svd_basis(snapshots: torch.Tensor, mode_count: _ModeCount) -> torch.Tensor:
    """POD basis from the thin SVD of the snapshots, the route that never squares ``cond(S)``.

    Args:
        snapshots (torch.Tensor): Snapshot matrix, shape ``(N, n)``.
        mode_count (Callable[[torch.Tensor], int]): Modes kept, from the singular values.

    Returns:
        torch.Tensor: Basis ``(n, k)`` with orthonormal columns.
    """
    # SVD of S^T: the same triplets with the right singular vectors as the left factor, and
    # the transposed input is a view, so the factorisation runs 2.7-5x faster than on S.
    u, s, _ = torch.linalg.svd(snapshots.mT, full_matrices=False)  # u: (n, max_rank)
    resolved_rank = mode_count(s)
    # Contiguous copy, not a view of the factor: transfers multiply by it every cycle
    # (1.4-3x faster than the view) and the rest of ``u`` is released.
    return u[:, :resolved_rank].contiguous()  # (n, r), orthonormal columns


def _route_basis(
    snapshots: torch.Tensor,
    mode_count: _ModeCount,
    route: BasisRoute,
    gram: Callable[[torch.Tensor, _ModeCount], torch.Tensor],
) -> torch.Tensor:
    """Run the one named route; ``gram`` is that caller's (unorthogonalized) Gram basis.

    ``SVD`` and ``GRAM_UNORTHOGONALIZED`` return the factor as is; ``GRAM`` adds one
    Cholesky-QR pass. No route runs a second time.
    """
    match route:
        case BasisRoute.SVD:
            return _svd_basis(snapshots, mode_count)
        case BasisRoute.GRAM:
            return _cholesky_qr(gram(snapshots, mode_count))
        case BasisRoute.GRAM_UNORTHOGONALIZED:
            return gram(snapshots, mode_count)
        case _:
            assert_never(route)


def _euclidean_basis(
    snapshots: torch.Tensor, mode_count: _ModeCount, route: BasisRoute
) -> torch.Tensor:
    """Leading Euclidean modes by the named route, the Gram routes guarded.

    Args:
        snapshots (torch.Tensor): Snapshot matrix, shape ``(N, n)``.
        mode_count (Callable[[torch.Tensor], int]): Modes kept, from the singular values.
        route (BasisRoute): The one route to run.

    Returns:
        torch.Tensor: Basis ``(n, k)`` with orthonormal columns.
    """
    return _route_basis(snapshots, mode_count, route, _gram_basis)


def _sigma_ratio_floor(route: BasisRoute, snapshots: torch.Tensor) -> float:
    """Smallest ``sigma_i / sigma_1`` a Ritz trial space of this route may keep."""
    match route:
        case BasisRoute.SVD:
            return _span_relative_tolerance(snapshots)
        case BasisRoute.GRAM | BasisRoute.GRAM_UNORTHOGONALIZED:
            return _GRAM_MIN_SIGMA_RATIO
        case _:
            assert_never(route)


def _ritz_trial_basis(
    snapshots: torch.Tensor, route: BasisRoute, min_sigma_ratio: float
) -> torch.Tensor:
    """Directions of span(S) above ``min_sigma_ratio``, by one route.

    Orthonormal for ``SVD`` and ``GRAM``; for ``GRAM_UNORTHOGONALIZED`` only full column rank.
    """

    def mode_count(sigma: torch.Tensor) -> int:
        return int((sigma > min_sigma_ratio * sigma[0]).sum()) if sigma[0] > 0.0 else 0

    return _route_basis(snapshots, mode_count, route, _gram_unorthogonalized_ritz_basis)


def _scale_rows(snapshots: torch.Tensor, row_scales: torch.Tensor) -> torch.Tensor:
    """``row_scales[:, None] * snapshots``, with the scales cast to the snapshots' dtype."""
    n_samples = snapshots.shape[0]
    if row_scales.shape != (n_samples,):
        raise ValueError(
            f"row_scales must have shape ({n_samples},), got {tuple(row_scales.shape)}"
        )
    return snapshots * row_scales.to(dtype=snapshots.dtype).unsqueeze(-1)


def _weighted_basis(
    snapshots: torch.Tensor, inner_product: WeightedInnerProduct, mode_count: _ModeCount
) -> torch.Tensor:
    """``W``-orthonormal POD basis from the thin QR of ``S^T`` and a ``k x k`` SVD.

    Raises:
        ValueError: If ``W`` is not symmetric on the snapshot span.
        torch.linalg.LinAlgError: If ``W`` is not positive definite on the snapshot span.
    """
    weight = inner_product.weight.to(device=snapshots.device, dtype=snapshots.dtype)
    q, r = torch.linalg.qr(snapshots.mT)  # S^T = Q R; Q: (n_dofs, k), R: (k, n_samples)
    projected = q.mT @ (weight @ q)  # B = Q^T W Q, (k, k)
    # Cholesky reads only the lower triangle, so an asymmetric W would be accepted silently.
    if not is_symmetric_within_rounding(projected, projection_rounding_scale(weight, q)):
        raise ValueError("inner_product must be symmetric")
    factor = torch.linalg.cholesky(projected)  # B = C C^T
    _, s, zh = torch.linalg.svd(r.mT @ factor, full_matrices=False)  # R^T C = U S Z^T
    resolved_rank = mode_count(s)
    # Phi_r = Q C^{-T} Z_r: W-orthonormal columns. Row-major like the Euclidean branch,
    # since transfers multiply by it every cycle.
    coefficients = torch.linalg.solve_triangular(factor.mT, zh[:resolved_rank].mT, upper=True)
    return (q @ coefficients).contiguous()  # (n_dofs, r)


def compute_pod_basis(
    snapshots: torch.Tensor,
    rank: float,
    dtype: torch.dtype | None = None,
    row_scales: torch.Tensor | None = None,
    inner_product: torch.Tensor | None = None,
    route: BasisRoute = DEFAULT_BASIS_ROUTE,
) -> torch.Tensor:
    """Build a truncated POD basis from a snapshot ensemble (snapshot method).

    Implements the reduced-basis construction of Nikolopoulos et al. (2024),
    §3.3, eq. 26-27. The unweighted basis is computed by exactly one route, named by
    ``route`` and never mixed with the other:

    - ``BasisRoute.SVD`` (default): the thin SVD of ``S``, which computes all
      ``min(n_samples, n_dofs)`` triplets although only the leading ``r`` are kept. It never
      squares the condition number of ``S``.
    - ``BasisRoute.GRAM``: the eigendecomposition of the smaller Gram matrix, ``S S^T`` when
      ``n_samples <= n_dofs`` and ``S^T S`` otherwise, followed by one Cholesky-QR pass that
      makes the columns orthonormal to about ``eps``. That is a third to 0.4 of the flops of
      the SVD and about three times shallower, but it squares the condition number: an
      eigenvalue is accurate only to ``eps * lambda_max``. The selected modes must keep the
      smallest ``sigma_r^2 / sigma_1^2`` above ``eps / 1e-10`` (``_GRAM_ORTHOGONALITY_TOLERANCE``),
      otherwise a ``ValueError`` names ``BasisRoute.SVD``. Float32 is always refused, since the
      bound cannot hold there. A refusal never falls back to the SVD.
    - ``BasisRoute.GRAM_UNORTHOGONALIZED``: the same Gram eigenproblem and guard without the
      Cholesky-QR pass. Cheapest of the three; its columns carry an error of about ``eps / q``
      (``q`` the eigenvalue ratio of the last kept mode), so they are orthonormal only to the
      Gram accuracy.

    All routes span the same subspace and select the same mode count to rounding; only the
    signs and the basis of a degenerate (repeated-``sigma``) eigenspace may differ. The
    weighted basis (``inner_product``) always uses its own thin QR and small SVD, so ``route``
    applies to the unweighted basis only.

    Unlike the reference (``neuralls.domain.solver``), this port has no
    numpy in/out boundary: ``torch.linalg.svd`` was always an internal
    implementation detail in the reference too (it converted numpy -> torch
    -> numpy purely to cross the array-library boundary shared by the rest
    of that codebase), so removing the boundary is a pure simplification,
    not a behavior change. Two consequences of dropping that boundary:

    - **dtype**: still preserves the caller's input dtype by default (the
      reference's deliberate choice, called out explicitly in its own
      docstring) - unlike the rest of ``torchalg``'s solver stack, which
      defaults to ``float64`` throughout. ``dtype`` remains an explicit
      opt-in override, not a forced upcast.
    - **device**: the reference hardcoded ``device="cpu"`` because crossing
      the numpy boundary required picking *some* device to land the
      intermediate torch tensor on. With that boundary gone, there is
      nothing left to hardcode: ``snapshots`` is already a ``torch.Tensor``
      wherever the caller put it, and the SVD (and the returned basis)
      simply run on that same device - preserved implicitly, exactly like
      dtype, with no separate ``device`` parameter needed.

    Cost:
        ``W = 6 K k^2 + 20 k^3``, ``Q = O(V (n N + k^2))``, ``D = 60 k`` (the bidiagonalization
        chain), ``L = 1``, ``S = 1`` for the unweighted SVD route, with ``N = n_samples``, ``n =
        n_dofs``, ``k = min(N, n)``, ``K = max(N, n)``, ``r`` retained modes and ``V = 8`` bytes per
        ``float64``.

        Breakdown: The recorder counts the SVD as ``22 K k^2`` flops, not the Golub-Van Loan ``6 K
        k^2 + 20 k^3``. Unweighted Gram route: ``W = 2 K k^2 + 9 k^3`` plus ``2 n N r`` for the
        back-projection when ``N <= n``, plus ``3 n r^2 + r^3 / 3`` for the Cholesky-QR pass; ``S =
        3`` and ``L = 5`` (unverified); see ``_gram_basis`` for ``Q``, ``D`` and the roofline. The
        unorthogonalized Gram route is the same without the Cholesky-QR term. Weighted
        (``inner_product``): ``W = O(n k^2 + k nnz(W))``, ``D = O(k)`` (the thin QR and the ``k x
        k`` factorizations are chains over ``k``). Fitting is offline, once per family of matrices,
        and is the dominant offline flop term when ``k`` is large because it grows as ``K k^2``.

        Complexity: ``O(K k^2)`` time, ``O(n N + k^2)`` memory.

        Roofline: ``W/Q`` is large for every route (``O(k)`` flops per byte), so the fit is
        compute-bound; the flop count, not the traffic, is the cost.

        Work-depth: ``W/D`` is large in the BLAS3 stages, bounded by the factorization
        chain (``D = O(k)``).

    Args:
        snapshots (torch.Tensor): Solution snapshot ensemble, shape
            (n_samples, n_dofs) - one row per high-fidelity solution vector.
        rank (int | float): Either a fixed number of POD modes to retain
            (int, largest singular values first), or a minimum fraction of
            cumulative captured energy to retain (float in (0, 1] - e.g.
            0.9999 retains the smallest r with sum(sigma_1^2..sigma_r^2) /
            sum(sigma_i^2) >= rank, matching how the paper itself selects r).
        dtype (torch.dtype | None): Target dtype for the SVD. Defaults to
            ``snapshots.dtype`` - the caller's own precision is preserved
            unless an explicit override is given.
        row_scales (torch.Tensor | None): Optional per-snapshot scale,
            shape (n_samples,). When given, each row is multiplied by its
            scale before the SVD: ``snapshots' = row_scales[:, None] *
            snapshots``, so ``snapshots'^T snapshots' = sum_k
            row_scales_k^2 e_k e_k^T`` - a weighted covariance - without
            changing the SVD's (Euclidean) inner product. ``None`` (default)
            reproduces the unweighted basis exactly. See
            ``preconditioners.implementations.pod.weighting`` for schemes
            that compute this vector (raw/L2/A-normalized,
            smoother-persistence).
        inner_product (torch.Tensor | None): Optional SPD weight ``W``, shape
            (n_dofs, n_dofs), strided or sparse CSR. When given, POD minimizes the
            snapshot projection error in the ``W``-norm instead of the Euclidean norm
            (``W = A`` is energy-weighted POD). ``W`` enters only through ``W @ Q``,
            where ``S^T = Q R`` is the thin QR of the (row-scaled) snapshots: with
            ``B = Q^T W Q = C C^T`` (Cholesky) and ``svd(R^T C) = U Sigma Z^T``,
            ``S W S^T = (R^T C)(R^T C)^T``, so ``Sigma`` are exactly the
            ``W``-weighted singular values, and the modes ``Phi_r = Q C^{-T} Z_r``
            satisfy ``Phi_r^T W Phi_r = I``. The modes lie in the snapshot span, as
            weighted POD modes always do, so no ``n_dofs x n_dofs`` factorization is
            needed: ``O(n_dofs * k^2 + k * nnz(W))`` time and ``O(n_dofs * k)``
            memory for ``k = min(n_samples, n_dofs)``, and no Gram matrix squares the
            condition number. ``B`` is positive definite whenever ``W`` is, even for
            rank-deficient snapshots, since ``Q`` is orthonormal. The singular values,
            and so an energy-threshold ``rank``, are those of the weighted problem, so a
            threshold tuned for the Euclidean basis does not carry over. ``None``
            (default) keeps the Euclidean basis exactly.
        route (BasisRoute): Route of the unweighted basis; ignored when ``inner_product`` is
            given. Defaults to ``DEFAULT_BASIS_ROUTE``.

    Returns:
        torch.Tensor: POD basis Phi_r, shape (n_dofs, r), in the resolved
            dtype, on the same device as ``snapshots``. Orthonormal columns for ``SVD`` and
            ``GRAM``; for ``GRAM_UNORTHOGONALIZED`` orthonormal only to the Gram accuracy.

    Raises:
        ValueError: If ``rank`` is a float outside (0, 1], an int exceeding
            ``min(n_samples, n_dofs)``, ``row_scales`` has a length other
            than ``n_samples``, ``inner_product`` is not an ``(n_dofs, n_dofs)``
            strided or sparse-CSR matrix that is symmetric on the snapshot span, or
            ``route`` is ``BasisRoute.GRAM`` and the Gram route cannot resolve the snapshots
            (its message names ``BasisRoute.SVD``).
        torch.linalg.LinAlgError: If ``inner_product`` is not positive definite on
            the snapshot span.

    References:
        - Nikolopoulos, S., Kalogeris, I., Papadopoulos, V., & Stavroulakis, G.
          (2024). AI-enhanced iterative solvers for accelerating the solution of
          large-scale parametrized systems. International Journal for Numerical
          Methods in Engineering, 125(2), e7372. doi:10.1002/nme.7372 (preprint
          arXiv:2207.02543, 2022).
    """
    reject_autograd(snapshots)
    n_samples, n_dofs = snapshots.shape
    max_rank = min(n_samples, n_dofs)

    snapshots_t = snapshots if dtype is None else snapshots.to(dtype=dtype)
    if row_scales is not None:
        snapshots_t = _scale_rows(snapshots_t, row_scales)

    method = _parse_method(inner_product, route, n_dofs)
    rank_spec = _parse_rank(rank)

    def mode_count(singular_values: torch.Tensor) -> int:
        return _resolve_rank(singular_values, rank_spec, max_rank)

    match method:
        case WeightedInnerProduct():
            return _weighted_basis(snapshots_t, method, mode_count)
        case BasisRoute():
            return _euclidean_basis(snapshots_t, mode_count, method)
        case _:
            assert_never(method)


def compute_ritz_basis(
    snapshots: torch.Tensor,
    matrix: torch.Tensor,
    rank: int,
    route: BasisRoute = DEFAULT_BASIS_ROUTE,
    min_sigma_ratio: float | None = None,
) -> torch.Tensor:
    """Ritz basis: the ``rank`` smallest Ritz vectors of ``matrix`` on the snapshot trial space.

    The trial space is the leading orthonormal directions of span(S) whose singular value
    exceeds ``min_sigma_ratio`` times the leading one, ``sigma_i / sigma_1 > min_sigma_ratio``.
    A caller sets the cutoff; ``None`` takes the route's floor, the smallest value that route
    resolves. The route runs alone and each has its own trial space:

    - ``BasisRoute.SVD``: the thin SVD of ``S``. Floor ``max(N, n) eps``, the rounding level
      of the singular values of an exactly rank-deficient ``S``, so the cutoff keeps every
      direction the data resolves. Duplicated or zero rows add no direction outside span(S).
    - ``BasisRoute.GRAM``: the eigenvectors of the smaller Gram matrix, back-projected and
      re-orthonormalised by one Cholesky-QR pass. Floor ``_GRAM_MIN_SIGMA_RATIO`` (``1e-7``).
      Each column is a combination of snapshots, so the span is exact; the re-orthonormalisation
      removes the ``eps / q`` loss of the Gram eigenvectors. The span error also scales with
      the gap ``sigma_k - sigma_{k+1}`` of the kept modes, not only with ``sigma_k / sigma_1``.
    - ``BasisRoute.GRAM_UNORTHOGONALIZED``: the same back-projected Gram eigenvectors with no
      Cholesky-QR pass. Same floor and span. The columns are not orthonormal: their Gram matrix
      deviates from the identity by about ``eps / q``: measured ``1.8e-3`` at the floor on the
      graded set (``GRAM``: ``4e-15``), and the trial space has full column rank only. Below the
      floor, at ``1e-8``, the measured deviation reaches 4 and deflated PCG loses up to 312
      iterations, so the floor is not lowered for this route.

    Raising ``min_sigma_ratio`` drops the weakest directions, trading trial dimension for a
    smaller, better-resolved basis; the route floors bound how far the cutoff can go down.

    The projected matrix ``H = Q^T A Q`` is eigendecomposed and the eigenvectors ``Y_c`` of its
    ``rank`` smallest eigenvalues are kept: ``Z = Q Y_c``. Where POD keeps the directions of
    largest snapshot energy, this keeps the snapshot-space approximations of the lowest
    eigenmodes of ``A``, the modes a coarse space or a deflation space must hold (Iwashita
    2023). When the snapshots span the whole space the result is the ``rank`` smallest
    eigenvectors of ``A``.

    For ``SVD`` and ``GRAM``, ``Q`` is orthonormal, so ``Z`` has orthonormal columns and
    ``Z^T A Z`` is diagonal with the Ritz values. For ``GRAM_UNORTHOGONALIZED``, ``Q`` is not
    orthonormal and ``H`` is still ``Q^T A Q`` with no ``Q^T Q`` correction. ``Z`` then spans a
    subspace of span(S) with full column rank, but its columns are not orthonormal and
    ``Z^T A Z`` is only approximately diagonal. The route is kept because it matched the
    iteration counts of ``GRAM`` on every measured cell.

    Cost:
        ``W = 2 z r + 2 n r^2 + 9 r^3 + 2 n r c`` plus the route's basis term, ``Q = O(V (n N + m^2
        + z + n r))``, ``D = O(r)`` plus the route's chain, ``L = O(1)`` and ``S = 4`` (unverified:
        the finiteness and zero tests, the trial dimension and the symmetry test), with ``N``
        snapshots, ``n`` dofs, ``z = nnz(A)`` (``n^2`` dense), ``K = max(N, n)``, ``m = min(N, n)``,
        ``r`` the trial dimension (``r <= m``), ``c = rank`` and ``V = 8`` bytes per ``float64``.
        The common terms are ``A Q`` and ``Q^T (A Q)``, the ``eigh`` of ``H`` and ``Q Y_c``.

        Breakdown: Basis term: SVD route ``6 K m^2 + 20 m^3`` with ``D = 60 m``; Gram family ``2 K
        m^2 + 9 m^3 + 2 n N r`` (the back-projection, ``N <= n`` only) with ``D = O(m)`` (the
        ``eigh`` chain); ``GRAM`` adds ``2 n r^2 + r^3 / 3`` (Cholesky-QR, see ``_cholesky_qr``) and
        an ``O(r)`` chain, ``GRAM_UNORTHOGONALIZED`` adds nothing. Snapshot generation is offline.

        Complexity: ``O(K m^2 + z r + n r^2)`` time, ``O(n N + n r + z)`` memory.

        Roofline: compute-bound (``W/Q`` grows with ``m`` and ``r``, as for
        ``compute_pod_basis``), except ``A Q`` at 0.2 flop per byte.

        Work-depth: ``W/D`` is large in the BLAS3 stages, bounded by the ``eigh`` chain
        (``D = O(r)``) and the SVD's chain on the SVD route.

    Args:
        snapshots (torch.Tensor): Snapshot ensemble, shape ``(N, n)``; any row rank.
        matrix (torch.Tensor): SPD matrix ``A``, strided or sparse CSR, shape ``(n, n)``.
            Cast to the snapshots' dtype and device.
        rank (int): Number of Ritz vectors kept, ``1 <= rank <= dim`` of the trial space.
        route (BasisRoute): Route of the trial basis. Defaults to ``DEFAULT_BASIS_ROUTE``.
        min_sigma_ratio (float | None): Trial-space cutoff on ``sigma_i / sigma_1``, in
            ``[floor, 1)`` for the route's floor. ``None`` uses the floor.

    Returns:
        torch.Tensor: ``Z``, shape ``(n, rank)``, ordered by ascending Ritz value. For ``SVD``
            and ``GRAM`` the columns are orthonormal inside span(S); for
            ``GRAM_UNORTHOGONALIZED`` they have full column rank inside span(S) but are not
            orthonormal (see above).

    Raises:
        ValueError: If ``rank`` is outside ``[1, min(N, n)]``, the snapshots are zero or
            non-finite, ``min_sigma_ratio`` is outside the route's ``[floor, 1)``, ``rank``
            exceeds the trial space dimension, ``matrix`` is not symmetric on the trial space,
            or a Gram route cannot take the snapshot dtype.
        torch.linalg.LinAlgError: If the ``GRAM`` route's Cholesky-QR finds the trial columns
            dependent.

    References:
        - Iwashita (2023): Ritz selection of a data-driven coarse space.
        - Saad, Y. (2011). Numerical Methods for Large Eigenvalue Problems, 2nd ed.
          SIAM (the Rayleigh-Ritz procedure).
    """
    reject_autograd(snapshots, matrix)
    min_sigma_ratio = _validated_min_sigma_ratio(snapshots, rank, route, min_sigma_ratio)
    matrix = matrix.to(device=snapshots.device, dtype=snapshots.dtype)
    trial = _ritz_trial_basis(snapshots, route, min_sigma_ratio)  # (n, r)
    return _rayleigh_ritz(trial, matrix, rank)


def _validated_min_sigma_ratio(
    snapshots: torch.Tensor, rank: int, route: BasisRoute, min_sigma_ratio: float | None
) -> float:
    """Check the request and return the trial-space cutoff (the route's floor for ``None``).

    Raises:
        ValueError: As ``compute_ritz_basis``, for ``rank``, the snapshots and the cutoff.
    """
    max_rank = min(snapshots.shape)
    if not 1 <= rank <= max_rank:
        raise ValueError(f"rank must be in [1, min(n_samples, n_dofs)={max_rank}], got {rank}")
    if not bool(torch.isfinite(snapshots).all()) or not bool(snapshots.any()):
        raise ValueError("snapshots are zero or non-finite")
    floor = _sigma_ratio_floor(route, snapshots)
    if min_sigma_ratio is None:
        return floor
    if not floor <= min_sigma_ratio < 1.0:
        raise ValueError(
            f"min_sigma_ratio must be in [{floor:.3g}, 1) for BasisRoute.{route.name}, "
            f"got {min_sigma_ratio}"
        )
    return min_sigma_ratio


def _rayleigh_ritz(trial: torch.Tensor, matrix: torch.Tensor, rank: int) -> torch.Tensor:
    """The ``rank`` smallest Ritz vectors of ``matrix`` on the trial basis, ``Z = Q Y_c``.

    Raises:
        ValueError: If ``rank`` exceeds the trial dimension or ``matrix`` is not symmetric on it.
    """
    trial_dimension = trial.shape[1]
    if rank > trial_dimension:
        raise ValueError(f"rank ({rank}) exceeds the trial space dimension ({trial_dimension})")
    projected = trial.mT @ (matrix @ trial)
    if not is_symmetric_within_rounding(projected, projection_rounding_scale(matrix, trial)):
        raise ValueError("matrix must be symmetric")
    _, eigenvectors = torch.linalg.eigh(projected)  # ascending
    return (trial @ eigenvectors[:, :rank]).contiguous()
