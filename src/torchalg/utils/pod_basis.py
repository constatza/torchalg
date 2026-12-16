"""POD and Ritz basis construction, each computed by one explicit route (SVD or Gram)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import assert_never

import torch

from torchalg.utils.grad_mode import reject_autograd
from torchalg.utils.spans import CoarseBasis, Snapshots, TrialSpan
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
    ``lambda_k / lambda_1 = q`` is refused below ``gram_min_sigma_ratio(snapshots) ** 2``; the
    Cholesky-QR pass removes the ``eps / q`` loss of the eigenvectors. Measured in the basis-route study: the largest
    loss of orthonormality is 5.1e-14 over its 48 deflation cells, the full span included.

    ``GRAM_UNORTHOGONALIZED``: the same Gram eigenproblem and back-projection with no
    Cholesky-QR. It is the cheapest route. Its columns carry an error of about ``eps / q``, so
    they are not orthonormal. POD refuses it under the same guard as ``GRAM``.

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


@dataclass(frozen=True, slots=True, eq=False)
class WeightedInnerProduct:
    """A weight ``W`` of shape ``(n_dofs, n_dofs)``, strided or sparse CSR, floating point.

    Construction checks the layout, the shape, the dtype and autograd only. Symmetry and
    positive definiteness are checked on the snapshot span during the fit (``fit_pod``), never
    over all of ``R^n``: the fit only ever evaluates ``Q^T W Q`` for the span ``Q`` of the
    snapshots, so an indefinite ``W`` that is positive definite there is accepted.

    Attributes:
        weight (torch.Tensor): The weight matrix.

    Raises:
        ValueError: If ``weight`` is not a square strided or sparse CSR floating-point matrix.
        AutogradUnsupported: If ``weight`` is tracked by autograd.
    """

    weight: torch.Tensor

    def __post_init__(self) -> None:
        """Refuse a weight that is not a square floating-point strided or CSR matrix."""
        reject_autograd(self.weight)
        if self.weight.layout not in (torch.strided, torch.sparse_csr):
            raise ValueError(
                "inner_product must be a strided or sparse CSR tensor, "
                f"got layout {self.weight.layout}"
            )
        if not self.weight.is_floating_point():
            raise ValueError(f"inner_product must be floating point, got dtype {self.weight.dtype}")
        if self.weight.ndim != 2 or self.weight.shape[0] != self.weight.shape[1]:
            raise ValueError(
                f"inner_product must be a square matrix, got shape {tuple(self.weight.shape)}"
            )


def _require_weight_shape(inner_product: WeightedInnerProduct, n_dofs: int) -> None:
    """Refuse a weight whose shape is not ``(n_dofs, n_dofs)``."""
    shape = tuple(inner_product.weight.shape)
    if shape != (n_dofs, n_dofs):
        raise ValueError(f"inner_product must have shape ({n_dofs}, {n_dofs}), got {shape}")


type BasisMethod = BasisRoute | WeightedInnerProduct
"""The one way a POD basis is computed: a Euclidean route or the weighted QR/SVD fit."""


_GRAM_ERROR_MARGIN = 45.0
"""Safety factor over the typical Gram rounding error in ``gram_min_sigma_ratio``."""

_GRAM_MAX_EPS = 1e-10
"""Largest dtype ``eps`` a Gram route accepts: float32 (``1.2e-7``) is refused outright, since its
Gram eigenvalues carry an absolute error ``eps * lambda_1`` that no useful mode ratio survives."""


def gram_min_sigma_ratio(snapshots: Snapshots) -> float:
    """Smallest ``sigma_i / sigma_1`` a Gram route keeps: ``sqrt(45 sqrt(K) eps)``, ``K = max(N, n)``.

    One floor guards both consumers, the POD Gram fit and the Gram Ritz trial space. A Gram
    eigenvalue is computed with an absolute error of about ``eps * lambda_1`` (``eigh``), and the
    Gram product ``S S^T`` itself adds a rounding error that grows like ``sqrt(K) eps lambda_1``
    for a typical (random-sign) accumulation over its ``K`` terms. A mode with
    ``lambda_i = (sigma_i / sigma_1)^2 lambda_1`` is resolved only while that ratio stays a
    margin of 45 above ``sqrt(K) eps``, so the floor on ``sigma_i / sigma_1`` is
    ``sqrt(45 sqrt(K) eps)``: about ``1e-7`` at ``K = 1`` and ``1.5e-6`` at ``K = 50176`` in
    float64.

    The two-grid Galerkin correction depends only on ``span(Phi)``, so the orthonormality loss
    ``eps / q`` of the back-projected columns does not matter to it (``GRAM`` removes it with one
    Cholesky-QR pass, and the Ritz problem absorbs it through the Gram matrix of the trial
    basis). What does matter is the error of the span itself, which scales with
    ``eps * lambda_1 / gap(lambda_r, lambda_{r+1})``: a property of where the spectrum is cut,
    not of the route that computes it.

    Cost:
        ``W = 0``, ``Q = 0``, ``D = 1``, ``L = 0``, ``S = 0``: a scalar from the shape and dtype.

    Args:
        snapshots (Snapshots): The ensemble whose Gram matrix is formed.

    Returns:
        float: The floor on ``sigma_i / sigma_1``.
    """
    return _gram_floor(snapshots.rows)


def _gram_floor(rows: torch.Tensor) -> float:
    """``gram_min_sigma_ratio`` for a bare snapshot matrix."""
    eps = torch.finfo(rows.dtype).eps
    return math.sqrt(_GRAM_ERROR_MARGIN * math.sqrt(max(rows.shape)) * eps)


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
        ValueError: If a fixed count exceeds ``max_rank``.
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
            carry an absolute error ``eps * lambda_1`` too large to resolve any mode, float32
            included).
    """
    if torch.finfo(snapshots.dtype).eps >= _GRAM_MAX_EPS:
        raise _gram_refusal(
            f" cannot resolve {snapshots.dtype} snapshots (eps is not below {_GRAM_MAX_EPS:g})"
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
            squared conditioning to be safe, or the Gram product overflowed. The
            message names ``BasisRoute.SVD``, the route that never squares the conditioning.
    """
    energy, vectors = _gram_eigenpairs(snapshots)
    resolved_rank = mode_count(energy.sqrt())
    if not energy[resolved_rank - 1] > _gram_floor(snapshots) ** 2 * energy[0]:
        raise _gram_refusal(
            ": the selected modes are too small for the Gram eigenproblem's "
            f"squared conditioning in {snapshots.dtype} (or the Gram product overflowed)"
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


def _gram_trial_basis(snapshots: torch.Tensor, mode_count: _ModeCount) -> torch.Tensor:
    """Ritz trial directions from the Gram eigenproblem, without re-orthonormalisation.

    Each column is a combination of snapshots, so the span is exact. The columns are not
    orthonormal: they carry the ``eps / q`` loss of the Gram eigenvectors, where ``q`` is the
    eigenvalue ratio of the last kept direction (at the floor ``eps / q = 1 / (45 sqrt(K))``).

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


def _euclidean_basis(
    snapshots: torch.Tensor, mode_count: _ModeCount, route: BasisRoute
) -> torch.Tensor:
    """Leading Euclidean modes by the named route, the Gram routes guarded.

    ``SVD`` and ``GRAM_UNORTHOGONALIZED`` return the factor as is; ``GRAM`` adds one
    Cholesky-QR pass. No route runs a second time.

    Args:
        snapshots (torch.Tensor): Snapshot matrix, shape ``(N, n)``.
        mode_count (Callable[[torch.Tensor], int]): Modes kept, from the singular values.
        route (BasisRoute): The one route to run.

    Returns:
        torch.Tensor: Basis ``(n, k)``, orthonormal columns except for
            ``GRAM_UNORTHOGONALIZED``.
    """
    match route:
        case BasisRoute.SVD:
            return _svd_basis(snapshots, mode_count)
        case BasisRoute.GRAM:
            return _cholesky_qr(_gram_basis(snapshots, mode_count))
        case BasisRoute.GRAM_UNORTHOGONALIZED:
            return _gram_basis(snapshots, mode_count)
        case _:
            assert_never(route)


class TrialRoute(StrEnum):
    """How the trial basis of ``span_of`` is computed. A call runs one route only.

    ``SVD``: the thin SVD of the snapshots; the columns are orthonormal.

    ``GRAM``: the eigenvectors of the smaller Gram matrix, back-projected, with no Cholesky-QR
    pass. The columns are full column rank but not orthonormal (about ``eps / q`` loss). A
    Cholesky-QR pass would be redundant here: ``select_ritz`` forms the Gram matrix of the trial
    basis itself and absorbs it, so ``BasisRoute.GRAM`` (``fit_pod``) has no trial counterpart.
    """

    SVD = "svd"
    GRAM = "gram"


def _sigma_ratio_floor(route: TrialRoute, snapshots: torch.Tensor) -> float:
    """Smallest ``sigma_i / sigma_1`` a Ritz trial space of this route may keep."""
    match route:
        case TrialRoute.SVD:
            return _span_relative_tolerance(snapshots)
        case TrialRoute.GRAM:
            return _gram_floor(snapshots)
        case _:
            assert_never(route)


def _trial_basis(snapshots: torch.Tensor, route: TrialRoute, ratio: float) -> torch.Tensor:
    """Directions of span(S) above ``ratio``, by one route.

    Orthonormal for ``SVD``; for ``GRAM`` only full column rank.
    """

    def mode_count(sigma: torch.Tensor) -> int:
        return int((sigma > ratio * sigma[0]).sum())

    match route:
        case TrialRoute.SVD:
            return _svd_basis(snapshots, mode_count)
        case TrialRoute.GRAM:
            return _gram_trial_basis(snapshots, mode_count)
        case _:
            assert_never(route)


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


@dataclass(frozen=True, slots=True)
class RouteFloor:
    """Cut the trial space at the route's own floor (``max(N, n) eps`` or ``gram_min_sigma_ratio``)."""


@dataclass(frozen=True, slots=True)
class SigmaRatio:
    """Cut the trial space at ``sigma_i / sigma_1 > ratio``, with ``0 < ratio < 1``.

    ``span_of`` additionally refuses a ratio below the route's floor.
    """

    ratio: float

    def __post_init__(self) -> None:
        """Refuse a ratio outside (0, 1)."""
        if not (0.0 < self.ratio < 1.0):
            raise ValueError(f"sigma ratio must be in (0, 1), got {self.ratio}")


type SigmaCutoff = RouteFloor | SigmaRatio
"""Where the trial space of ``span_of`` is cut."""


def fit_pod(snapshots: Snapshots, rank: RankSpec, method: BasisMethod) -> CoarseBasis:
    """Truncated POD basis of validated snapshots (snapshot method).

    Implements the reduced-basis construction of Nikolopoulos et al. (2024), §3.3, eq. 26-27.
    The basis is computed by exactly one ``method``, never mixed with another:

    - ``BasisRoute.SVD``: the thin SVD of ``S``. It never squares the condition number of ``S``.
    - ``BasisRoute.GRAM``: the eigendecomposition of the smaller Gram matrix, ``S S^T`` when
      ``N <= n`` and ``S^T S`` otherwise, then one Cholesky-QR pass that makes the columns
      orthonormal to about ``eps``. It squares the condition number: an eigenvalue is accurate
      only to ``eps * lambda_max``. The selected modes must keep ``sigma_r / sigma_1`` above
      ``gram_min_sigma_ratio(snapshots)`` (``1e-7`` at ``K = 1``, growing with ``max(N, n)``),
      otherwise a ``ValueError`` names ``BasisRoute.SVD``.
      Float32 is always refused, since the bound cannot hold there. A refusal never falls back
      to the SVD.
    - ``BasisRoute.GRAM_UNORTHOGONALIZED``: the same Gram eigenproblem and guard without the
      Cholesky-QR pass. Its columns carry an error of about ``eps / q`` (``q`` the eigenvalue
      ratio of the last kept mode).
    - ``WeightedInnerProduct``: POD in the ``W``-norm (``W = A`` is energy-weighted POD) from the
      thin QR ``S^T = Q R``, ``B = Q^T W Q = C C^T`` and ``svd(R^T C) = U Sigma Z^T``. ``Sigma``
      are the ``W``-weighted singular values and ``Phi_r = Q C^{-T} Z_r`` satisfies
      ``Phi_r^T W Phi_r = I``. ``W`` enters only through ``W @ Q``, so no ``n x n``
      factorization is needed and no Gram matrix squares the condition number. An energy
      ``rank`` refers to the weighted singular values.

    All Euclidean routes span the same subspace and select the same mode count to rounding;
    only the signs and the basis of a degenerate (repeated-``sigma``) eigenspace may differ.
    The snapshots keep their dtype and device; cast them before building ``Snapshots``. A
    weighted covariance is fitted by passing ``snapshots.scaled(row_scales)``.

    Cost:
        ``W = 6 K k^2 + 20 k^3``, ``Q = O(V (n N + k^2))``, ``D = 60 k`` (the bidiagonalization
        chain), ``L = 1``, ``S = 1`` for the ``SVD`` route, with ``N`` snapshots of ``n`` dofs,
        ``k = min(N, n)``, ``K = max(N, n)``, ``r`` kept modes and ``V = 8`` bytes per
        ``float64``.

        Breakdown: The recorder counts the SVD as ``22 K k^2`` flops. ``GRAM``: ``W = 2 K k^2 +
        9 k^3 + 2 n N r + 3 n r^2 + r^3 / 3`` (Gram product, ``eigh``, back-projection when
        ``N <= n``, Cholesky-QR), ``L = 5`` and ``S = 3`` (unverified); ``GRAM_UNORTHOGONALIZED``
        drops the Cholesky-QR terms. Weighted: ``W = O(n k^2 + k nnz(W))``, ``D = O(k)`` (the
        thin QR and the ``k x k`` factorizations are chains over ``k``). Fitting is offline,
        once per family of matrices, and is the dominant offline flop term when ``k`` is large.

        Complexity: ``O(K k^2)`` time, ``O(n N + k^2)`` memory.

        Roofline: ``W/Q`` is ``O(k)`` flops per byte for every method, so the fit is
        compute-bound.

        Work-depth: ``W/D`` is large in the BLAS3 stages, bounded by the factorization chain
        (``D = O(k)``).

    Args:
        snapshots (Snapshots): Validated ensemble, shape ``(N, n)``.
        rank (RankSpec): Fixed mode count or energy fraction.
        method (BasisMethod): A ``BasisRoute`` or a ``WeightedInnerProduct``.

    Returns:
        CoarseBasis: Basis of shape ``(n, r)``, orthonormal for ``SVD`` and ``GRAM``
            (``W``-orthonormal when weighted), only to the Gram accuracy for
            ``GRAM_UNORTHOGONALIZED``.

    Raises:
        ValueError: If a fixed rank exceeds ``min(N, n)``, the weight is not ``(n, n)`` or not symmetric on the snapshot span, or a
            Gram route cannot resolve the snapshots (its message names ``BasisRoute.SVD``).
        torch.linalg.LinAlgError: If the weight is not positive definite on the snapshot span.

    References:
        - Nikolopoulos, S., Kalogeris, I., Papadopoulos, V., & Stavroulakis, G. (2024).
          AI-enhanced iterative solvers for accelerating the solution of large-scale
          parametrized systems. International Journal for Numerical Methods in Engineering,
          125(2), e7372. doi:10.1002/nme.7372 (preprint arXiv:2207.02543, 2022).
    """
    data = snapshots.rows
    n_samples, n_dofs = data.shape
    max_rank = min(n_samples, n_dofs)

    def mode_count(singular_values: torch.Tensor) -> int:
        return _resolve_rank(singular_values, rank, max_rank)

    match method:
        case WeightedInnerProduct():
            _require_weight_shape(method, n_dofs)
            return CoarseBasis(_weighted_basis(data, method, mode_count))
        case BasisRoute():
            return CoarseBasis(_euclidean_basis(data, mode_count, method))
        case _:
            assert_never(method)


def span_of(snapshots: Snapshots, route: TrialRoute, cutoff: SigmaCutoff) -> TrialSpan:
    """Trial span: the directions of span(S) above the cutoff, by one route.

    The trial space holds the directions with ``sigma_i / sigma_1 > cutoff``. Where POD keeps
    the directions of largest snapshot energy, a Ritz selection on this span keeps the
    snapshot-space approximations of the lowest eigenmodes of ``A`` (Iwashita 2023). The route
    runs alone and each has its own trial space:

    - ``TrialRoute.SVD``: the thin SVD of ``S``. Floor ``max(N, n) eps``, the rounding level of
      the singular values of an exactly rank-deficient ``S``. Duplicated or zero rows add no
      direction outside span(S).
    - ``TrialRoute.GRAM``: the eigenvectors of the smaller Gram matrix, back-projected, with no
      Cholesky-QR pass: ``select_ritz`` forms ``Q^T Q`` itself, so a re-orthonormalisation
      would be redundant. Floor ``gram_min_sigma_ratio(snapshots)``. The span is exact since
      each column is a combination of snapshots; the span error also scales with the gap
      ``sigma_k - sigma_{k+1}`` of the kept modes. The columns are only full column rank: their
      Gram matrix deviates from the identity by about ``eps / q`` (measured ``1.8e-3`` at the
      floor on the graded set).

    A ``SigmaRatio`` above the floor drops the weakest directions, trading trial dimension for
    a smaller, better-resolved basis.

    Cost:
        ``W = 6 K m^2 + 20 m^3 + 2 n r^2 + r^3 / 3``, ``Q = O(V (n N + n r + m^2))``,
        ``D = 60 m``, ``L = 2`` and ``S = 2`` (unverified) for the ``SVD`` route plus the
        ``TrialSpan`` rank check (the Gram product and Cholesky), with ``N`` snapshots of ``n``
        dofs, ``K = max(N, n)``, ``m = min(N, n)``, ``r`` the trial dimension (``r <= m``) and
        ``V = 8`` bytes per ``float64``.

        Breakdown: ``GRAM``: ``2 K m^2 + 9 m^3 + 2 n N r`` (the back-projection, ``N <= n``
        only) in place of the SVD term, with ``D = O(m)`` (the ``eigh`` chain).

        Complexity: ``O(K m^2 + n r^2)`` time, ``O(n N + n r)`` memory.

        Roofline: compute-bound, ``W/Q`` grows with ``m`` and ``r``.

        Work-depth: ``W/D`` is large in the BLAS3 stages, bounded by the SVD or ``eigh`` chain.

    Args:
        snapshots (Snapshots): Validated ensemble, shape ``(N, n)``.
        route (TrialRoute): The one route to run.
        cutoff (SigmaCutoff): ``RouteFloor()`` or ``SigmaRatio(ratio)``.

    Returns:
        TrialSpan: The span of the directions with ``sigma_i / sigma_1 > cutoff``.

    Raises:
        ValueError: If a ``SigmaRatio`` is below the route's floor, a Gram route cannot take
            the dtype, or the trial columns are dependent.

    References:
        - Iwashita (2023): Ritz selection of a data-driven coarse space.
        - Saad, Y. (2011). Numerical Methods for Large Eigenvalue Problems, 2nd ed. SIAM.
    """
    data = snapshots.rows
    floor = _sigma_ratio_floor(route, data)
    match cutoff:
        case RouteFloor():
            ratio = floor
        case SigmaRatio(value):
            if value < floor:
                raise ValueError(
                    f"sigma ratio must be at least {floor:.3g} for TrialRoute.{route.name}, "
                    f"got {value}"
                )
            ratio = value
        case _:
            assert_never(cutoff)
    return TrialSpan(_trial_basis(data, route, ratio))
