"""Rayleigh-Ritz selection of a coarse basis from a trial span."""

from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

import torch

from torchalg.preconditioners.base import Preconditioner, PreconditionerNotReadyError
from torchalg.utils.grad_mode import reject_autograd
from torchalg.utils.pod_basis import FixedRank
from torchalg.utils.spans import CoarseBasis, TrialSpan
from torchalg.utils.validation import (
    SYMMETRY_TOLERANCE_EPS,
    is_symmetric_within_rounding,
    projection_rounding_scale,
)


@dataclass(frozen=True, slots=True)
class Euclidean:
    """The Euclidean inner product: Ritz values are those of ``A`` itself."""


@dataclass(frozen=True, slots=True, eq=False)
class Diagonal:
    """The inner product of a positive diagonal ``D``: Ritz values are those of ``D^-1 A``.

    With ``D = diag(A) / omega``, the damped-Jacobi smoother's matrix, the selected span
    approximates the low modes of ``D^-1 A`` (eigenvalues ``nu``), which plain Euclidean Ritz
    ignores. The two-grid convergence identity of Falgout and Vassilevski (2004) makes the low
    modes of the symmetrised smoother optimal, with ``nu_bar = 2 nu - nu^2`` (see
    ``Preconditioned``); the ``r`` lowest agree when ``nu_r <= 2 - nu_max``, which
    ``omega lambda_max(diag(A)^-1 A) <= 1`` guarantees (``omega = 2/3`` on a Laplacian, not
    ``omega = 1``, where the checkerboard mode has ``nu`` near 2).

    Attributes:
        diagonal (torch.Tensor): The entries of ``D``, a strided floating-point vector of shape
            ``(n,)``, finite and positive.

    Raises:
        ValueError: If ``diagonal`` is not a non-empty strided 1-D floating-point tensor, or
            holds an entry that is not finite and positive.
        AutogradUnsupported: If ``diagonal`` is tracked by autograd.
    """

    diagonal: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the layout and entries once."""
        reject_autograd(self.diagonal)
        if self.diagonal.layout != torch.strided:
            raise ValueError(
                f"metric diagonal must be a strided tensor, got layout {self.diagonal.layout}"
            )
        if self.diagonal.ndim != 1 or self.diagonal.numel() == 0:
            raise ValueError(
                f"metric diagonal must be a non-empty 1-D tensor, got shape "
                f"{tuple(self.diagonal.shape)}"
            )
        if not self.diagonal.is_floating_point():
            raise ValueError(
                f"metric diagonal must be floating point, got dtype {self.diagonal.dtype}"
            )
        if not bool((torch.isfinite(self.diagonal) & (self.diagonal > 0)).all()):
            raise ValueError("metric diagonal must be finite and positive")


@dataclass(frozen=True, slots=True, eq=False)
class Preconditioned:
    """The ``A``-inner-product Rayleigh quotient of ``M A``: Ritz values are those of ``M A``.

    Solves ``(AQ)^T M (AQ) y = mu Q^T A Q y``. On a full span the result spans the
    eigenvectors of ``M A`` with the smallest eigenvalues, the modes a two-level method with
    smoother ``M`` leaves to its coarse space.

    This is an approximation of the optimal choice, not the optimum itself. The two-grid
    convergence identity (Falgout and Vassilevski 2004) makes the low modes of ``M_bar A``
    optimal, where ``M_bar = M + M^T - M^T A M`` is the symmetrised smoother of a pre- plus
    post-smoothing sweep; for a symmetric ``M`` that is ``2M - M A M``. ``M_bar A`` and ``M A``
    share their eigenvectors, with ``mu_bar = 2 mu - mu^2 = 1 - (1 - mu)^2``, which ranks modes
    by distance from ``mu = 1``. The ``r`` lowest modes of both agree when
    ``mu_r <= 2 - mu_max``; every ``mu <= 1`` (``M <= A^-1``) suffices. Convergence,
    ``||I - M A||_A < 1``, does not: it gives only ``0 < mu < 2`` (``A = I``,
    ``M = diag(0.3, 1.9)``: ``mu = (0.3, 1.9)``, ``mu_bar = (0.51, 0.19)``).

    Attributes:
        preconditioner (Preconditioner): ``M``, already set up, a fixed linear operator that
            is symmetric on the span, and whose ``apply`` accepts an ``(n, k)`` block (one
            column per right-hand side) and returns the block's dtype and device.
            ``select_ritz`` checks the symmetry on ``A Q`` and the output's dtype and device.

    Raises:
        PreconditionerNotReadyError: If ``preconditioner`` is not set up.
        ValueError: If ``preconditioner`` requires flexible CG: it is no fixed matrix ``M``.
    """

    preconditioner: Preconditioner

    def __post_init__(self) -> None:
        """Validate readiness and linearity once."""
        if not self.preconditioner.is_ready:
            raise PreconditionerNotReadyError(
                f"{type(self.preconditioner).__name__}.setup() must be called before it "
                "defines a Ritz metric"
            )
        if self.preconditioner.requires_flexible_cg:
            raise ValueError(
                f"{type(self.preconditioner).__name__} requires flexible CG; a Ritz metric "
                "needs a fixed linear M"
            )


type RitzMetric = Euclidean | Diagonal | Preconditioned
"""The inner product the Ritz problem is posed in."""


def _require_symmetric_matrix(
    matrix: torch.Tensor, trial: torch.Tensor, projected: torch.Tensor
) -> None:
    """Refuse a ``Q^T A Q`` that is not symmetric to the rounding of the projection."""
    if not is_symmetric_within_rounding(projected, projection_rounding_scale(matrix, trial)):
        raise ValueError("matrix must be symmetric")


def _is_symmetric_per_entry(
    projected: torch.Tensor, image: torch.Tensor, preconditioned: torch.Tensor
) -> bool:
    """Whether ``H = W^T (M W)`` is symmetric to the rounding of each of its entries.

    Rounding in ``w_i^T (M w_j)`` is of order ``||w_i|| ||M w_j||``, ``M w_j``'s own rounding
    included for an ``M`` whose intermediates stay within ``||M w_j||``. The bound is taken per
    entry, ``|H_ij - H_ji| <= 16 eps (||w_i|| ||M w_j|| + ||w_j|| ||M w_i||)``, so one large
    column cannot loosen the test on the others. A symmetric two-level SA V-cycle on a 900-dof
    Laplacian measured at most ``1.7`` of the ``16`` (trial spans of width 5-128, low, high and
    mixed modes).

    Args:
        projected (torch.Tensor): ``H``, shape ``(r, r)``.
        image (torch.Tensor): ``W = A Q``, shape ``(n, r)``.
        preconditioned (torch.Tensor): ``M W``, shape ``(n, r)``.

    Returns:
        bool: True when every entry is within its bound; a non-finite entry gives False.
    """
    image_norms = torch.linalg.vector_norm(image, dim=0)
    preconditioned_norms = torch.linalg.vector_norm(preconditioned, dim=0)
    cross = torch.outer(image_norms, preconditioned_norms)
    bound = SYMMETRY_TOLERANCE_EPS * torch.finfo(projected.dtype).eps * (cross + cross.mT)
    return bool(((projected - projected.mT).abs() <= bound).all())


def _metric_pencil(
    metric: RitzMetric, trial: torch.Tensor, matrix: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The pencil ``(H, G)`` of the generalised Ritz problem ``H y = mu G y`` for a metric.

    ``H`` is the projected matrix and ``G`` the Gram matrix of the trial basis in the metric,
    so a new metric only supplies its own pair:

    - ``Euclidean``: ``H = Q^T A Q``, ``G = Q^T Q``;
    - ``Diagonal``: ``H = Q^T A Q``, ``G = Q^T D Q``;
    - ``Preconditioned``: ``H = (AQ)^T M (AQ)``, ``G = Q^T A Q``.

    Each projection through ``A`` or ``M`` is checked for symmetry here, against the rounding
    of that product.

    Args:
        metric (RitzMetric): The inner product of the Ritz problem.
        trial (torch.Tensor): Trial basis ``Q``, shape ``(n, r)``.
        matrix (torch.Tensor): ``A``, already on the trial basis' dtype and device.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(H, G)``, each ``(r, r)``.

    Raises:
        ValueError: If ``Q^T A Q`` or ``(AQ)^T M (AQ)`` is not symmetric, or a diagonal metric
            does not have one entry per dof.
    """
    match metric:
        case Euclidean():
            projected = trial.mT @ (matrix @ trial)
            _require_symmetric_matrix(matrix, trial, projected)
            return projected, trial.mT @ trial
        case Diagonal(diagonal=diagonal):
            n_dofs = trial.shape[0]
            if diagonal.shape != (n_dofs,):
                raise ValueError(
                    f"metric diagonal must have shape ({n_dofs},), got {tuple(diagonal.shape)}"
                )
            projected = trial.mT @ (matrix @ trial)
            _require_symmetric_matrix(matrix, trial, projected)
            weights = diagonal.to(device=trial.device, dtype=trial.dtype)
            if not bool((torch.isfinite(weights) & (weights > 0)).all()):
                raise ValueError(
                    f"metric diagonal must stay finite and positive in the span's dtype "
                    f"{trial.dtype}"
                )
            weights = weights.unsqueeze(-1)
            return projected, trial.mT @ (weights * trial)
        case Preconditioned(preconditioner=preconditioner):
            image = matrix @ trial
            energy = trial.mT @ image
            _require_symmetric_matrix(matrix, trial, energy)
            preconditioned = preconditioner.apply(image)
            if (preconditioned.dtype, preconditioned.device) != (trial.dtype, trial.device):
                raise ValueError(
                    f"preconditioner output must have the span's dtype {trial.dtype} and device "
                    f"{trial.device}, got {preconditioned.dtype} on {preconditioned.device}"
                )
            projected = image.mT @ preconditioned
            if not _is_symmetric_per_entry(projected, image, preconditioned):
                raise ValueError("preconditioner must be symmetric on the span")
            return projected, energy
        case _:
            assert_never(metric)


def select_ritz(
    span: TrialSpan, matrix: torch.Tensor, rank: FixedRank, metric: RitzMetric
) -> CoarseBasis:
    """The ``rank`` smallest Ritz vectors of ``matrix`` on a trial span, in a metric.

    Solves the generalised problem ``H y = mu G y`` with the pencil of the metric, so the trial
    basis ``Q`` need not be orthonormal:

    - ``Euclidean``: ``H = Q^T A Q``, ``G = Q^T Q``; ``Z^T Z = I``, full span: low modes of ``A``;
    - ``Diagonal(d)``: ``H = Q^T A Q``, ``G = Q^T D Q``; ``Z^T D Z = I``, full span: low modes
      of ``D^-1 A``;
    - ``Preconditioned(M)``: ``H = (AQ)^T M (AQ)``, ``G = Q^T A Q``; ``Z^T A Z = I``, full span:
      low modes of ``M A``.

    With ``G = R^T R`` (upper Cholesky) the pencil reduces to the standard problem
    ``C v = mu v``, ``C = R^{-T} H R^{-1}``, through ``eigh``, and ``y = R^{-1} v``. The result
    ``Z = Q y`` is ``G``-orthonormal with ``Z^T H Z`` diagonal, to rounding, for every route's
    span.

    Cost:
        ``W = 2 z r + 4 n r^2 + r^3 / 3 + 2 r^3 + 9 r^3 + 2 n r c`` (``A Q``, ``Q^T (A Q)``,
        ``Q^T Q``, the Cholesky of ``G``, two triangular solves, ``eigh``, ``Q Y_c``),
        ``Q = O(V (n r + z + r^2))``, ``D = O(r)`` (the ``eigh`` chain), ``L = O(1)``, ``S = 2``
        (the symmetry test, the Cholesky status read), with ``n`` dofs, ``r`` the trial dimension, ``c = rank.count``,
        ``z = nnz(A)`` and ``V = 8`` bytes per ``float64``; these are the ``Euclidean`` terms.
        The Euclidean Gram ``Q^T Q`` and its Cholesky are computed twice, once in the
        ``TrialSpan`` validation and once here (``2 n r^2 + r^3 / 3`` extra), by design:
        recomputing keeps a caller from injecting a factor that disagrees with the basis.

        Breakdown: ``Diagonal`` adds ``2 n r`` (the cast check and the row scaling of ``Q``) and
        one host read. ``Preconditioned`` replaces ``Q^T Q`` with ``(AQ)^T (M A Q)`` (same
        ``2 n r^2``) and adds one block apply of ``M`` on ``r`` columns (``W_M``, ``Q_M``,
        ``D_M``), ``4 n r + 4 r^2`` for the per-entry symmetry bound, and a second symmetry test
        (one more host read).

        Complexity: ``O(z r + n r^2)`` time, ``O(n r + z)`` memory.

        Roofline: compute-bound in the BLAS3 stages, ``A Q`` at about 0.2 flop per byte.

        Work-depth: ``W/D`` is large in the GEMMs and bounded by the ``eigh`` chain.

    Args:
        span (TrialSpan): The trial span ``Q``.
        matrix (torch.Tensor): SPD matrix ``A``, strided or sparse CSR, shape ``(n, n)``.
            Cast to the span's dtype and device.
        rank (FixedRank): Number of Ritz vectors kept, at most the trial dimension ``r``.
        metric (RitzMetric): The inner product of the Ritz problem.

    Returns:
        CoarseBasis: ``Z`` of shape ``(n, rank.count)``, ordered by ascending Ritz value.

    Raises:
        ValueError: If ``rank.count`` exceeds the trial dimension, ``matrix`` is not ``(n, n)``
            or not symmetric on the span, a ``Diagonal`` metric does not have ``n`` entries, or
            a ``Preconditioned`` metric's ``M`` is not symmetric on ``A Q`` or returns another
            dtype or device, or the metric's Gram matrix ``G`` is not positive definite on the
            span (``A`` singular on it under ``Preconditioned``; a ``Diagonal`` that underflows in
            the span's dtype).
        AutogradUnsupported: If ``matrix`` is tracked by autograd.
    """
    reject_autograd(matrix)
    trial = span.basis
    n_dofs, trial_dimension = trial.shape
    if rank.count > trial_dimension:
        raise ValueError(
            f"rank must be at most the trial dimension {trial_dimension}, got {rank.count}"
        )
    if matrix.shape != (n_dofs, n_dofs):
        raise ValueError(f"matrix must have shape ({n_dofs}, {n_dofs}), got {tuple(matrix.shape)}")
    matrix = matrix.to(device=trial.device, dtype=trial.dtype)
    projected, gram = _metric_pencil(metric, trial, matrix)
    factor, info = torch.linalg.cholesky_ex(gram, upper=True)  # G = R^T R
    if bool(info != 0):
        raise ValueError("metric Gram matrix must be positive definite on the span")
    right = torch.linalg.solve_triangular(factor, projected, upper=True, left=False)  # H R^-1
    reduced = torch.linalg.solve_triangular(factor.mT, right, upper=False)  # R^-T H R^-1
    _, eigenvectors = torch.linalg.eigh(reduced)  # ascending
    coefficients = torch.linalg.solve_triangular(factor, eigenvectors[:, : rank.count], upper=True)
    return CoarseBasis((trial @ coefficients).contiguous())
