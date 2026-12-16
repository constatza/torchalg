"""Rayleigh-Ritz selection of a coarse basis from a trial span."""

from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

import torch

from torchalg.utils.grad_mode import reject_autograd
from torchalg.utils.pod_basis import FixedRank
from torchalg.utils.spans import CoarseBasis, TrialSpan
from torchalg.utils.validation import is_symmetric_within_rounding, projection_rounding_scale


@dataclass(frozen=True, slots=True)
class Euclidean:
    """The Euclidean inner product: Ritz values are those of ``A`` itself."""


type RitzMetric = Euclidean
"""The inner product the Ritz problem is posed in."""


def _metric_pencil(
    metric: RitzMetric, trial: torch.Tensor, matrix: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The pencil ``(H, G)`` of the generalised Ritz problem ``H y = mu G y`` for a metric.

    ``H`` is the projected matrix and ``G`` the Gram matrix of the trial basis in the metric,
    so a new metric only supplies its own pair. Euclidean: ``H = Q^T A Q``, ``G = Q^T Q``.

    Args:
        metric (RitzMetric): The inner product of the Ritz problem.
        trial (torch.Tensor): Trial basis ``Q``, shape ``(n, r)``.
        matrix (torch.Tensor): ``A``, already on the trial basis' dtype and device.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(H, G)``, each ``(r, r)``.
    """
    match metric:
        case Euclidean():
            return trial.mT @ (matrix @ trial), trial.mT @ trial
        case _:
            assert_never(metric)


def select_ritz(
    span: TrialSpan, matrix: torch.Tensor, rank: FixedRank, metric: RitzMetric
) -> CoarseBasis:
    """The ``rank`` smallest Ritz vectors of ``matrix`` on a trial span.

    Solves the generalised problem ``H y = mu G y`` with the pencil of the metric (Euclidean:
    ``H = Q^T A Q`` and ``G = Q^T Q``), so the trial basis ``Q`` need not be orthonormal. With
    ``G = R^T R`` (upper Cholesky) it reduces to the standard problem ``C v = mu v``,
    ``C = R^{-T} H R^{-1}`` through ``eigh``, and ``y = R^{-1} v``. The result ``Z = Q y`` has
    ``Z^T Z = I`` and ``Z^T A Z`` diagonal, to rounding, for every route's span. When the span
    is all of ``R^n`` the result spans the ``rank`` smallest eigenvectors of ``A``.

    Cost:
        ``W = 2 z r + 4 n r^2 + r^3 / 3 + 2 r^3 + 9 r^3 + 2 n r c`` (``A Q``, ``Q^T (A Q)``,
        ``Q^T Q``, the Cholesky of ``G``, two triangular solves, ``eigh``, ``Q Y_c``),
        ``Q = O(V (n r + z + r^2))``, ``D = O(r)`` (the ``eigh`` chain), ``L = O(1)``, ``S = 1``
        (the symmetry test), with ``n`` dofs, ``r`` the trial dimension, ``c = rank.count``,
        ``z = nnz(A)`` and ``V = 8`` bytes per ``float64``. The Euclidean Gram ``Q^T Q`` and
        its Cholesky are computed twice, once in the ``TrialSpan`` validation and once here
        (``2 n r^2 + r^3 / 3`` extra), by design: recomputing keeps a caller from injecting a
        factor that disagrees with the basis.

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
            or not symmetric on the span.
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
    if not is_symmetric_within_rounding(projected, projection_rounding_scale(matrix, trial)):
        raise ValueError("matrix must be symmetric")
    factor = torch.linalg.cholesky(gram, upper=True)  # G = R^T R
    right = torch.linalg.solve_triangular(factor, projected, upper=True, left=False)  # H R^-1
    reduced = torch.linalg.solve_triangular(factor.mT, right, upper=False)  # R^-T H R^-1
    _, eigenvectors = torch.linalg.eigh(reduced)  # ascending
    coefficients = torch.linalg.solve_triangular(factor, eigenvectors[:, : rank.count], upper=True)
    return CoarseBasis((trial @ coefficients).contiguous())
