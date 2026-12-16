"""Per-snapshot row-scaling schemes for weighted POD.

Scaling snapshot *rows* before an ordinary Euclidean SVD (see
``Snapshots.scaled``) reproduces a weighted
covariance ``sum_k scale_k^2 e_k e_k^T`` without ever changing the SVD's
inner product - unlike normalizing a snapshot's own magnitude (which merely
rescales that row uniformly and does not preferentially amplify any of its
components), *choosing* the per-row scale as a function of the snapshot (or
of the snapshot and the system matrix) really does change which directions
the resulting basis favors. Every function here returns only that length
``(n_samples,)`` scale vector; applying it is ``Snapshots.scaled``'s job.

References:
    - Nikolopoulos, S., Kalogeris, I., Papadopoulos, V., & Stavroulakis, G.
      (2024). AI-enhanced iterative solvers for accelerating the solution of
      large-scale parametrized systems. International Journal for Numerical
      Methods in Engineering, 125(2), e7372. doi:10.1002/nme.7372 (preprint
      arXiv:2207.02543, 2022).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

import torch

from torchalg.utils.energy import energy_dot
from torchalg.utils.pod_basis import WeightedInnerProduct

from ..amg._test_vectors import apply_jacobi_damping, apply_jacobi_damping_trajectory

__all__ = [
    "apply_jacobi_damping",
    "apply_jacobi_damping_trajectory",
    "energy_row_norms",
    "l2_row_norms",
    "EnergyNorm",
    "L2Norm",
    "RowNorm",
    "power_norm_scales",
    "smoother_persistence_scales",
]

_NEAR_ZERO_NORM_TOL = 1e-12
"""Norms below this are clamped before division/power, to avoid inf/nan for
a degenerate (near-zero) snapshot rather than propagating one silently."""


def l2_row_norms(snapshots: torch.Tensor) -> torch.Tensor:
    """Euclidean norm of each snapshot row.

    Cost:
        ``s`` snapshots of ``n`` dofs, ``V = 8`` bytes: ``W = 2 s n``, ``Q = V (s n + s)``,
        ``D = ceil(log2 n) + 1``, ``L = 1``, ``S = 0``.

        Complexity: ``O(s n)`` time, ``O(s)`` memory.

        Roofline: ``W/Q = 0.25`` flops per byte (memory-bound).

        Work-depth: ``W/D = 2 s n / (ceil(log2 n) + 1)`` (parallel row reductions).

    Args:
        snapshots (torch.Tensor): Snapshot ensemble, shape (n_samples, n_dofs).

    Returns:
        torch.Tensor: Shape (n_samples,), ``||e_k||_2`` per row.
    """
    return torch.linalg.vector_norm(snapshots, dim=1)


def energy_row_norms(snapshots: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Energy (A-inner-product) norm of each snapshot row, ``sqrt(e_k^T A e_k)``.

    Cost:
        ``energy_dot`` over ``s`` rows plus a clamp and a square root: ``W = 2 s n^2 +
        2 s n + 2 s``, ``Q = V (n^2 + 3 s n)`` (``V = 8`` bytes),
        ``D = 2 ceil(log2 n) + 3``, ``L = 5``, ``S = 0``.

        Complexity: ``O(s n^2)`` time, ``O(s n)`` memory.

        Roofline: ``W/Q`` is about ``s / 4`` flops per byte (memory-bound for small ``s``,
        compute-bound from ``s`` of a few tens).

        Work-depth: ``W/D = s n^2 / (ceil(log2 n) + 1)`` (parallel: rows are
        independent).

    Args:
        snapshots (torch.Tensor): Snapshot ensemble, shape (n_samples, n_dofs).
        matrix (torch.Tensor): SPD system matrix A, shape (n_dofs, n_dofs).

    Returns:
        torch.Tensor: Shape (n_samples,), ``||e_k||_A`` per row. Clamped to
            0 before the square root to absorb tiny negative values from
            floating-point asymmetry on an otherwise-SPD ``matrix``.
    """
    return energy_dot(snapshots, snapshots, matrix).clamp_min(0.0).sqrt()


@dataclass(frozen=True, slots=True)
class L2Norm:
    """Scale by the Euclidean norm ``||e_k||_2`` of each snapshot."""


@dataclass(frozen=True, slots=True, eq=False)
class EnergyNorm:
    """Scale by the energy norm ``||e_k||_A`` of each snapshot.

    Attributes:
        weight (WeightedInnerProduct): The SPD system matrix ``A``, shape ``(n_dofs, n_dofs)``,
            validated once as a weighted inner product.
    """

    weight: WeightedInnerProduct


type RowNorm = L2Norm | EnergyNorm
"""The norm ``power_norm_scales`` divides each snapshot by."""

DEFAULT_ROW_NORM: RowNorm = L2Norm()
"""``L2Norm`` carries no data, so one shared instance is safe as a default argument."""


def power_norm_scales(
    snapshots: torch.Tensor,
    *,
    norm: RowNorm = DEFAULT_ROW_NORM,
    beta: float = 1.0,
) -> torch.Tensor:
    """Row scale ``||e_k||^(-beta)``, interpolating between raw and fully normalized.

    ``beta=0`` is a no-op (every snapshot voting equally regardless of its
    own magnitude); ``beta=1`` is full normalization by the chosen norm.
    Values in between are a bias-variance interpolation between the two.

    Cost:
        The chosen norm (``l2_row_norms`` or ``energy_row_norms``) plus a clamp and a power:
        ``W = W_norm + 2 s``, ``Q = Q_norm + 2 V s``, ``D = D_norm + 2``, ``L = L_norm + 2`` and
        ``S = 0``.

        Breakdown: ``beta = 0`` is a fill, with no flops, ``V s`` bytes written, depth 1 and one
        launch.

        Complexity: ``O(s n)`` time for ``L2Norm``, ``O(s n^2)`` for ``EnergyNorm``; ``O(s)``
        memory.

        Roofline: that of the chosen norm (memory-bound for small ``s``).

        Work-depth: that of the chosen norm (parallel).

    Args:
        snapshots (torch.Tensor): Snapshot ensemble, shape (n_samples, n_dofs).
        norm (RowNorm): ``L2Norm()`` or ``EnergyNorm(WeightedInnerProduct(matrix))``.
        beta (float): Normalization exponent; 0 disables scaling entirely,
            1 fully normalizes.

    Returns:
        torch.Tensor: Shape (n_samples,), per-row scale factor.
    """
    if beta == 0.0:
        return torch.ones(snapshots.shape[0], dtype=snapshots.dtype, device=snapshots.device)

    match norm:
        case L2Norm():
            norms = l2_row_norms(snapshots)
        case EnergyNorm(weight=weight):
            norms = energy_row_norms(snapshots, weight.weight)
        case _:
            assert_never(norm)

    return norms.clamp_min(_NEAR_ZERO_NORM_TOL).pow(-beta)


def smoother_persistence_scales(
    snapshots: torch.Tensor,
    matrix: torch.Tensor,
    *,
    omega: float | torch.Tensor | None = None,
    steps: int = 5,
) -> torch.Tensor:
    """Row scale by how well each snapshot survives Jacobi smoothing.

    ``scale_k = ||G^steps e_k|| / ||e_k||`` where ``G = I - omega D^-1 A`` is
    the weighted-Jacobi error-propagation operator. Directions the smoother
    already removes efficiently contribute little to the resulting POD
    basis; directions that persist (the ones an actual multigrid V-cycle
    needs the coarse-grid correction to handle) contribute most - directly
    targeting the smoother the fitted coarsening will run alongside, instead
    of an arbitrary spatial norm.

    Cost:
        ``s`` snapshots, ``n`` dofs, ``steps`` sweeps, ``V = 8`` bytes:
        ``apply_jacobi_damping`` plus two row norms: ``W = W_damp + 4 s n + s``,
        ``Q = Q_damp + V (2 s n + 2 s)``, ``D = D_damp + ceil(log2 n) + 2``,
        ``L = L_damp + 4`` and ``S = S_damp`` (the Jacobi preparation, see
        ``JacobiSmoother``).

        Breakdown: the sweeps inside ``W_damp`` cost ``steps (2 n^2 s + 3 n s)`` flops.

        Complexity: ``O(steps n^2 s)`` time plus the preparation, ``O(n s)`` memory
        beyond the matrix.

        Roofline: ``W/Q`` is about ``s / 4`` flops per byte (memory-bound for small
        ``s``: the matrix is read once per sweep for all snapshots).

        Work-depth: the sweeps are a dependent chain of ``steps`` parallel GEMMs;
        ``W/D = 2 n^2 s / (ceil(log2 n) + 4)`` per sweep.

    Args:
        snapshots (torch.Tensor): Snapshot ensemble, shape (n_samples, n_dofs).
        matrix (torch.Tensor): SPD system matrix A, shape (n_dofs, n_dofs).
        omega (float | torch.Tensor | None): Jacobi damping factor; ``None``
            (default) is the relaxation rule ``1 / rho(D^-1 A)``, matching
            ``JacobiSmoother``.
        steps (int): Number of damping sweeps defining "persistence".

    Returns:
        torch.Tensor: Shape (n_samples,), per-row scale in [0, 1] (up to
            floating-point slack) for an SPD ``matrix`` and ``omega`` in its
            stable range.
    """
    damped = apply_jacobi_damping(snapshots, matrix, omega=omega, steps=steps)
    original_norms = l2_row_norms(snapshots).clamp_min(_NEAR_ZERO_NORM_TOL)
    damped_norms = l2_row_norms(damped)
    return damped_norms / original_norms
