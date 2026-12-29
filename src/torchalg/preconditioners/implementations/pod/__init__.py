"""POD-2G (Proper Orthogonal Decomposition, two-grid) preconditioner package.

Reuses the generic multigrid engine from ``implementations.amg``
(``AMGPreconditioner``, ``VCycle``, ``JacobiSmoother``) with a POD-basis
coarsening strategy in place of algebraic aggregation, following
Nikolopoulos et al. (2024), §3.3-3.4.

Unlike the reference (``neuralls.domain.solver``), this package does **not**
define its own ``DenseTransferOperator``. The reference's POD
``DenseTransferOperator`` (prolongate = ``basis @ coarse``, restrict =
``basis.T @ fine``) and this repo's ``amg.DenseTransferOperator``
(prolongate = ``P @ coarse``, restrict = ``P.T @ fine``) are the exact same
operator - the POD basis Phi_r simply *is* the dense prolongation matrix
``P``. Defining a second, behaviorally-identical class here would violate
DRY for no benefit, so ``PODCoarseningStrategy.build_transfer`` constructs
``amg.DenseTransferOperator(self._basis)`` directly; see
``preconditioners.implementations.amg.transfer``, whose module docstring
already anticipated this reuse.

Public API:
    Preset (recommended entry point):
        - pod2g_preconditioner: POD-2G bundled with VCycle + JacobiSmoother by
          default; accepts any MultigridSmoother for paper-aligned GS or other
          solve-time relaxation strategies.
        - coarse_only_pod_preconditioner: the same cycle with no smoothing, so ``apply`` is
          the Galerkin projection ``Phi (Phi^T A Phi)^-1 Phi^T r``; takes no smoother.
        - smoothed_pod_preconditioner: ``B_TL``, the symmetrized multiplicative composite of a
          whole preconditioner ``M`` and the coarse-only correction (``M, C, M``).

    Snapshot generators (``.generators``; the damped iteration runs natively on float64 CPU CSR):
        - SmoothedOperator: a matrix paired with the preconditioner set up on it.
        - damped_subspace_iteration: ``E <- E - M A E`` on seeded Gaussian blocks, pooled over
          problems, returned as a ``TrialSpan`` for a Ritz selection.
        - pcg_error_snapshots: errors ``z - x_k`` of batched PCG solves, pooled over problems,
          returned as ``Snapshots`` for ``fit_pod``.
        - cg_error_snapshots: the same errors under plain CG (the CG iterates on ``A y = 0``
          from Gaussian starts), from the matrices alone.
        - PlainCGErrors / PreconditionedCGErrors / DampedSubspace: the ``SnapshotSource`` sum
          type, each generator's parameters; ``trial_span`` draws one problem's span from one.

    Learned local prolongator (``.local_prolongator``; sparse CSR, a held-out matrix of a family):
        - PerMatrixFit / FrozenFit: the ``LocalProlongatorFit`` sum type. The first holds the
          span and aggregates every matrix; the second holds the aggregates and tentative
          prolongators (``FrozenLevel``) of a reference matrix, with its stop reason.
        - fit_local_prolongator: fits the immutable ``PerMatrixFit`` (pooled Ritz span of
          a ``SnapshotSource``, a ``Floor``, the strength threshold) on construction members.
        - fit_frozen_prolongator: fits the ``FrozenFit`` on the mean of the members' matrices,
          each divided by its mean diagonal
          (``mean_member_matrix``, ``MemberPatternMismatchError`` with a ``PatternMismatch``
          when the members share no pattern; ``freeze_local_prolongator`` on any reference).
        - pooled_ritz_candidates: the span alone, ``r`` Ritz vectors per member.
        - RelativeFloor / NoFloor: the ``Floor`` sum type, the per-aggregate SVD cut-off.
        - LocalProlongatorCoarsening: SA whose per-aggregate tentative prolongator is the
          constant plus the fitted span's local SVD, at every level; a pure ``CoarseningStrategy``
          of either fit.
        - local_prolongator_amg / frozen_prolongator_amg: the V-cycle presets on that
          coarsening; the frozen one takes no depth.

    Core (for custom wiring, e.g. via AMGPreconditioner directly):
        - PODCoarseningStrategy: Built from a fitted ``CoarseBasis`` ``Phi_r``; projects a
          strided or sparse-CSR fine-grid matrix onto it. Satisfies the
          ``CoarseningStrategy`` protocol and has no unfitted state.
        - fit_pod: Pure function fitting the truncated POD basis (snapshot method) from a
          validated ``Snapshots`` ensemble; a weighted covariance is ``Snapshots.scaled(row_scales)``
          and a ``WeightedInnerProduct`` method gives energy-weighted POD.

    Snapshot weighting (``.weighting``, the scales for ``Snapshots.scaled``):
        - power_norm_scales: Row scale interpolating between raw and
          L2/A-normalized snapshots; ``norm`` is ``L2Norm()`` or ``EnergyNorm(WeightedInnerProduct(matrix))``
          (``RowNorm``).
        - smoother_persistence_scales: Row scale by how well each snapshot
          survives weighted-Jacobi damping.
        - l2_row_norms / energy_row_norms: The underlying per-row norms.
        - apply_jacobi_damping: Batched weighted-Jacobi error damping,
          reused by ``smoother_persistence_scales`` and available directly
          for snapshot-generation strategies that want "algebraically
          smooth" probe vectors.
        - apply_jacobi_damping_trajectory: Same map, returning every
          intermediate sweep instead of only the final one, for strategies
          that need to select an arbitrary window of sweeps.

    Reused from ``.amg`` (not redefined here):
        - DenseTransferOperator: P/R backed by a dense tensor; satisfies the
          ``TransferOperator`` protocol. Import it from
          ``torchalg.preconditioners.implementations.amg``.

References:
    - Nikolopoulos, S., Kalogeris, I., Papadopoulos, V., & Stavroulakis, G.
      (2024). AI-enhanced iterative solvers for accelerating the solution of
      large-scale parametrized systems. International Journal for Numerical
      Methods in Engineering, 125(2), e7372. doi:10.1002/nme.7372 (preprint
      arXiv:2207.02543, 2022).
"""

from torchalg.utils.pod_basis import BasisRoute, fit_pod

from .coarsening import PODCoarseningStrategy
from .generators import (
    DampedSubspace,
    PlainCGErrors,
    PreconditionedCGErrors,
    SmoothedOperator,
    SnapshotSource,
    cg_error_snapshots,
    damped_subspace_iteration,
    pcg_error_snapshots,
    trial_span,
)
from .local_prolongator import (
    Floor,
    FrozenDepthMismatchError,
    FrozenFit,
    FrozenLevel,
    LocalProlongatorCoarsening,
    LocalProlongatorFit,
    MatrixSizeMismatchError,
    MemberNotSparseCsrError,
    MemberPatternMismatchError,
    NoFloor,
    NoFrozenLevelError,
    NonPositiveDiagonalError,
    NotSparseCsrError,
    PatternMismatch,
    PerMatrixFit,
    RelativeFloor,
    UnchainedLevelsError,
    fit_frozen_prolongator,
    fit_local_prolongator,
    freeze_local_prolongator,
    frozen_prolongator_amg,
    local_prolongator_amg,
    mean_member_matrix,
    pooled_ritz_candidates,
)
from .variants import (
    coarse_only_pod_preconditioner,
    pod2g_preconditioner,
    smoothed_pod_preconditioner,
)
from .weighting import (
    EnergyNorm,
    L2Norm,
    RowNorm,
    apply_jacobi_damping,
    apply_jacobi_damping_trajectory,
    energy_row_norms,
    l2_row_norms,
    power_norm_scales,
    smoother_persistence_scales,
)

__all__ = [
    # Preset
    "pod2g_preconditioner",
    "coarse_only_pod_preconditioner",
    "smoothed_pod_preconditioner",
    # Generators
    "DampedSubspace",
    "PlainCGErrors",
    "PreconditionedCGErrors",
    "SmoothedOperator",
    "SnapshotSource",
    "cg_error_snapshots",
    "damped_subspace_iteration",
    "pcg_error_snapshots",
    "trial_span",
    # Learned local prolongator
    "Floor",
    "FrozenDepthMismatchError",
    "FrozenFit",
    "FrozenLevel",
    "LocalProlongatorCoarsening",
    "LocalProlongatorFit",
    "MatrixSizeMismatchError",
    "MemberNotSparseCsrError",
    "MemberPatternMismatchError",
    "NonPositiveDiagonalError",
    "NoFloor",
    "NoFrozenLevelError",
    "NotSparseCsrError",
    "PatternMismatch",
    "PerMatrixFit",
    "RelativeFloor",
    "UnchainedLevelsError",
    "fit_frozen_prolongator",
    "fit_local_prolongator",
    "freeze_local_prolongator",
    "frozen_prolongator_amg",
    "local_prolongator_amg",
    "mean_member_matrix",
    "pooled_ritz_candidates",
    # Core
    "PODCoarseningStrategy",
    "BasisRoute",
    "fit_pod",
    # Weighting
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
