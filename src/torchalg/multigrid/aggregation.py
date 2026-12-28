"""Smoothed-aggregation coarsening, shared by the dense and sparse AMG trees.

``AggregationCoarseningCore`` is the five-step SA-AMG level build (Vanek, Mandel & Brezina
1996: strength, aggregation, tentative prolongation, smoothed prolongation, Galerkin
product) with the near-null-space bookkeeping of PyAMG: given or constant candidates,
``improve_candidates`` Gauss-Seidel sweeps on the fine level, one scalar candidate on the
fused strength-and-aggregation path, several candidates or dofs per node through node
strength and ``fit_candidates``. ``TargetDimensionCoarseningCore`` searches its theta for a
target coarse dimension. What differs between the trees is the storage format of the
kernels, one ``AggregationKernels`` (and ``TargetDimensionBackend``) record on the tree's
subclass; control flow, kernel order and arguments are the trees' common ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, assert_never

import torch

from torchalg.utils.tentative import (
    NearNullSpace,
    NoCoarseNodeError,
    ScalarTentative,
    require_coarse_node,
)
from torchalg.utils.theta_search import adaptive_theta_scan

from .depth import (
    CoarseningStop,
    coarsens_further,
    depth_met,
    ends_without_coarse_node,
    is_stalled,
)
from .hierarchy import MultigridHierarchy, assemble_hierarchy

if TYPE_CHECKING:
    from collections.abc import Callable

    from .depth import HierarchyDepth
    from .protocols import MultigridSmoother, TransferOperator

__all__ = [
    "IMPROVE_CANDIDATE_SWEEPS",
    "AggregationCoarseningCore",
    "AggregationKernels",
    "TargetDimensionBackend",
    "TargetDimensionCoarseningCore",
]

IMPROVE_CANDIDATE_SWEEPS = 4
"""PyAMG's ``improve_candidates`` default: four symmetric Gauss-Seidel sweeps on ``A x = 0``.

Relaxation damps the high-frequency part of each fine-level candidate, so ``B``
approaches the true near-null space. On ``D A D`` (a diagonally scaled Laplacian,
near-null space ``D^-1 1``) PCG drops from 90 to 14 iterations at n = 5 041, for about
5-8 % more setup; on Poisson-type matrices the count is unchanged.
"""


@dataclass(frozen=True, slots=True)
class AggregationKernels[T: TransferOperator]:
    """What one storage format contributes to an SA-AMG level build.

    Attributes:
        relaxation (Callable[[], MultigridSmoother]): The symmetric Gauss-Seidel smoother
            relaxing the fine-level candidates.
        scalar_aggregate (Callable[[torch.Tensor, float], torch.Tensor]): Strength and
            aggregation of one scalar candidate, ``(A, theta)`` to each node's aggregate.
        node_aggregate (Callable[[torch.Tensor, int, float], torch.Tensor]): Node strength
            and aggregation, ``(A, dofs_per_node, theta)`` to each node's aggregate.
        fit_candidates (Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]):
            Tentative prolongator and coarse candidates, ``(aggregate, vectors)``.
        indicator_tentative (Callable[[torch.Tensor, torch.Tensor], torch.Tensor]): The
            aggregate indicator matrix scaled by one scalar candidate.
        prolongation_omega (Callable[[torch.Tensor, float | torch.Tensor | None], torch.Tensor]):
            The prolongation smoother's Jacobi damping, ``(A, explicit)``.
        smoothed_prolongation (Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]):
            ``P = (I - omega D^-1 A) T``, ``(A, T, omega)``.
        galerkin (Callable[[torch.Tensor, torch.Tensor], torch.Tensor]): ``P^T A P``,
            ``(P, A)``.
        make_transfer (Callable[[torch.Tensor], T]): The level's transfer
            operator around ``P``.
    """

    relaxation: Callable[[], MultigridSmoother]
    scalar_aggregate: Callable[[torch.Tensor, float], torch.Tensor]
    node_aggregate: Callable[[torch.Tensor, int, float], torch.Tensor]
    fit_candidates: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
    indicator_tentative: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    prolongation_omega: Callable[[torch.Tensor, float | torch.Tensor | None], torch.Tensor]
    smoothed_prolongation: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    galerkin: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    make_transfer: Callable[[torch.Tensor], T]


class AggregationCoarseningCore[T: TransferOperator]:
    """Smoothed-aggregation coarsening over one tree's ``AggregationKernels``.

    Subclasses set ``_KERNELS`` and document the public algorithm and its cost.

    Args:
        theta (float): Strength-of-connection threshold theta in (0, 1).
        omega (float | torch.Tensor | None): Jacobi damping for the prolongation smoother;
            ``None`` is ``(4/3) / rho(D^-1 A)``.
        candidates (torch.Tensor | None): Fine-level near-null-space candidates ``(n, k)``,
            node-major, or ``None`` for ``kron(1, I_d)``.
        dofs_per_node (int): Dofs per node of the fine matrix (node-major rows).
        improve_candidates (int): Symmetric Gauss-Seidel sweeps relaxing the fine-level
            candidates on ``A x = 0``; 0 keeps them as given.
        tentative (ScalarTentative): Tentative columns of one scalar candidate.
    """

    _KERNELS: AggregationKernels[T]

    def __init__(
        self,
        theta: float = 0.25,
        omega: float | torch.Tensor | None = None,
        *,
        candidates: torch.Tensor | None = None,
        dofs_per_node: int = 1,
        improve_candidates: int = IMPROVE_CANDIDATE_SWEEPS,
        tentative: ScalarTentative = ScalarTentative.NORMALIZED,
    ) -> None:
        """Store the threshold, damping and fine-level near-null-space settings.

        Args:
            theta (float): Strength-of-connection threshold theta in (0, 1).
            omega (float | torch.Tensor | None): Jacobi damping, or ``None``
                for ``(4/3) / rho``.
            candidates (torch.Tensor | None): Fine-level candidates ``(n, k)``, or
                ``None`` for ``kron(1, I_d)``.
            dofs_per_node (int): Dofs per node of the fine matrix.
            improve_candidates (int): Fine-level relaxation sweeps on the candidates.
            tentative (ScalarTentative): Tentative columns of one scalar candidate.

        Raises:
            ValueError: If ``dofs_per_node`` is below 1 or ``improve_candidates`` negative.
        """
        if dofs_per_node < 1:
            raise ValueError(f"dofs_per_node must be at least 1, got {dofs_per_node}")
        if improve_candidates < 0:
            raise ValueError(f"improve_candidates must be at least 0, got {improve_candidates}")
        self._theta = theta
        self._omega = omega
        self._candidates = candidates
        self._dofs_per_node = dofs_per_node
        self._improve_candidates = improve_candidates
        self._tentative = tentative

    @property
    def theta(self) -> float:
        """Strength-of-connection threshold.

        Returns:
            float: The value passed at construction.
        """
        return self._theta

    @property
    def omega(self) -> float | torch.Tensor | None:
        """Prolongation-smoothing Jacobi damping.

        Returns:
            float | torch.Tensor | None: The value passed at construction; ``None`` means
                the per-matrix spectral-radius rule is used instead of a fixed value.
        """
        return self._omega

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: e.g. ``"AggregationCoarsening(theta=0.25, omega=0.67)"``,
                or ``"...omega=auto)"`` when omega is unset.
        """
        omega = self._omega
        if isinstance(omega, torch.Tensor):
            omega = omega.item()
        omega_text = "auto" if omega is None else f"{omega:.3g}"
        return f"AggregationCoarsening(theta={self._theta:.3g}, omega={omega_text})"

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, T]:
        """Build one coarse level from a fine-grid matrix A.

        Cost:
            ``fine_candidates`` (the relaxation of the candidates) plus one ``build_level``; ``W =
            W_fc + W_bl``, ``D = D_fc + D_bl``, ``Q = Q_fc + Q_bl``, ``L = L_fc + L_bl`` and ``S =
            S_fc + S_bl``.

            Complexity: that of ``build_level`` plus O(ν_c z k) for the candidates.

            Roofline: ΣW / ΣQ over both parts; memory-bound, integer-bound in the graph
            stages (``W = 0``).

            Work-depth: sequential in the aggregation (``D = 3 n + z_S``), as ``build_level``.

        Args:
            A (torch.Tensor): Fine-grid matrix ``A``, shape ``(n, n)``. Named to match the
                ``CoarseningStrategy`` protocol's parameter name exactly.

        Returns:
            tuple[torch.Tensor, T]: ``(A_coarse, transfer)``.
        """
        coarse_matrix, transfer, _ = self.build_level(A, self.fine_candidates(A))
        return coarse_matrix, transfer

    def fine_candidates(self, A: torch.Tensor) -> NearNullSpace:
        """The fine level's candidates: given or ``kron(1, I_d)``, then relaxed on ``A x = 0``.

        Cost:
            ``ν_c`` = ``improve_candidates`` symmetric Gauss-Seidel sweeps on the ``k``
            candidate columns of a level with ``n`` rows and ``z`` stored entries (the
            smoother's own Cost plus its ``prepare``); all quantities are 0 when ``ν_c`` is 0.
            ``W = ν_c (2 z + 7 n) k + (z - n) k``, ``Q = ν_c (z + n) (V + w) + O(ν_c V n k)``,
            ``D = ν_c (lv_f + lv_b + 3)``, ``L = 5 ν_c + O(1)`` (unverified), ``S = 0``.

            Complexity: O(ν_c z k) time, O(n k) memory.

            Roofline: W/Q = 2 z k / (z (V + w)) = about 0.17 flops per byte for ``k = 1``,
            ``w = 4`` (memory-bound).

            Work-depth: W/D = ν_c (2 z + 7 n) k / D, level-limited: the triangular sweeps
            run ``lv_f + lv_b`` dependent levels per iteration.

        Args:
            A (torch.Tensor): Fine-grid matrix ``(n, n)``.

        Returns:
            NearNullSpace: The candidates the fine level aggregates against.

        Raises:
            ValueError: If ``candidates`` does not have ``n`` rows.
        """
        if self._candidates is None:
            candidates = NearNullSpace.constant(A, self._dofs_per_node)
        else:
            candidates = NearNullSpace(
                self._candidates.to(dtype=A.dtype, device=A.device), self._dofs_per_node
            )
        if candidates.vectors.shape[0] != A.shape[0]:
            raise ValueError(
                f"candidates have {candidates.vectors.shape[0]} rows, the matrix {A.shape[0]}"
            )
        if self._improve_candidates == 0:
            return candidates
        vectors = candidates.vectors
        relaxed = (
            self._KERNELS.relaxation()
            .prepare(A)
            .smooth(torch.zeros_like(vectors), vectors, self._improve_candidates)
        )
        return NearNullSpace(relaxed, candidates.dofs_per_node)

    def build_level(
        self, A: torch.Tensor, candidates: NearNullSpace
    ) -> tuple[torch.Tensor, T, NearNullSpace]:
        """Build one coarse level of ``A`` against ``candidates``.

        Cost:
            One coarse level, setup only. ``n`` rows, ``z = nnz(A)``, ``z_S`` strong entries,
            ``k`` candidate columns, ``a`` aggregates, ``P_a`` Arnoldi passes of ``m = 15``
            steps (1 to 2; 0 with a fixed ``omega`` or a memo hit), ``W_fit`` the tentative
            prolongator's work and ``W_gal`` the Galerkin product's:
            ``W = W_fit + P_a (2 z m + 2 n m (m + 1) + 25 m^3 + 3 n (m + 1)) + 2 n m (P_a - 1)
            + 2 z + W_gal`` (CPU modified Gram-Schmidt in the Arnoldi term),
            ``Q = O(z (V + w))`` per stage (the Galerkin product about twice),
            ``D = 3 n + z_S + P_a (m (m + 1) / 2) (ceil(log2 n) + 1) + O(log z)``,
            ``L = O(P_a m^2) + O(1)``, ``S = O(1)`` plus ``P_a`` spectral reads (unverified: the
            totals follow the sparse tree's ``build_transfer`` Cost, which the recorder checks).

            Breakdown: strength and aggregation are graph steps (no flops, ``I = O(n + z)`` index
            work, depth ``3 n + z_S``, host-sequential; node strength first when there are
            several candidates or dofs per node); tentative ``T`` by ``fit_candidates`` costs
            ``a s k (2 k + 3)`` flops, ``s`` the largest aggregate (algorithmic ``n k (2 k +
            3)``) or, for one scalar candidate with ``ScalarTentative.INDICATOR``, the indicator
            scaled by the candidate (no flops, ``I = O(n)``); smoothed prolongation
            ``(I - ω D^-1 A) T`` costs ``2 z`` (each entry of ``A`` meets one entry of ``T``);
            Galerkin ``W_gal = 2 Σ nnz(P_k:) + 2 Σ nnz((AP)_i:)``.

            Complexity: O(z + P_a m (z + n m) + W_gal) time, O(z + n k) memory; the coarse
            level is the next term of ``C_op``, ``z_{l+1} <= z``.

            Roofline: the integer stages (``W = 0``, ``I = O(z + n)``) are integer-bound, not
            a flop roofline; the flop stages have W/Q below 1 flop per byte (memory-bound).

            Work-depth: W/D is large for strength, smoothing and the Galerkin product
            (parallel); aggregation is sequential (``D = 3 n + z_S``) and bounds ``D``.

        Args:
            A (torch.Tensor): Level matrix ``(n, n)``.
            candidates (NearNullSpace): The level's near-null-space candidates.

        Returns:
            tuple[torch.Tensor, T, NearNullSpace]: The coarse matrix, the transfer and the
                coarse candidates.
        """
        kernels = self._KERNELS
        vectors = candidates.vectors
        if candidates.is_single_scalar:
            aggregate = kernels.scalar_aggregate(A, self._theta)
            tentative, coarse_vectors = self._scalar_tentative(aggregate, vectors)
        else:
            aggregate = kernels.node_aggregate(A, candidates.dofs_per_node, self._theta)
            tentative, coarse_vectors = kernels.fit_candidates(aggregate, vectors)
        omega = kernels.prolongation_omega(A, self._omega)
        prolongation = kernels.smoothed_prolongation(A, tentative, omega)
        coarse_matrix = kernels.galerkin(prolongation, A)
        return (
            coarse_matrix,
            kernels.make_transfer(prolongation),
            NearNullSpace(coarse_vectors, vectors.shape[1]),
        )

    def _scalar_tentative(
        self, aggregate: torch.Tensor, vectors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tentative ``T`` and coarse candidate of one scalar candidate ``(n, 1)``.

        Args:
            aggregate (torch.Tensor): Each node's aggregate, ``-1`` if isolated.
            vectors (torch.Tensor): The candidate, shape ``(n, 1)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``(T, coarse_vectors)``.

        Raises:
            ValueError: If every node is isolated (no strong connection at this level).
        """
        match self._tentative:
            case ScalarTentative.NORMALIZED:
                require_coarse_node(aggregate)
                return self._KERNELS.fit_candidates(aggregate, vectors)
            case ScalarTentative.INDICATOR:
                tentative = self._KERNELS.indicator_tentative(aggregate, vectors)
                coarse = torch.ones(
                    tentative.shape[1], 1, dtype=vectors.dtype, device=vectors.device
                )
                return tentative, coarse
            case _:
                assert_never(self._tentative)

    def build_hierarchy(self, matrix: torch.Tensor, depth: HierarchyDepth) -> MultigridHierarchy:
        """Build levels until ``depth`` is satisfied, each aggregating against its finer level's ``R``.

        Cost:
            ``fine_candidates`` once, then ``build_level`` for each of the ``L_l - 1`` coarse
            levels, ``l = 0 .. L_l - 2``: ``W = W_fc + Σ_l W_bl(z_l, n_l)``; ``Q = Q_fc + Σ_l
            Q_bl``, ``D = D_fc + Σ_l D_bl``, ``L = L_fc + Σ_l L_bl`` and ``S = S_fc + Σ_l S_bl``
            (each ``bl`` term at level ``l``). The operator complexity ``C_op = Σ z_l / z_0`` and
            grid complexity ``C_g = Σ n_l / n_0`` bound the sum when levels shrink geometrically.

            Complexity: O(C_op z_0 (1 + P_a m)) time, O(C_op z_0) memory.

            Roofline: ΣW / ΣQ over levels, memory-bound (W/Q below 1); the aggregation
            is integer-bound (``W = 0``).

            Work-depth: levels build one after another, so ``D`` sums over levels
            (sequential).

        Args:
            matrix (torch.Tensor): Finest matrix.
            depth (HierarchyDepth): When coarsening stops: a level count, or a row limit on
                the coarsest matrix.

        Returns:
            MultigridHierarchy: The unprepared hierarchy.
        """
        candidates = self.fine_candidates(matrix)
        matrices, transfers, block_sizes = [matrix], [], []
        while coarsens_further(depth, len(matrices), matrices[-1].shape[0]):
            try:
                coarse_matrix, transfer, coarse_candidates = self.build_level(
                    matrices[-1], candidates
                )
            except NoCoarseNodeError:
                if ends_without_coarse_node(depth, len(matrices)):
                    stop = CoarseningStop.NO_STRONG_CONNECTION
                    break
                raise
            if is_stalled(
                depth,
                matrices[-1].shape[0] // candidates.dofs_per_node,
                coarse_matrix.shape[0] // coarse_candidates.dofs_per_node,
            ):
                stop = CoarseningStop.STALLED
                break
            block_sizes.append(candidates.dofs_per_node)
            candidates = coarse_candidates
            matrices.append(coarse_matrix)
            transfers.append(transfer)
        else:
            stop = depth_met(depth, len(matrices), matrices[-1].shape[0])
        return assemble_hierarchy(matrices, transfers, block_sizes, stop=stop)


class _CoarseningBuilder[T: TransferOperator](Protocol):
    """A tree's ``AggregationCoarsening`` constructor, as the theta search calls it."""

    def __call__(
        self,
        theta: float = ...,
        omega: float | torch.Tensor | None = ...,
        *,
        improve_candidates: int = ...,
    ) -> AggregationCoarseningCore[T]:
        """The coarsening at ``theta`` with the given damping and candidate sweeps."""
        ...


@dataclass(frozen=True, slots=True)
class TargetDimensionBackend[T: TransferOperator]:
    """What one storage format contributes to the theta search.

    Attributes:
        coarsening_cls (_CoarseningBuilder[T]): The tree's
            ``AggregationCoarsening``, built once at the winning theta.
        cached_build (Callable[[torch.Tensor, float, float | None], tuple[torch.Tensor,
            T]]): That build memoized by ``(A, theta, omega)``.
        aggregate_at (Callable[[torch.Tensor], Callable[[float], torch.Tensor]]): For a
            matrix, the cheap strength-and-aggregation probe at a theta.
    """

    coarsening_cls: _CoarseningBuilder[T]
    cached_build: Callable[[torch.Tensor, float, float | None], tuple[torch.Tensor, T]]
    aggregate_at: Callable[[torch.Tensor], Callable[[float], torch.Tensor]]


class TargetDimensionCoarseningCore[T: TransferOperator]:
    """Reaches a target coarse dimension by searching an aggregation coarsening's theta.

    Subclasses set ``_BACKEND`` and document the search and its cost.

    Args:
        target_coarse_dim (int): Desired realized coarse dimension.
        theta_min (float): Lower bound of the ``theta`` search grid.
        theta_max (float): Upper bound of the ``theta`` search grid.
        step (float): Coarse-pass spacing of ``adaptive_theta_scan``.
        omega (float | None): Prolongation Jacobi-smoothing damping, forwarded to each
            candidate; ``None`` for the spectral rule.
        cache_candidates (bool): Memoize the winning candidate's build by ``(A, theta,
            omega)``.
    """

    _BACKEND: TargetDimensionBackend[T]

    def __init__(
        self,
        target_coarse_dim: int,
        *,
        theta_min: float,
        theta_max: float,
        step: float,
        omega: float | None = None,
        cache_candidates: bool = False,
    ) -> None:
        """Store the target dimension and search parameters; unbuilt until `build_transfer`.

        Args:
            target_coarse_dim (int): Desired realized coarse dimension.
            theta_min (float): Lower bound of the `theta` search grid.
            theta_max (float): Upper bound of the `theta` search grid.
            step (float): Grid spacing for the search.
            omega (float | None): Prolongation Jacobi-smoothing damping, or
                ``None`` for the spectral rule ``(4/3) / rho(D^-1 A)``.
            cache_candidates (bool): Share the winning candidate's full
                build across instances against the same matrix.
        """
        self._target_coarse_dim = target_coarse_dim
        self._theta_min = theta_min
        self._theta_max = theta_max
        self._step = step
        self._omega = omega
        self._cache_candidates = cache_candidates
        self._theta: float | None = None
        self._realized_coarse_dim: int | None = None

    @property
    def target_coarse_dim(self) -> int:
        """The requested coarse dimension.

        Returns:
            int: The value passed at construction.
        """
        return self._target_coarse_dim

    def realized_coarse_dim(self, A: torch.Tensor) -> int:
        """The actual coarse dimension the closest-matching theta produced.

        Triggers ``build_transfer(A)`` if the search hasn't run yet (lazy,
        cached - a second call never repeats the search).

        Args:
            A (torch.Tensor): Fine-grid matrix, forwarded to
                ``build_transfer`` only if not already built.

        Returns:
            int: The realized coarse dimension.
        """
        if self._realized_coarse_dim is None:
            self.build_transfer(A)
        assert self._realized_coarse_dim is not None
        return self._realized_coarse_dim

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: e.g. ``TargetDimensionCoarsening(target_coarse_dim=3, realized_coarse_dim=3)``,
                or a "not yet built" variant
                before the first ``build_transfer``/``realized_coarse_dim``
                call.
        """
        if self._realized_coarse_dim is None:
            return f"TargetDimensionCoarsening(target_coarse_dim={self._target_coarse_dim}, not yet built)"
        return (
            f"TargetDimensionCoarsening(target_coarse_dim={self._target_coarse_dim}, "
            f"realized_coarse_dim={self._realized_coarse_dim})"
        )

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, T]:
        """Search `theta`, then build the coarse level at the closest-matching value.

        The winning `theta` and its realized coarse dimension are cached as
        ``self._theta``/``self._realized_coarse_dim`` afterward, so callers that already
        have this object can read the result instead of triggering a second search.

        Cost:
            ``T`` dimension probes (the samples of ``adaptive_theta_scan``, at most 5000) plus one
            ``AggregationCoarseningCore.build_transfer`` (``bt``) at the winning ``theta`` with
            ``improve_candidates=0`` (skipped on a ``cache_candidates`` hit), ``z = nnz(A)``,
            ``z_S`` strong entries: ``W = W_bt``, ``I = T O(z) + I_bt``, ``Q = T O(z w) + Q_bt``,
            ``D = T (3 n + z_S) + D_bt`` (probes run one after another although they are
            independent), ``L = T L_probe + L_bt`` (``L_probe`` the launches of one strength and
            aggregation probe) and ``S = T S_probe + S_bt`` (``S_probe`` about 7: the realized
            dimension read and data-sized strength outputs).

            Breakdown: a probe is strength plus aggregation, no flops, ``O(z)`` index work and
            depth ``3 n + z_S``.

            Complexity: O(T z) plus that of ``bt`` time, O(z) memory beyond ``bt``.

            Roofline: probes are integer-bound (``W = 0``, ``I = O(T z)``); not a flop
            roofline. The final build is ``bt``'s (memory-bound).

            Work-depth: sequential; the probes and the aggregation loops set ``D``.

        Args:
            A (torch.Tensor): Fine-grid matrix ``A``, shape ``(n, n)``. Named to match the
                ``CoarseningStrategy`` protocol's parameter name exactly.

        Returns:
            tuple[torch.Tensor, T]: ``(A_coarse, transfer)`` from the
                candidate whose realized coarse dimension is closest to
                ``target_coarse_dim``.
        """
        theta, a_coarse, transfer = self._search(A)
        self._theta = theta
        self._realized_coarse_dim = int(a_coarse.shape[0])
        return a_coarse, transfer

    def _search(self, A: torch.Tensor) -> tuple[float, torch.Tensor, T]:
        """Adaptively scan the `theta` grid, keeping the closest match to `target_coarse_dim`.

        The sole extension point for swapping the search algorithm. Sampling uses a cheap
        dimension-only probe (strength and aggregation, skipping prolongation smoothing and
        the Galerkin product) for every candidate `theta`; the full
        `AggregationCoarsening.build_transfer` runs exactly once, at the winning `theta`.

        Args:
            A (torch.Tensor): Fine-grid matrix, shape ``(n, n)``.

        Returns:
            tuple[float, torch.Tensor, T]: ``(theta, A_coarse, transfer)``
                for the candidate whose realized coarse dimension is closest to
                ``target_coarse_dim``.
        """
        backend = self._BACKEND
        aggregate_at = backend.aggregate_at(A)

        def realized_dimension(theta: float) -> int:
            aggregate = aggregate_at(theta)
            return int(aggregate.max().item()) + 1 if aggregate.numel() else 0

        samples = adaptive_theta_scan(
            self._theta_min, self._theta_max, self._step, realized_dimension
        )
        theta = min(samples, key=lambda sample: abs(sample[1] - self._target_coarse_dim))[0]
        if self._cache_candidates:
            a_coarse, transfer = backend.cached_build(A, theta, self._omega)
        else:
            a_coarse, transfer = backend.coarsening_cls(
                theta=theta, omega=self._omega, improve_candidates=0
            ).build_transfer(A)
        return theta, a_coarse, transfer
