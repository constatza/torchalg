"""Learned local prolongator: smoothed aggregation whose tentative columns come from a fitted span.

Smoothed aggregation (SA) builds each aggregate's tentative columns from the near-null-space
candidates restricted to it. Here the candidates are the constant and a *fitted* span ``U`` of
slow error directions, and each aggregate keeps the leading left singular vectors of ``U``
restricted to it. That construction is Chow's aggregation multilevel method on smooth error
vectors (2006): sample vectors from relaxation or Lanczos, a truncated SVD per aggregate with a
relative threshold, one Jacobi smoothing of the prolongator, applied recursively; adaptive SA
(Brezina et al. 2004, 2005) restricts and orthonormalises its candidates per aggregate the
same way. Both compute their vectors on the matrix being solved. Here the vectors are fitted
once on the construction members of a matrix family (``pooled_ritz_candidates``: per member a
trial span drawn from a ``SnapshotSource`` and its lowest Ritz vectors, pooled over the
members) and reused unchanged on every other member. On a held-out matrix of the family the
hierarchy is built with no further learning:

1. aggregate the level (strength threshold ``theta``; from the second level on, the graph of
   aggregates of the finer level, so one aggregate's dofs never split);
2. per aggregate, the normalised constant plus the leading left singular vectors of the other
   candidates restricted to the aggregate and projected off the constant, those above the
   ``Floor`` and above the rounding-noise guard of the dtype; at most
   ``MAX_LEARNED_PER_AGGREGATE`` and at most one fewer than the aggregate's dof count (the
   constant already spans one dimension of it); a variable count per aggregate;
3. one weighted-Jacobi smoothing of the tentative prolongator, then the Galerkin product;
4. the next level's candidates are the coarse coefficients ``Q^T B`` of this level's.

The aggregate-local SVD is of an ``s x m`` block with ``s`` the aggregate size and ``m`` the
candidate count, so it is a batched ``m x m`` Gram-sized problem: no randomized SVD is needed
while ``m`` stays in the tens.

The fitted data are an immutable ``LocalProlongatorFit``; ``LocalProlongatorCoarsening`` applies
it to a matrix as a pure function and keeps no state between matrices or levels, so one
coarsening serves any number of held-out matrices in any order.

Public API:
    - ``Floor``: ``RelativeFloor(eta)`` or ``NoFloor()``, the SVD cut-off of the learned
      directions; both also cut at the dtype's rounding noise (``_noise_level``).
    - ``LocalProlongatorFit`` and ``fit_local_prolongator``: the immutable fitted candidates
      and the fit from construction members.
    - ``pooled_ritz_candidates``: the span, ``r`` Ritz vectors per member of the trial span
      its ``SnapshotSource`` draws.
    - ``LocalProlongatorCoarsening``: the ``CoarseningStrategy`` (and ``BuildsHierarchy``).
    - ``local_prolongator_amg``: the preset, a V-cycle on that coarsening.

References:
    - Chow, E. (2006). An aggregation multilevel method using smooth error vectors. SIAM J.
      Sci. Comput., 27(5), 1727-1741 (sample vectors, per-aggregate truncated SVD with a
      relative threshold, smoothed prolongator, multilevel).
    - Brezina, M., Falgout, R., MacLachlan, S., Manteuffel, T., McCormick, S., & Ruge, J.
      (2004). Adaptive smoothed aggregation (alpha-SA). SIAM J. Sci. Comput., 25(6), 1896-1920;
      and (2005) Adaptive smoothed aggregation (alpha-SA) multigrid. SIAM Review, 47(2),
      317-346 (candidates computed on the matrix, restricted and orthonormalised per aggregate).
    - Vanek, P., Mandel, J., & Brezina, M. (1996). Algebraic multigrid by smoothed aggregation
      for second and fourth order elliptic problems. Computing, 56(3), 179-196.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import assert_never

import torch

from torchalg.multigrid import AMGPreconditioner, VCycle
from torchalg.multigrid.depth import (
    CoarseningStop,
    CoarseSizeLimit,
    HierarchyDepth,
    coarsens_further,
    depth_met,
    ends_without_coarse_node,
    is_stalled,
)
from torchalg.multigrid.hierarchy import MultigridHierarchy, assemble_hierarchy
from torchalg.sparse.kernels.galerkin import form_sparse_sparse
from torchalg.sparse.preconditioners.amg._jacobi_omega import (
    PROLONGATION_NOMINAL,
    SMOOTHING_NOMINAL,
    jacobi_omega,
)
from torchalg.sparse.preconditioners.amg.aggregation import (
    sparse_smoothed_prolongation,
    sparse_strong_aggregation,
)
from torchalg.sparse.preconditioners.amg.coarse_solve import dense_lu_coarse_solver
from torchalg.sparse.preconditioners.amg.smoothers import resolve_jacobi_default
from torchalg.sparse.preconditioners.amg.transfer import SparseTransferOperator
from torchalg.utils.grad_mode import reject_autograd
from torchalg.utils.pod_basis import FixedRank, RouteFloor, TrialRoute, span_of
from torchalg.utils.span_selection import Preconditioned, select_ritz
from torchalg.utils.spans import Snapshots
from torchalg.utils.tentative import NoCoarseNodeError, require_coarse_node

from .generators import SmoothedOperator, SnapshotSource, trial_span

MAX_LEARNED_PER_AGGREGATE = 4
"""Learned directions kept per aggregate besides the constant."""

_MINIMUM_COUNT = 1


@dataclass(frozen=True, slots=True)
class RelativeFloor:
    """Keep a learned direction whose singular value is at least ``eta`` times the largest one.

    The largest is taken over every aggregate of the level, so ``eta`` is one number for the
    level: aggregates whose learned part is small lose it, which keeps the coarse level small.
    The comparison is ``>=``, so ``eta = 1`` keeps exactly the dominant direction (and any tie
    with it). A direction below the rounding noise of the dtype is dropped whatever ``eta``
    (see ``NoFloor``).

    Attributes:
        eta (float): Fraction in ``(0, 1]``; ``1`` keeps only the dominant direction.

    Raises:
        ValueError: If ``eta`` is outside ``(0, 1]``.
    """

    eta: float

    def __post_init__(self) -> None:
        """Validate ``eta`` once."""
        if not 0.0 < self.eta <= 1.0:
            raise ValueError(f"eta must be in (0, 1], got {self.eta}")


@dataclass(frozen=True, slots=True)
class NoFloor:
    """Keep every learned direction (up to ``MAX_LEARNED_PER_AGGREGATE``) that is not rounding noise.

    Noise is a singular value below ``eps * s * ||B_a||_F`` of its aggregate ``a``, with ``eps``
    the dtype's machine epsilon, ``s`` the level's largest aggregate size and ``B_a`` the
    aggregate's candidate block; without that guard a ``float32`` matrix keeps rounding
    residue as directions and the coarse level grows past the fine one. An aggregate of ``s_a``
    dofs keeps at most ``s_a - 1`` learned directions: with the constant they would otherwise
    exceed its dimension.
    """


Floor = RelativeFloor | NoFloor
"""The cut-off of the per-aggregate learned directions: a closed set, handled exhaustively."""


def _require_at_least_one(name: str, value: int) -> None:
    if value < _MINIMUM_COUNT:
        raise ValueError(f"{name} must be >= {_MINIMUM_COUNT}, got {value}")


@dataclass(frozen=True, slots=True, eq=False)
class LocalProlongatorFit:
    """What is learned once per family: the candidate span and how it is cut and aggregated.

    Attributes:
        candidates (torch.Tensor): Learned directions ``U``, shape ``(n_dofs, m)`` with
            ``m >= 1``, finite and free of autograd; the constant is added at build time.
        floor (Floor): Cut-off of the learned directions per aggregate.
        theta (float): Strength-of-connection threshold of every level, in ``(0, 1)``.

    Raises:
        ValueError: If ``candidates`` is not a 2-D tensor with at least one column, is not
            finite, or ``theta`` is outside ``(0, 1)``.
        AutogradUnsupported: If ``candidates`` is tracked by autograd.
    """

    candidates: torch.Tensor
    floor: Floor
    theta: float

    def __post_init__(self) -> None:
        """Validate the span and the threshold once; builds trust them."""
        reject_autograd(self.candidates)
        if self.candidates.ndim != 2 or self.candidates.shape[1] < _MINIMUM_COUNT:
            raise ValueError(
                f"candidates must be (n_dofs, m) with m >= 1, got {tuple(self.candidates.shape)}"
            )
        if not bool(torch.isfinite(self.candidates).all()):
            raise ValueError("candidates must be finite")
        if not 0.0 < self.theta < 1.0:
            raise ValueError(f"theta must be in (0, 1), got {self.theta}")

    @property
    def n_dofs(self) -> int:
        """Rows of the matrices this fit applies to.

        Returns:
            int: Rows of ``candidates``.
        """
        return self.candidates.shape[0]


def pooled_ritz_candidates(
    operators: Sequence[SmoothedOperator],
    source: SnapshotSource,
    ritz_per_member: int,
    *,
    seed: int,
) -> torch.Tensor:
    """Orthonormal span of ``ritz_per_member`` smoother-aware Ritz vectors of every member.

    Two stages per member. The source draws a trial span (``trial_span``): plain CG errors,
    PCG errors or a damped block. Then the ``ritz_per_member`` lowest Ritz vectors of ``M A``
    on that span are kept (``Preconditioned`` metric, ``M`` the member's preconditioner),
    whatever the source: the reduction is a stage of the fit, not of a source, so sources of
    one trial dimension give spans of one size. The members' vectors are pooled and
    orthonormalised by the SVD trial route at its rounding floor, so members that overlap (a
    duplicate member, nearly equal matrices) add no invented direction: the result has fewer
    columns than ``len(operators) * ritz_per_member`` then. Member ``i`` draws with seed
    ``seed + i``.

    Cost:
        ``p`` members, ``n`` rows, ``z = nnz(A)``, ``t`` the source's trial dimension
        (``snapshots_per_member`` or ``width``, at most ``n``), ``k`` its steps or sweeps and
        ``r`` Ritz vectors per member: per member the source's ``k`` block products with ``A``
        (and applications of ``M`` unless the source is plain CG), the SVD of the ``t x n``
        block and ``select_ritz`` on ``t`` trial vectors; the pooled SVD adds ``O(n (p r)^2)``.
        ``W = p (W_source + 4 n t^2 + W_ritz) + O(n p^2 r^2)``, ``Q = O(p n t V)``,
        ``D = p (D_source + O(t^3))``, ``L = O(p k)`` and ``S = O(p)``.

        Complexity: ``O(p (k z t + n t^2))`` time, ``O(n t + n p r)`` memory (one member's
        trial span at a time).

        Roofline: the source's products are memory-bound, the SVD and the Ritz problem
        compute-bound.

        Work-depth: members run one after another; each is a short dependent chain.

    Args:
        operators (Sequence[SmoothedOperator]): Non-empty construction members, each a matrix
            with its preconditioner set up (``M`` symmetric positive definite).
        source (SnapshotSource): Where each member's trial span comes from.
        ritz_per_member (int): Ritz vectors kept per member, ``>= 1`` and at most the
            source's trial dimension.
        seed (int): Base seed.

    Returns:
        torch.Tensor: Orthonormal columns, shape ``(n, k)`` with ``k <= len(operators) *
        ritz_per_member``, ``k`` smaller only when the members' vectors are linearly dependent.

    Raises:
        ValueError: If ``operators`` is empty, ``ritz_per_member`` is ``< 1`` or exceeds the
            trial dimension.
    """
    _require_at_least_one("ritz_per_member", ritz_per_member)
    if not operators:
        raise ValueError("operators must not be empty")
    members = [
        select_ritz(
            trial_span(operator, source, seed + index),
            operator.matrix,
            FixedRank(ritz_per_member),
            Preconditioned(operator.preconditioner),
        ).basis
        for index, operator in enumerate(operators)
    ]
    return _orthonormal_pool(members)


def _orthonormal_pool(members: list[torch.Tensor]) -> torch.Tensor:
    """Orthonormal basis of the span of the members' columns; dependent columns add nothing."""
    pooled = Snapshots(torch.cat(members, dim=1).T.contiguous())
    return span_of(pooled, TrialRoute.SVD, RouteFloor()).basis.contiguous()


def fit_local_prolongator(
    operators: Sequence[SmoothedOperator],
    source: SnapshotSource,
    ritz_per_member: int,
    floor: Floor,
    theta: float,
    *,
    seed: int,
) -> LocalProlongatorFit:
    """Fit the learned span on the construction members of a family.

    Cost:
        That of ``pooled_ritz_candidates``: ``W = W_span``, ``Q = Q_span``, ``D = D_span``, ``L = L_span`` and
        ``S = S_span``, the validation of the result adding one finite check, ``2 n p r`` flops.

        Complexity: ``O(p (k z t + n t^2))`` time, ``O(n t + n p r)`` memory.

        Roofline: as ``pooled_ritz_candidates``.

        Work-depth: as ``pooled_ritz_candidates``.

    Args:
        operators (Sequence[SmoothedOperator]): Non-empty construction members, each a matrix
            with its preconditioner set up.
        source (SnapshotSource): Where each member's trial span comes from.
        ritz_per_member (int): Ritz vectors per member, ``>= 1``.
        floor (Floor): Cut-off of the learned directions per aggregate.
        theta (float): Strength-of-connection threshold in ``(0, 1)``.
        seed (int): Base seed.

    Returns:
        LocalProlongatorFit: The immutable fit, applied by ``LocalProlongatorCoarsening``.

    Raises:
        ValueError: As ``pooled_ritz_candidates`` and ``LocalProlongatorFit``.
    """
    return LocalProlongatorFit(
        pooled_ritz_candidates(operators, source, ritz_per_member, seed=seed), floor, theta
    )


@dataclass(frozen=True, slots=True, eq=False)
class _LevelState:
    """What a level hands to the next: its candidates and the node every dof belongs to.

    Attributes:
        candidates (torch.Tensor): Level candidates ``B``, shape ``(n_l, 1 + m)``, the constant
            first.
        node_of (torch.Tensor): For each dof, its node (the aggregate of the finer level);
            the identity on the finest level.
        n_nodes (int): Number of nodes, ``max(node_of) + 1``, known where the state is built
            so that the depth rule's stall test costs no device read.
    """

    candidates: torch.Tensor
    node_of: torch.Tensor
    n_nodes: int


def _threshold(floor: Floor, largest: torch.Tensor) -> torch.Tensor:
    """The floor's own cut-off on singular values, ``0`` for ``NoFloor``."""
    match floor:
        case RelativeFloor(eta=eta):
            return eta * largest
        case NoFloor():
            return torch.zeros_like(largest)
        case _:
            assert_never(floor)


def _noise_level(block: torch.Tensor, largest_aggregate: int) -> torch.Tensor:
    """Per-aggregate singular-value rounding noise ``eps * s * ||B_a||_F``, shape ``(a, 1)``."""
    scale = torch.linalg.matrix_norm(block, ord="fro")
    return torch.finfo(block.dtype).eps * largest_aggregate * scale.unsqueeze(1)


def _node_graph(A: torch.Tensor, node_of: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """``S^T |A| S`` for the dof-to-node map ``S``: duplicate node pairs summed, columns sorted."""
    rows = torch.repeat_interleave(
        torch.arange(A.shape[0], device=A.device), A.crow_indices().diff()
    )
    pairs = torch.stack([node_of[rows], node_of[A.col_indices()]])
    graph = torch.sparse_coo_tensor(
        pairs, A.values().abs(), size=(n_nodes, n_nodes), check_invariants=False
    )
    return graph.coalesce().to_sparse_csr()


def _node_aggregate(A: torch.Tensor, node_of: torch.Tensor, theta: float) -> torch.Tensor:
    """Aggregate of every dof; dofs of one node share it and ``-1`` marks an isolated node."""
    n_nodes = int(node_of.max()) + 1
    if n_nodes == A.shape[0]:
        return sparse_strong_aggregation(A, theta)[node_of]
    return sparse_strong_aggregation(_node_graph(A, node_of, n_nodes), theta)[node_of]


def _select_local(
    aggregate: torch.Tensor, candidates: torch.Tensor, floor: Floor
) -> tuple[torch.Tensor, _LevelState]:
    """Per-aggregate tentative prolongator ``P0`` and the next level's state.

    Per aggregate: the normalised constant, then the leading left singular vectors of the other
    candidates projected off it, those above the floor. A dof of an isolated node gets an empty
    row, as in SA.

    Raises:
        ValueError: If every node is isolated.
    """
    require_coarse_node(aggregate)
    n_dofs, n_candidates = candidates.shape
    order = torch.argsort(aggregate, stable=True)
    order = order[aggregate[order] >= 0]
    owner = aggregate[order]
    counts = torch.bincount(owner)
    n_aggregates, largest_aggregate = counts.numel(), int(counts.max())
    slot = (
        torch.arange(order.numel(), device=order.device) - (torch.cumsum(counts, 0) - counts)[owner]
    )
    block = candidates.new_zeros(n_aggregates, largest_aggregate, n_candidates)
    block[owner, slot] = candidates[order]
    constant = block[:, :, 0]
    constant = constant / torch.linalg.vector_norm(constant, dim=1, keepdim=True)
    rest = block[:, :, 1:] - constant.unsqueeze(2) * (constant.unsqueeze(1) @ block[:, :, 1:])
    directions, singular, _ = torch.linalg.svd(rest, full_matrices=False)
    kept = min(MAX_LEARNED_PER_AGGREGATE, singular.shape[1])
    cut = torch.maximum(
        _threshold(floor, singular[:, 0].max()), _noise_level(block, largest_aggregate)
    )
    rank = torch.arange(kept, device=order.device)
    learned = (singular[:, :kept] >= cut) & (rank < (counts - 1).unsqueeze(1))
    keep = torch.cat([torch.ones_like(learned[:, :1]), learned], dim=1)
    basis = torch.cat([constant.unsqueeze(2), directions[:, :, :kept]], dim=2)
    column = torch.full(keep.shape, -1, dtype=torch.long, device=keep.device)
    column[keep] = torch.arange(int(keep.sum()), device=keep.device)  # aggregate-major numbering
    n_coarse = int(keep.sum())
    columns = torch.full((n_dofs, keep.shape[1]), -1, dtype=torch.long, device=keep.device)
    values = candidates.new_zeros(n_dofs, keep.shape[1])
    columns[order] = column[owner]
    values[order] = basis[owner, slot]
    present = columns >= 0  # row-major: rows ascending, columns ascending within a row
    row_pointers = candidates.new_zeros(n_dofs + 1, dtype=torch.long)
    row_pointers[1:] = torch.cumsum(present.sum(dim=1), 0)
    tentative = torch.sparse_csr_tensor(
        row_pointers,
        columns[present],
        values[present],
        size=(n_dofs, n_coarse),
        check_invariants=False,
    )
    coarse_candidates = (basis.transpose(1, 2) @ block)[keep]
    node_of = torch.arange(n_aggregates, device=keep.device).unsqueeze(1).expand_as(keep)[keep]
    return tentative, _LevelState(coarse_candidates, node_of, n_aggregates)


class LocalProlongatorCoarsening:
    """SA coarsening with a learned per-aggregate tentative prolongator at every level.

    Built from an already fitted ``LocalProlongatorFit``, so an instance is always ready and
    never changes: ``build_hierarchy`` and ``build_transfer`` are pure functions of the matrix
    and the fit. Sparse CSR matrices only, of the fit's size; the fit's span lives on the
    matrix's device and dtype for the build.

    Satisfies ``CoarseningStrategy`` and ``BuildsHierarchy``: ``AMGPreconditioner`` calls
    ``build_hierarchy``, which threads each level's candidates to the next.

        >>> source = DampedSubspace(width=26, sweeps=10, qr_every=5)
        >>> fit = fit_local_prolongator(members, source, 16, RelativeFloor(0.3), 0.08, seed=0)
        >>> amg = local_prolongator_amg(fit, CoarseSizeLimit(max_coarse=800))
        >>> amg.setup(A_held_out)

    Args:
        fit (LocalProlongatorFit): The family's fitted candidates.
    """

    def __init__(self, fit: LocalProlongatorFit) -> None:
        """Hold the fit.

        Args:
            fit (LocalProlongatorFit): The family's fitted candidates.
        """
        self._fit = fit

    @property
    def fit(self) -> LocalProlongatorFit:
        """The fitted candidates.

        Returns:
            LocalProlongatorFit: The fit passed at construction.
        """
        return self._fit

    def _fine_state(self, A: torch.Tensor) -> _LevelState:
        """The finest level's candidates ``[1, U]`` and the identity node map for ``A``.

        Raises:
            ValueError: If ``A`` is not a sparse CSR matrix of the fit's size.
        """
        if A.layout != torch.sparse_csr or A.shape != (self._fit.n_dofs, self._fit.n_dofs):
            raise ValueError(
                f"matrix must be sparse CSR of shape ({self._fit.n_dofs}, {self._fit.n_dofs}), "
                f"got {A.layout} {tuple(A.shape)}"
            )
        learned = self._fit.candidates.to(device=A.device, dtype=A.dtype)
        constant = torch.ones(A.shape[0], 1, dtype=A.dtype, device=A.device)
        return _LevelState(
            torch.cat([constant, learned], dim=1),
            torch.arange(A.shape[0], device=A.device),
            A.shape[0],
        )

    def _build_level(
        self, A: torch.Tensor, state: _LevelState
    ) -> tuple[torch.Tensor, SparseTransferOperator, _LevelState]:
        aggregate = _node_aggregate(A, state.node_of, self._fit.theta)
        tentative, coarse_state = _select_local(aggregate, state.candidates, self._fit.floor)
        omega = jacobi_omega(A, PROLONGATION_NOMINAL, None)
        prolongation = sparse_smoothed_prolongation(A, tentative, omega)
        return (
            form_sparse_sparse(prolongation, A),
            SparseTransferOperator(prolongation),
            coarse_state,
        )

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, SparseTransferOperator]:
        """Build one coarse level of ``A`` as the finest level.

        Cost:
            One coarse level, setup only. ``n`` rows, ``z = nnz(A)``, ``z_S`` strong entries, ``m``
            candidate columns (the constant included), ``a`` aggregates of at most ``s`` dofs,
            ``P_a`` Arnoldi passes of 15 steps (1 to 2; 0 with a fixed damping or a memo hit),
            ``W_gal`` the Galerkin product's work and ``W_arn`` the Arnoldi passes':
            ``W = 2 z + W_arn + O(a s m^2) + W_gal`` (the smoothing product ``A P0``, the projection
            off the constant, the batched SVD of ``a`` blocks ``s x m`` and ``Q^T B``, then the
            Galerkin product), ``Q = O(z (V + w) + a s m V)`` with ``V = 8`` bytes and
            ``w`` the index width, ``D = 3 n + z_S + P_a 120 (ceil(log2 n) + 1) + O(m^3)`` (the
            host-sequential aggregation, the Arnoldi recurrence and the SVD of one block),
            ``L = O(P_a) + O(1)`` and ``S = P_a + 12`` (the Arnoldi reads, then the aggregate,
            kept-direction and largest-aggregate counts and the isolation test).

            Breakdown: the aggregation is a graph step (``W = 0``, ``I = O(n + z_S)``); the
            learned part is the batched SVD, ``O(a s m^2) = O(n m^2)`` flops, small dense
            problems of at most ``s x m``.

            Complexity: ``O(z + P_a 15 (z + 15 n) + n m^2 + W_gal)`` time, ``O(z + a s m)`` memory.

            Roofline: the SA stages are memory-bound (W/Q below 1); the batched SVD is
            compute-bound at about ``m`` flops per byte.

            Work-depth: the aggregation is sequential; the batched SVD parallelizes over
            aggregates.

        Args:
            A (torch.Tensor): Fine-grid matrix, sparse CSR of the fit's size. Named to match
                the ``CoarseningStrategy`` protocol.

        Returns:
            tuple[torch.Tensor, SparseTransferOperator]: ``(A_coarse, transfer)``.

        Raises:
            ValueError: If ``A`` is not sparse CSR of the fit's size or has no strong
                connection.
        """
        coarse_matrix, transfer, _ = self._build_level(A, self._fine_state(A))
        return coarse_matrix, transfer

    def build_hierarchy(self, matrix: torch.Tensor, depth: HierarchyDepth) -> MultigridHierarchy:
        """Build levels until ``depth`` is satisfied, each against its finer level's candidates.

        Cost:
            ``N - 1`` levels, each ``build_transfer`` at its size: ``W = sum_l W_bt,l``,
            ``Q = sum_l Q_bt,l``, ``D = sum_l D_bt,l``, ``L = sum_l L_bt,l`` and
            ``S = sum_l S_bt,l``, with ``N`` the realized level count. The coarse level is wider than SA's (more
            than one column per aggregate), so ``C_op`` and ``C_g`` exceed SA's at equal
            aggregation.

            Breakdown: every level pays the SVD with the same ``m`` columns, so the learned part
            is ``O(n_l m^2)`` per level.

            Complexity: ``O(C_op z_0 (1 + 15 P_a) + n_0 m^2)`` time, ``O(C_op z_0)`` memory.

            Roofline: as ``build_transfer``.

            Work-depth: levels build one after another, so ``D`` sums over levels.

        Args:
            matrix (torch.Tensor): Finest matrix, sparse CSR of the fit's size.
            depth (HierarchyDepth): When coarsening stops: a level count, or a row limit on
                the coarsest matrix.

        Returns:
            MultigridHierarchy: The unprepared hierarchy.

        Raises:
            ValueError: If ``matrix`` is not sparse CSR of the fit's size, or a level has no
                strong connection.
        """
        state = self._fine_state(matrix)
        matrices, transfers = [matrix], []
        while coarsens_further(depth, len(matrices), matrices[-1].shape[0]):
            try:
                coarse_matrix, transfer, coarse_state = self._build_level(matrices[-1], state)
            except NoCoarseNodeError:
                if ends_without_coarse_node(depth, len(matrices)):
                    stop = CoarseningStop.NO_STRONG_CONNECTION
                    break
                raise
            if is_stalled(depth, state.n_nodes, coarse_state.n_nodes):
                stop = CoarseningStop.STALLED
                break
            state = coarse_state
            matrices.append(coarse_matrix)
            transfers.append(transfer)
        else:
            stop = depth_met(depth, len(matrices), matrices[-1].shape[0])
        return assemble_hierarchy(matrices, transfers, stop=stop)

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: ``"LocalProlongator(m=<columns>, floor=<floor>, theta=<theta>)"``.
        """
        return (
            f"LocalProlongator(m={self._fit.candidates.shape[1]}, "
            f"floor={self._fit.floor}, theta={self._fit.theta})"
        )


def local_prolongator_amg(
    fit: LocalProlongatorFit, depth: CoarseSizeLimit, n_pre: int = 2, n_post: int = 2
) -> AMGPreconditioner:
    """Sparse AMG V-cycle on a learned local prolongator, weighted-Jacobi smoothing.

    Wired as ``vcycle_amg`` is, with ``LocalProlongatorCoarsening`` in place of the aggregation:
    spectral Jacobi damping, a dense LU on the coarsest level.

    Cost:
        Setup (``AMGPreconditioner.setup``):
            ``N - 1`` ``LocalProlongatorCoarsening`` levels (``build_transfer``'s Cost), one
            ``JacobiSmoother.prepare`` per level and the densified coarsest LU, as ``vcycle_amg``:
            ``W = sum_l (W_bt,l + z_l + 3 n_l) + 2c^3 / 3``, ``Q = sum_l (Q_bt,l + O(z_l (V + w))) + 2Vc^2``,
            ``D = sum_l D_bt,l + c``, ``L = sum_l (L_bt,l + 19) + 2`` and ``S = sum_l S_bt,l + 1``,
            with ``c`` the coarsest order and ``N`` the realized level count.

            Complexity: ``O(C_op z_0 + n_0 m^2 + c^3)`` time, ``O(C_op z_0 + c^2)`` memory.

            Roofline: ``sum W / sum Q`` below 1 flop per byte except the dense LU.

            Work-depth: the host-sequential aggregation per level and the LU chain bound ``W / D``.
        Apply, per call with ``k`` columns, one V-cycle (``VCycle``'s Cost):
            ``W = sum_l [2(a + b) z_l + 3(a + b) n_l + 4 p_l] k + 2c^2 k`` with ``a = n_pre``,
            ``b = n_post`` and ``p_l`` the prolongator entries, ``Q = sum_l [(a + b) z_l (V + w) + 2 p_l (V + w) + 9 (a + b) V n_l k] + V c^2``,
            ``D = sum_l (a + b + 3)(ceil(log2 m_l) + 4) + 2c`` with ``m_l`` the largest row count,
            ``L = sum_l [4(a + b) + 2] + 1`` and ``S = 0``.

            Complexity: ``O(C_op z_0 (a + b) k + c^2 k)`` time, ``O(C_g n_0 k)`` workspace;
            ``C_op`` exceeds SA's because the coarse level has more than one column per aggregate.

            Roofline: about 0.15 flops per byte, memory-bound.

            Work-depth: one dependent chain through the levels.

    Args:
        fit (LocalProlongatorFit): The family's fitted candidates.
        depth (CoarseSizeLimit): Coarsen until the coarsest matrix has at most
            ``depth.max_coarse`` rows (``depth.max_levels`` caps the level count). The learned
            levels are wider than SA's, so the same limit gives a deeper hierarchy.
        n_pre (int): Pre-smoothing sweeps.
        n_post (int): Post-smoothing sweeps.

    Returns:
        AMGPreconditioner: Call ``.setup(A)`` with a sparse CSR matrix of the fit's size.
    """
    return AMGPreconditioner(
        coarsening=LocalProlongatorCoarsening(fit),
        cycle=VCycle(
            resolve_jacobi_default(None, None, SMOOTHING_NOMINAL),
            n_pre=n_pre,
            n_post=n_post,
            coarse_solver_factory=dense_lu_coarse_solver,
        ),
        depth=depth,
        linear=True,
    )
