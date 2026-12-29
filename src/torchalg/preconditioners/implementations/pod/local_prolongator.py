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
members) and reused unchanged on every other member. A fit is one of two variants
(``LocalProlongatorFit``), which differ in what is left to do on a held-out matrix.

``PerMatrixFit`` keeps the span. On a held-out matrix the hierarchy is built with no further
learning:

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

``FrozenFit`` keeps no span. Steps 1, 2 and 4 run once, offline, on a reference matrix (the
entrywise mean of the construction members, ``mean_member_matrix``), and the fit stores each
level's aggregates and tentative prolongator ``P0``, the depth rule they were built under and
why that coarsening stopped. On a held-out matrix only step 3 runs: every stored ``P0`` is
smoothed with the current level matrix and the Galerkin product is formed. No aggregation and
no SVD is paid per matrix, the level sizes are the same on every member, and the result is
``O(nnz(P0))`` per level, one entry per dof, instead of the dense ``n x m`` span. This online
stage is what Trilinos MueLu calls tentative-prolongator reuse (reuse type ``tP``): keep the
aggregates and the tentative prolongator, redo the prolongator smoothing and the Galerkin
products.

The fit of either variant materialises the pooled dense span (``n x m`` with ``m`` at most
members times Ritz vectors per member): the per-aggregate SVD is taken of the span
orthonormalised over all members, which needs the members' cross Gram matrix and so every
member's vectors at once. At ``n = 10^6`` and ``m = 8 * 16 = 128`` that is ``1.0`` GB in
float64, about ``3`` GB at the peak of the pooling SVD (the span, its transposed copy and the
factor); the level-1 padded aggregate blocks add ``8 n (1 + m) s_max / s_mean`` bytes. A
``FrozenFit`` drops all of it when the fit returns; a ``PerMatrixFit`` holds the span for
every setup.

The fitted data are immutable; ``LocalProlongatorCoarsening`` applies a fit to a matrix as a
pure function and keeps no state between matrices or levels, so one coarsening serves any
number of held-out matrices in any order.

Public API:
    - ``Floor``: ``RelativeFloor(eta)`` or ``NoFloor()``, the SVD cut-off of the learned
      directions; both also cut at the dtype's rounding noise (``_noise_level``).
    - ``LocalProlongatorFit``: the closed union ``PerMatrixFit | FrozenFit``.
    - ``fit_local_prolongator``: the ``PerMatrixFit`` from construction members.
    - ``fit_frozen_prolongator``: the ``FrozenFit`` from construction members, through
      ``mean_member_matrix`` and ``freeze_local_prolongator``.
    - ``MemberPatternMismatchError``: construction members that have no entrywise mean.
    - ``pooled_ritz_candidates``: the span, ``r`` Ritz vectors per member of the trial span
      its ``SnapshotSource`` draws.
    - ``LocalProlongatorCoarsening``: the ``CoarseningStrategy`` (and ``BuildsHierarchy``).
    - ``local_prolongator_amg`` and ``frozen_prolongator_amg``: the presets, a V-cycle on that
      coarsening; the frozen one takes no depth, its fit holds it.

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
    - Berger-Vergiat, L., Glusa, C. A., Hu, J. J., Mayr, M., Prokopenko, A., Siefert, C. M.,
      Tuminaro, R. S., & Wiesner, T. A. (2019). MueLu User's Guide. Sandia report
      SAND2019-0537, reuse options (``reuse: type = tP``: the tentative prolongator is kept, the smoothed
      prolongator and the coarse matrices are rebuilt).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from typing import assert_never

import torch

from torchalg.multigrid import AMGPreconditioner, VCycle
from torchalg.multigrid.depth import (
    CoarseningStop,
    CoarseSizeLimit,
    HierarchyDepth,
    LevelCount,
    coarsens_further,
    depth_met,
    ends_without_coarse_node,
    is_stalled,
)
from torchalg.multigrid.hierarchy import MultigridHierarchy, assemble_hierarchy
from torchalg.sparse.kernels.diagonal import sparse_diagonal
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
class PerMatrixFit:
    """The candidate span and how it is cut and aggregated on every matrix it is applied to.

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


class NotSparseCsrError(ValueError):
    """A matrix the learned local prolongator works on is not stored as sparse CSR.

    Attributes:
        role (str): What the matrix is to the caller.
        layout (torch.layout): The layout it has.
    """

    def __init__(self, role: str, layout: torch.layout) -> None:
        """Record the matrix and its layout.

        Args:
            role (str): What the matrix is to the caller.
            layout (torch.layout): The layout it has.
        """
        super().__init__(f"{role} must be sparse CSR, got {layout}")
        self.role = role
        self.layout = layout


class MemberNotSparseCsrError(NotSparseCsrError):
    """A construction member is not stored as sparse CSR.

    Attributes:
        member (int): Position of the first such member among the given ones.
    """

    def __init__(self, member: int, layout: torch.layout) -> None:
        """Record which member it is and its layout.

        Args:
            member (int): Position of the member.
            layout (torch.layout): The layout it has.
        """
        super().__init__(f"construction member {member}", layout)
        self.member = member


class MatrixSizeMismatchError(ValueError):
    """A matrix has another size than the fit it is to be set up with.

    Attributes:
        expected (int): Rows of the matrices the fit applies to.
        shape (tuple[int, ...]): Shape of the matrix that was given.
    """

    def __init__(self, expected: int, shape: tuple[int, ...]) -> None:
        """Record both sizes.

        Args:
            expected (int): Rows of the matrices the fit applies to.
            shape (tuple[int, ...]): Shape of the matrix that was given.
        """
        super().__init__(f"matrix must be of shape ({expected}, {expected}), got {shape}")
        self.expected = expected
        self.shape = shape


class FrozenDepthMismatchError(ValueError):
    """A frozen fit is asked for another depth than that of its stored levels.

    Attributes:
        stored (LevelCount): The depth of every hierarchy of the fit.
        requested (HierarchyDepth): The depth that was asked for.
    """

    def __init__(self, stored: LevelCount, requested: HierarchyDepth) -> None:
        """Record both depths.

        Args:
            stored (LevelCount): The depth of every hierarchy of the fit.
            requested (HierarchyDepth): The depth that was asked for.
        """
        super().__init__(f"a frozen fit rebuilds its stored levels ({stored}), got {requested}")
        self.stored = stored
        self.requested = requested


class NoFrozenLevelError(ValueError):
    """A frozen fit was given no coarsened level."""

    def __init__(self) -> None:
        """Set the one message of this failure."""
        super().__init__("a frozen fit needs at least one coarsened level")


class UnchainedLevelsError(ValueError):
    """The columns of a frozen level are not the rows of the next one.

    Attributes:
        level (int): Position of the finer of the two levels.
        columns (int): Columns of its tentative prolongator.
        rows (int): Rows of the next level's tentative prolongator.
    """

    def __init__(self, level: int, columns: int, rows: int) -> None:
        """Record where the chain breaks.

        Args:
            level (int): Position of the finer of the two levels.
            columns (int): Columns of its tentative prolongator.
            rows (int): Rows of the next level's tentative prolongator.
        """
        super().__init__(
            f"levels {level} and {level + 1} do not chain: {columns} columns feed {rows} rows"
        )
        self.level = level
        self.columns = columns
        self.rows = rows


@dataclass(frozen=True, slots=True, eq=False)
class FrozenLevel:
    """One level of a frozen hierarchy: what coarsening the reference matrix decided there.

    Attributes:
        aggregate (torch.Tensor): Aggregate of every dof of the level, shape ``(n_l,)``,
            ``-1`` for a dof of an isolated node. No setup reads it (``tentative`` carries
            all a setup needs); it is the record of the coarsening that produced
            ``tentative``, which has several columns per aggregate and so does not show the
            aggregates itself.
        tentative (torch.Tensor): Tentative prolongator ``P0``, sparse CSR of shape
            ``(n_l, n_{l+1})`` with at most one entry per row, orthonormal columns.

    Raises:
        NotSparseCsrError: If ``tentative`` is not sparse CSR.
        ValueError: If ``aggregate`` does not have one entry per row of ``tentative``.
        AutogradUnsupported: If ``tentative`` is tracked by autograd.
    """

    aggregate: torch.Tensor
    tentative: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the pair once; setups trust it."""
        reject_autograd(self.tentative)
        if self.tentative.layout != torch.sparse_csr:
            raise NotSparseCsrError("tentative", self.tentative.layout)
        if self.aggregate.shape != (self.tentative.shape[0],):
            raise ValueError(
                f"aggregate must have one entry per row of tentative "
                f"({self.tentative.shape[0]}), got {tuple(self.aggregate.shape)}"
            )


@dataclass(frozen=True, slots=True, eq=False)
class FrozenFit:
    """Aggregates and tentative prolongators fixed on a reference matrix, for every level.

    Holds no candidate span: a setup only smooths each ``tentative`` with its level matrix and
    forms the Galerkin product, so every matrix gets the level sizes of the reference.

    A matrix it is set up with must have the fit's size (``MatrixSizeMismatchError``); its
    sparsity pattern may differ from the construction members'. The smoothed prolongator
    ``P = (I - omega D^-1 A) P0`` takes the pattern of the matrix at hand, and ``P^T A P`` is
    symmetric positive semidefinite for any symmetric positive definite ``A``, definite
    when ``P`` keeps full column rank; nothing in that depends on the pattern the
    aggregates were formed on, so the V-cycle stays a symmetric preconditioner. Only the
    quality of the aggregates is tied to the reference pattern.

    The stored levels are the depth: every setup has exactly ``len(levels) + 1`` levels,
    whatever rule the reference matrix was coarsened under.

    Attributes:
        levels (tuple[FrozenLevel, ...]): One entry per coarsened level, finest first, at
            least one; the columns of each ``tentative`` are the rows of the next.
        stop (CoarseningStop): Why the coarsening of the reference matrix ended below the
            last of ``levels``.

    Raises:
        NoFrozenLevelError: If ``levels`` is empty.
        UnchainedLevelsError: If two consecutive levels do not chain.
    """

    levels: tuple[FrozenLevel, ...]
    stop: CoarseningStop

    def __post_init__(self) -> None:
        """Validate the chain of levels once."""
        if not self.levels:
            raise NoFrozenLevelError
        for level, (fine, coarse) in enumerate(pairwise(self.levels)):
            if fine.tentative.shape[1] != coarse.tentative.shape[0]:
                raise UnchainedLevelsError(
                    level, fine.tentative.shape[1], coarse.tentative.shape[0]
                )

    @property
    def n_dofs(self) -> int:
        """Rows of the matrices this fit applies to.

        Returns:
            int: Rows of the finest ``tentative``.
        """
        return self.levels[0].tentative.shape[0]

    @property
    def depth(self) -> LevelCount:
        """The depth of every hierarchy of this fit, derived from the stored levels.

        Returns:
            LevelCount: One level more than there are stored tentative prolongators.
        """
        return LevelCount(len(self.levels) + 1)


type LocalProlongatorFit = PerMatrixFit | FrozenFit
"""What is learned once per family: a closed set, applied exhaustively by the coarsening."""


class PatternMismatch(StrEnum):
    """How a construction member differs from the first one."""

    SIZE = "size"
    """Another shape."""
    SPARSITY = "sparsity"
    """The same shape, other stored positions."""


class NonPositiveDiagonalError(ValueError):
    """A construction member has no positive mean diagonal to be normalised by.

    Attributes:
        member (int): Position of the member among the given ones.
    """

    def __init__(self, member: int) -> None:
        """Record which member it is.

        Args:
            member (int): Position of the member.
        """
        super().__init__(f"construction member {member} has no positive mean diagonal")
        self.member = member


class MemberPatternMismatchError(ValueError):
    """Construction members have no entrywise mean: one differs in size or stored positions.

    Attributes:
        member (int): Position of the first differing member among the given ones.
        mismatch (PatternMismatch): How it differs from member 0.
    """

    def __init__(self, member: int, mismatch: PatternMismatch) -> None:
        """Record which member differs and how.

        Args:
            member (int): Position of the differing member.
            mismatch (PatternMismatch): How it differs from member 0.
        """
        super().__init__(f"construction member {member} differs from member 0 in {mismatch}")
        self.member = member
        self.mismatch = mismatch


def _mean_diagonal(matrix: torch.Tensor, member: int) -> torch.Tensor:
    """Mean diagonal entry of construction member ``member``, positive for an SPD matrix.

    Raises:
        NonPositiveDiagonalError: If it is not a positive finite number.
    """
    mean = sparse_diagonal(matrix).mean()
    if not (torch.isfinite(mean) and mean > 0):
        raise NonPositiveDiagonalError(member)
    return mean


def mean_member_matrix(matrices: Sequence[torch.Tensor]) -> torch.Tensor:
    """Entrywise mean of sparse CSR matrices of one pattern, each divided by its mean diagonal.

    The reference matrix a ``FrozenFit`` is aggregated on. A mean over differing patterns
    would be a matrix of none of the members' graphs, so it is refused instead of unioned.

    Each member is divided by its mean diagonal entry before the mean is taken. The plain
    mean is dominated by the member with the largest entries (another unit system, a stiffer
    material), so that one member alone would decide the aggregates of the whole family.
    Strength of connection compares an entry with the diagonal, so equal mean diagonals give
    every member the same weight in exactly the quantity aggregation reads. The rule is one
    positive scalar per member: it keeps each member symmetric positive definite, treats the
    members alike whatever their order, and makes the reference unchanged when any member is
    multiplied by a positive factor.

    Off-diagonal entries of different sign in different members can still cancel in the
    mean: the reference then shows a weaker coupling there than any single member has.

    Cost:
        ``p`` matrices of ``z`` stored entries: ``W = 2 p z + p n`` (the diagonal means, one
        scaling per member and the sum),
        ``I = O(p (n + z))`` (the pattern comparisons), ``Q = O(p z (V + w))``,
        ``D = ceil(log2 p) + ceil(log2 n)``, ``L = O(p)`` and ``S = 3 p - 2`` (one read per
        comparison and per diagonal mean).

        Complexity: ``O(p z)`` time, ``O(p z)`` memory (the stacked values).

        Roofline: memory-bound, below 1 flop per byte.

        Work-depth: the entries are independent.

    Args:
        matrices (Sequence[torch.Tensor]): Non-empty, each sparse CSR.

    Returns:
        torch.Tensor: Sparse CSR with the shared pattern and the mean of the normalised
            values; its mean diagonal is 1.

    Raises:
        ValueError: If ``matrices`` is empty.
        MemberNotSparseCsrError: If a matrix is not sparse CSR.
        MemberPatternMismatchError: If a matrix differs from the first in shape or pattern.
        NonPositiveDiagonalError: If a matrix has no positive mean diagonal.
    """
    if not matrices:
        raise ValueError("matrices must not be empty")
    first = matrices[0]
    for index, matrix in enumerate(matrices):
        if matrix.layout != torch.sparse_csr:
            raise MemberNotSparseCsrError(index, matrix.layout)
        if matrix.shape != first.shape:
            raise MemberPatternMismatchError(index, PatternMismatch.SIZE)
        if not (
            torch.equal(matrix.crow_indices(), first.crow_indices())
            and torch.equal(matrix.col_indices(), first.col_indices())
        ):
            raise MemberPatternMismatchError(index, PatternMismatch.SPARSITY)
    values = torch.stack(
        [matrix.values() / _mean_diagonal(matrix, index) for index, matrix in enumerate(matrices)]
    ).mean(dim=0)
    return torch.sparse_csr_tensor(
        first.crow_indices(),
        first.col_indices(),
        values,
        size=tuple(first.shape),
        check_invariants=False,
    )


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
) -> PerMatrixFit:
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
        PerMatrixFit: The immutable fit, applied by ``LocalProlongatorCoarsening``.

    Raises:
        ValueError: As ``pooled_ritz_candidates`` and ``PerMatrixFit``.
    """
    return PerMatrixFit(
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


def _require_matrix(A: torch.Tensor, n_dofs: int) -> None:
    """Refuse a matrix a fit of ``n_dofs`` rows cannot be applied to.

    Raises:
        NotSparseCsrError: If ``A`` is not sparse CSR.
        MatrixSizeMismatchError: If ``A`` is not of shape ``(n_dofs, n_dofs)``.
    """
    if A.layout != torch.sparse_csr:
        raise NotSparseCsrError("matrix", A.layout)
    if A.shape != (n_dofs, n_dofs):
        raise MatrixSizeMismatchError(n_dofs, tuple(A.shape))


def _fine_state(A: torch.Tensor, fit: PerMatrixFit) -> _LevelState:
    """The finest level's candidates ``[1, U]`` and the identity node map for ``A``."""
    _require_matrix(A, fit.n_dofs)
    learned = fit.candidates.to(device=A.device, dtype=A.dtype)
    constant = torch.ones(A.shape[0], 1, dtype=A.dtype, device=A.device)
    return _LevelState(
        torch.cat([constant, learned], dim=1),
        torch.arange(A.shape[0], device=A.device),
        A.shape[0],
    )


def _smoothed_level(
    A: torch.Tensor, tentative: torch.Tensor
) -> tuple[torch.Tensor, SparseTransferOperator]:
    """The part of a level that depends on the matrix values: smooth ``P0``, then Galerkin."""
    omega = jacobi_omega(A, PROLONGATION_NOMINAL, None)
    prolongation = sparse_smoothed_prolongation(A, tentative, omega)
    return form_sparse_sparse(prolongation, A), SparseTransferOperator(prolongation)


@dataclass(frozen=True, slots=True, eq=False)
class _BuiltLevel:
    """One level coarsened from a span: its coarse matrix and transfer, and what it decided."""

    coarse_matrix: torch.Tensor
    transfer: SparseTransferOperator
    decided: FrozenLevel
    coarse_state: _LevelState


def _build_level(A: torch.Tensor, state: _LevelState, fit: PerMatrixFit) -> _BuiltLevel:
    aggregate = _node_aggregate(A, state.node_of, fit.theta)
    tentative, coarse_state = _select_local(aggregate, state.candidates, fit.floor)
    coarse_matrix, transfer = _smoothed_level(A, tentative)
    return _BuiltLevel(coarse_matrix, transfer, FrozenLevel(aggregate, tentative), coarse_state)


@dataclass(frozen=True, slots=True, eq=False)
class _Coarsened:
    """A matrix coarsened from a span under a depth rule, level by level."""

    matrices: list[torch.Tensor]
    transfers: list[SparseTransferOperator]
    decided: list[FrozenLevel]
    stop: CoarseningStop


def _coarsen(matrix: torch.Tensor, fit: PerMatrixFit, depth: HierarchyDepth) -> _Coarsened:
    """Coarsen ``matrix`` until ``depth`` is satisfied, each level on its finer one's candidates.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR of the fit's size, or a level that the
            depth rule does not excuse has no strong connection.
    """
    state = _fine_state(matrix, fit)
    matrices, transfers, decided = [matrix], [], []
    while coarsens_further(depth, len(matrices), matrices[-1].shape[0]):
        try:
            built = _build_level(matrices[-1], state, fit)
        except NoCoarseNodeError:
            if ends_without_coarse_node(depth, len(matrices)):
                stop = CoarseningStop.NO_STRONG_CONNECTION
                break
            raise
        if is_stalled(depth, state.n_nodes, built.coarse_state.n_nodes):
            stop = CoarseningStop.STALLED
            break
        state = built.coarse_state
        matrices.append(built.coarse_matrix)
        transfers.append(built.transfer)
        decided.append(built.decided)
    else:
        stop = depth_met(depth, len(matrices), matrices[-1].shape[0])
    return _Coarsened(matrices, transfers, decided, stop)


def _resmoothed(matrix: torch.Tensor, fit: FrozenFit) -> MultigridHierarchy:
    """The frozen levels on ``matrix``: per level one prolongator smoothing and Galerkin product."""
    _require_matrix(matrix, fit.n_dofs)
    matrices, transfers = [matrix], []
    for level in fit.levels:
        tentative = level.tentative.to(device=matrix.device, dtype=matrix.dtype)
        coarse_matrix, transfer = _smoothed_level(matrices[-1], tentative)
        matrices.append(coarse_matrix)
        transfers.append(transfer)
    return assemble_hierarchy(matrices, transfers, stop=fit.stop)


def freeze_local_prolongator(
    fit: PerMatrixFit, reference: torch.Tensor, depth: HierarchyDepth
) -> FrozenFit:
    """Fix the aggregates and tentative prolongators of ``fit`` on one reference matrix.

    Runs the per-matrix coarsening once on ``reference`` and keeps what it decided at every
    level; the span is not kept. On ``reference`` itself the frozen fit gives the hierarchy
    of ``fit``.

    Cost:
        That of ``LocalProlongatorCoarsening.build_hierarchy`` for a ``PerMatrixFit`` on
        ``reference``: ``W = sum_l W_bt,l``, ``Q = sum_l Q_bt,l``, ``D = sum_l D_bt,l``,
        ``L = sum_l L_bt,l`` and ``S = sum_l S_bt,l``.

        Complexity: ``O(C_op z_0 (1 + 15 P_a) + n_0 m^2)`` time; the result holds
        ``O(sum_l n_l)`` entries (one per dof and level, and the aggregate ids).

        Roofline: as ``LocalProlongatorCoarsening.build_transfer``.

        Work-depth: levels build one after another.

    Args:
        fit (PerMatrixFit): The fitted span with its floor and strength threshold.
        reference (torch.Tensor): Sparse CSR matrix of the fit's size the family is
            represented by, the mean of the construction members in
            ``fit_frozen_prolongator``.
        depth (HierarchyDepth): When coarsening of ``reference`` stops.

    Returns:
        FrozenFit: The levels and why the coarsening stopped.

    Raises:
        ValueError: If ``reference`` is not sparse CSR of the fit's size, a level has no
            strong connection, or ``depth`` asks for no coarse level on ``reference``.
    """
    coarsened = _coarsen(reference, fit, depth)
    return FrozenFit(tuple(coarsened.decided), coarsened.stop)


def fit_frozen_prolongator(
    operators: Sequence[SmoothedOperator],
    source: SnapshotSource,
    ritz_per_member: int,
    floor: Floor,
    theta: float,
    depth: HierarchyDepth,
    *,
    seed: int,
) -> FrozenFit:
    """Fit the frozen hierarchy of a family on the mean of its construction members.

    Three named steps: the span (``fit_local_prolongator``), the reference matrix
    (``mean_member_matrix`` of the members' matrices) and the coarsening of the reference
    with that span (``freeze_local_prolongator``). The pattern check comes first, so members
    without a mean are refused before any snapshot is drawn.

    Cost:
        ``fit_local_prolongator``, ``mean_member_matrix`` and ``freeze_local_prolongator``
        one after another: ``W = W_span + p z + W_freeze``, ``Q = Q_span + O(p z (V + w)) + Q_freeze``,
        ``D = D_span + D_freeze``, ``L = L_span + O(p) + L_freeze`` and
        ``S = S_span + 2 (p - 1) + S_freeze``.

        Complexity: ``O(p (k z t + n t^2) + C_op z + n m^2)`` time, ``O(n t + n p r)`` memory
        during the fit (the dense span); the result holds ``O(sum_l n_l)`` entries.

        Roofline: as ``pooled_ritz_candidates``.

        Work-depth: as ``pooled_ritz_candidates``, then the levels one after another.

    Args:
        operators (Sequence[SmoothedOperator]): Non-empty construction members, each a matrix
            with its preconditioner set up; all matrices of one sparsity pattern.
        source (SnapshotSource): Where each member's trial span comes from.
        ritz_per_member (int): Ritz vectors per member, ``>= 1``.
        floor (Floor): Cut-off of the learned directions per aggregate.
        theta (float): Strength-of-connection threshold in ``(0, 1)``.
        depth (HierarchyDepth): When coarsening of the reference matrix stops; every setup
            of the fit has the levels that gives.
        seed (int): Base seed.

    Returns:
        FrozenFit: The immutable fit, applied by ``LocalProlongatorCoarsening``.

    Raises:
        MemberPatternMismatchError: If the members' matrices differ in size or sparsity.
        ValueError: As ``fit_local_prolongator`` and ``freeze_local_prolongator``.
    """
    reference = mean_member_matrix([operator.matrix for operator in operators])
    span = fit_local_prolongator(operators, source, ritz_per_member, floor, theta, seed=seed)
    return freeze_local_prolongator(span, reference, depth)


class LocalProlongatorCoarsening:
    """SA coarsening with a learned per-aggregate tentative prolongator at every level.

    Built from an already fitted ``LocalProlongatorFit``, so an instance is always ready and
    never changes: ``build_hierarchy`` and ``build_transfer`` are pure functions of the matrix
    and the fit. Sparse CSR matrices only, of the fit's size; the fit's data live on the
    matrix's device and dtype for the build. A ``PerMatrixFit`` aggregates and cuts its span
    on every matrix; a ``FrozenFit`` only smooths its stored tentative prolongators.

    Satisfies ``CoarseningStrategy`` and ``BuildsHierarchy``: ``AMGPreconditioner`` calls
    ``build_hierarchy``, which threads each level's candidates to the next.

        >>> source = DampedSubspace(width=26, sweeps=10, qr_every=5)
        >>> depth = CoarseSizeLimit(max_coarse=800)
        >>> fit = fit_frozen_prolongator(
        ...     members, source, 16, RelativeFloor(0.3), 0.08, depth, seed=0
        ... )
        >>> amg = frozen_prolongator_amg(fit)
        >>> amg.setup(A_held_out)

    Args:
        fit (LocalProlongatorFit): The family's fit, of either variant.
    """

    def __init__(self, fit: LocalProlongatorFit) -> None:
        """Hold the fit.

        Args:
            fit (LocalProlongatorFit): The family's fit, of either variant.
        """
        self._fit = fit

    @property
    def fit(self) -> LocalProlongatorFit:
        """The fit.

        Returns:
            LocalProlongatorFit: The fit passed at construction.
        """
        return self._fit

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, SparseTransferOperator]:
        """Build one coarse level of ``A`` as the finest level.

        A ``FrozenFit`` smooths its stored finest ``P0`` and forms the Galerkin product: of the
        Cost below only ``2 z + W_arn + W_gal`` remains, with no aggregation and no SVD.

        Cost:
            A ``PerMatrixFit``, one coarse level, setup only. ``n`` rows, ``z = nnz(A)``, ``z_S`` strong entries, ``m``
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
        match self._fit:
            case PerMatrixFit() as fit:
                built = _build_level(A, _fine_state(A, fit), fit)
                return built.coarse_matrix, built.transfer
            case FrozenFit(levels=levels) as fit:
                _require_matrix(A, fit.n_dofs)
                return _smoothed_level(A, levels[0].tentative.to(device=A.device, dtype=A.dtype))
            case _:
                assert_never(self._fit)

    def build_hierarchy(self, matrix: torch.Tensor, depth: HierarchyDepth) -> MultigridHierarchy:
        """Build the hierarchy of ``matrix`` as the fit's variant prescribes.

        A ``PerMatrixFit`` builds levels until ``depth`` is satisfied, each against its finer
        level's candidates. A ``FrozenFit`` rebuilds exactly its stored levels, so ``depth``
        must be the count they give (``FrozenFit.depth``): the hierarchy has the reference's
        level sizes and stop reason on every matrix, and only the smoothing and Galerkin
        terms of the Cost below are paid.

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
                the coarsest matrix. For a ``FrozenFit``, the fit's ``depth``.

        Returns:
            MultigridHierarchy: The unprepared hierarchy.

        Raises:
            NotSparseCsrError: If ``matrix`` is not sparse CSR.
            MatrixSizeMismatchError: If ``matrix`` is not of the fit's size.
            NoCoarseNodeError: If a level that ``depth`` does not excuse has no strong
                connection.
            FrozenDepthMismatchError: If ``depth`` is not the ``FrozenFit``'s own.
        """
        match self._fit:
            case PerMatrixFit() as fit:
                coarsened = _coarsen(matrix, fit, depth)
                return assemble_hierarchy(
                    coarsened.matrices, coarsened.transfers, stop=coarsened.stop
                )
            case FrozenFit() as fit:
                if depth != fit.depth:
                    raise FrozenDepthMismatchError(fit.depth, depth)
                return _resmoothed(matrix, fit)
            case _:
                assert_never(self._fit)

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: ``"LocalProlongator(m=<columns>, floor=<floor>, theta=<theta>)"`` for a
            ``PerMatrixFit``, ``"FrozenLocalProlongator(rows=<rows per level>)"`` for a
            ``FrozenFit``.
        """
        match self._fit:
            case PerMatrixFit(candidates=candidates, floor=floor, theta=theta):
                return f"LocalProlongator(m={candidates.shape[1]}, floor={floor}, theta={theta})"
            case FrozenFit(levels=levels):
                rows = [levels[0].tentative.shape[0], *(lv.tentative.shape[1] for lv in levels)]
                return f"FrozenLocalProlongator(rows={rows})"
            case _:
                assert_never(self._fit)


def _vcycle_on(
    fit: LocalProlongatorFit, depth: HierarchyDepth, n_pre: int, n_post: int
) -> AMGPreconditioner:
    """V-cycle wired as ``vcycle_amg``: spectral Jacobi damping, dense LU on the coarsest level."""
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


def local_prolongator_amg(
    fit: PerMatrixFit, depth: CoarseSizeLimit, n_pre: int = 2, n_post: int = 2
) -> AMGPreconditioner:
    """Sparse AMG V-cycle on a per-matrix learned local prolongator, weighted-Jacobi smoothing.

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
        fit (PerMatrixFit): The family's fitted candidates.
        depth (CoarseSizeLimit): Coarsen until the coarsest matrix has at most
            ``depth.max_coarse`` rows (``depth.max_levels`` caps the level count). The learned
            levels are wider than SA's, so the same limit gives a deeper hierarchy.
        n_pre (int): Pre-smoothing sweeps.
        n_post (int): Post-smoothing sweeps.

    Returns:
        AMGPreconditioner: Call ``.setup(A)`` with a sparse CSR matrix of the fit's size.
    """
    return _vcycle_on(fit, depth, n_pre, n_post)


def frozen_prolongator_amg(fit: FrozenFit, n_pre: int = 2, n_post: int = 2) -> AMGPreconditioner:
    """Sparse AMG V-cycle on a frozen learned local prolongator, weighted-Jacobi smoothing.

    The cycle of ``local_prolongator_amg``. It takes no depth: the fit's levels were decided
    on its reference matrix, and every setup rebuilds exactly those.

    Cost:
        Setup (``AMGPreconditioner.setup``):
            Per stored level the Arnoldi estimate of the damping, the smoothing product
            ``A P0`` and the Galerkin product, then one ``JacobiSmoother.prepare`` per level
            and the densified coarsest LU; no aggregation and no SVD:
            ``W = sum_l (2 z_l + W_arn,l + W_gal,l + z_l + 3 n_l) + 2c^3 / 3``,
            ``Q = sum_l O(z_l (V + w)) + 2Vc^2``, ``D = sum_l P_a 120 (ceil(log2 n_l) + 1) + c``,
            ``L = sum_l (O(P_a) + 19) + 2`` and ``S = sum_l P_a + 1``, with ``c`` the coarsest
            order and ``P_a`` the Arnoldi passes of a level (1 to 2).

            Complexity: ``O(C_op z_0 (1 + 15 P_a) + c^3)`` time, ``O(C_op z_0 + c^2)`` memory.

            Roofline: ``sum W / sum Q`` below 1 flop per byte except the dense LU.

            Work-depth: the Arnoldi recurrence per level and the LU chain bound ``W / D``;
            no host-sequential aggregation.
        Apply, per call with ``k`` columns, one V-cycle (``VCycle``'s Cost):
            As ``local_prolongator_amg``:
            ``W = sum_l [2(a + b) z_l + 3(a + b) n_l + 4 p_l] k + 2c^2 k``,
            ``Q = sum_l [(a + b) z_l (V + w) + 2 p_l (V + w) + 9 (a + b) V n_l k] + V c^2``,
            ``D = sum_l (a + b + 3)(ceil(log2 m_l) + 4) + 2c``, ``L = sum_l [4(a + b) + 2] + 1``
            and ``S = 0``.

            Complexity: ``O(C_op z_0 (a + b) k + c^2 k)`` time, ``O(C_g n_0 k)`` workspace.

            Roofline: about 0.15 flops per byte, memory-bound.

            Work-depth: one dependent chain through the levels.

    Args:
        fit (FrozenFit): The family's frozen levels with their depth.
        n_pre (int): Pre-smoothing sweeps.
        n_post (int): Post-smoothing sweeps.

    Returns:
        AMGPreconditioner: Call ``.setup(A)`` with a sparse CSR matrix of the fit's size.
    """
    return _vcycle_on(fit, fit.depth, n_pre, n_post)
