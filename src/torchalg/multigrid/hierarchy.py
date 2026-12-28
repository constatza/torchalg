"""Multigrid hierarchy data model.

Ported from ``neuralls.domain.solver.preconditioners.implementations.amg.hierarchy``
with ``NDArray`` translated to ``torch.Tensor``. Stays
plain frozen dataclasses - not ``nn.Module`` - since the prepared hierarchy is
the state ``AMGPreconditioner.setup()`` builds and holds, not a buffer
registered directly on a module (see ``amg.py`` for the full
device/dtype-propagation reasoning).

Preparation is a type change, not a field fill: ``MultigridHierarchy`` is what a
coarsening strategy builds, ``PreparedLevels`` is every level prepared,
``PreparedHierarchy`` is what a cycle applies, so a half-prepared hierarchy cannot be
represented. ``prepare_hierarchy`` is the transition to ``PreparedLevels``; a cycle's
``prepare`` then decides the cycle's ``CycleForm`` once (``Compiled``, ``TorchCycle`` or
``Refused``; a move or a load leaves ``Undecided`` until the next ``prepare``) through
``PreparedLevels.exported``, the only way to a ``PreparedHierarchy``
(a setup algorithm's sub-hierarchies pass ``TorchCycle`` to it explicitly).

``MultigridHierarchy`` and ``PreparedLevels`` hold their levels structurally: a tuple of
fine levels (each with a transfer to the next coarser level) plus exactly one coarsest
level, so a hierarchy without a coarsest level, or with one in the middle, cannot be
represented. ``levels`` is their read-only fine-then-coarsest view. ``PreparedHierarchy``
holds a ``PreparedLevels`` and the form, nothing repeated.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar, Literal

from torchalg.utils.device import moved_to

from .depth import CoarseningStop, coarsens_further, depth_met, is_stalled
from .facts import level_facts
from .protocols import BuildsHierarchy, MultigridBlockSmoother

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from .coarse_solve import CoarseSolve, CoarseSolverFactory
    from .depth import HierarchyDepth
    from .protocols import (
        CoarseningStrategy,
        CompiledCycle,
        MultigridSmoother,
        PreparedSmoother,
        TransferOperator,
    )


@dataclass(frozen=True, slots=True)
class MultigridFineLevel:
    """An unprepared non-coarsest level, as a coarsening strategy builds it.

    Carries no per-matrix prepared state; ``prepare_hierarchy`` turns it into a
    ``PreparedFineLevel``.

    Attributes:
        matrix (torch.Tensor): System matrix on this grid level (n_k x n_k).
        transfer (TransferOperator): Operator that moves vectors to the next
            coarser level.
        block_size (int): Dofs per node, rows node-major (PyAMG's BSR blocks): the
            fine level's ``dofs_per_node``, an aggregation-coarsened level's candidate
            count. A ``MultigridBlockSmoother`` relaxes one such block at a time.

    Raises:
        DegenerateLevelError: If ``matrix`` has no row or fewer stored entries than rows.
        ValueError: If ``block_size`` is below 1 or does not divide ``n_k``.
    """

    matrix: torch.Tensor
    transfer: TransferOperator
    block_size: int = 1

    def __post_init__(self) -> None:
        """Validate the matrix size and ``block_size`` against it once."""
        level_facts(self.matrix)
        if self.block_size < 1 or self.matrix.shape[0] % self.block_size:
            raise ValueError(
                f"block_size={self.block_size} must be at least 1 and divide "
                f"{self.matrix.shape[0]} rows"
            )


@dataclass(frozen=True, slots=True)
class MultigridCoarsestLevel:
    """An unprepared coarsest level: only its matrix; a direct solve is used there.

    Attributes:
        matrix (torch.Tensor): System matrix on the coarsest grid.

    Raises:
        DegenerateLevelError: If ``matrix`` has no row or fewer stored entries than rows
            (an all-zero sparse coarse matrix, which no direct solve inverts).
    """

    matrix: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the matrix size once, so a hierarchy that exists has facts."""
        level_facts(self.matrix)


# The closed set of unprepared level kinds, in fine-then-coarsest order in ``levels``.
MultigridLevel = MultigridFineLevel | MultigridCoarsestLevel


@dataclass(frozen=True, slots=True)
class PreparedFineLevel:
    """A prepared non-coarsest level: its transfer and a smoother bound to its matrix.

    Attributes:
        matrix (torch.Tensor): System matrix on this grid level (n_k x n_k).
        transfer (TransferOperator): Operator that moves vectors to the next
            coarser level.
        smoother (PreparedSmoother): Smoother bound to ``matrix``.
    """

    matrix: torch.Tensor
    transfer: TransferOperator
    smoother: PreparedSmoother


@dataclass(frozen=True, slots=True)
class PreparedCoarsestLevel:
    """A prepared coarsest level: its matrix and the factorized direct solve.

    Attributes:
        matrix (torch.Tensor): System matrix on the coarsest grid.
        coarse_solve (CoarseSolve): Prepared direct solve of ``matrix``.
    """

    matrix: torch.Tensor
    coarse_solve: CoarseSolve


# The closed set of prepared level kinds; a cycle handles both exhaustively.
PreparedLevel = PreparedFineLevel | PreparedCoarsestLevel


def _require_kinds(
    fine: tuple[object, ...], coarsest: object, fine_type: type, coarsest_type: type
) -> None:
    """Reject, at construction, a coarsest level among the fine ones or the reverse.

    The annotations already forbid it; this makes the same mistake fail loudly where
    the type checker is not in the loop (``Any`` data, ``# type: ignore``).

    Raises:
        TypeError: If a ``fine`` entry is not a ``fine_type`` or ``coarsest`` is not a
            ``coarsest_type``.
    """
    if not isinstance(coarsest, coarsest_type):
        raise TypeError(
            f"coarsest must be a {coarsest_type.__name__}, got {type(coarsest).__name__}"
        )
    for position, level in enumerate(fine):
        if not isinstance(level, fine_type):
            raise TypeError(
                f"fine[{position}] must be a {fine_type.__name__}, got {type(level).__name__}"
            )


@dataclass(frozen=True, slots=True)
class MultigridHierarchy:
    """Unprepared multigrid hierarchy built by ``build_hierarchy``.

    Attributes:
        fine (tuple[MultigridFineLevel, ...]): Non-coarsest levels, finest first
            (empty for a single-level, direct-solve hierarchy).
        coarsest (MultigridCoarsestLevel): The one coarsest level.
        stop (CoarseningStop): Why nothing was coarsened below ``coarsest``.
    """

    fine: tuple[MultigridFineLevel, ...]
    coarsest: MultigridCoarsestLevel
    stop: CoarseningStop

    def __post_init__(self) -> None:
        """Validate the level kinds once; everything downstream trusts them."""
        _require_kinds(self.fine, self.coarsest, MultigridFineLevel, MultigridCoarsestLevel)

    @property
    def levels(self) -> tuple[MultigridLevel, ...]:
        """Read-only view: the fine levels followed by the coarsest one.

        Returns:
            tuple[MultigridLevel, ...]: Levels from finest (index 0) to coarsest (index -1).
        """
        return (*self.fine, self.coarsest)


@dataclass(frozen=True, slots=True)
class VGamma:
    """The V-cycle's coarse correction: one per visit."""

    corrections: ClassVar[Literal[1]] = 1


@dataclass(frozen=True, slots=True)
class WGamma:
    """The W-cycle's coarse correction: two per visit, the residual recomputed between them."""

    corrections: ClassVar[Literal[2]] = 2


@dataclass(frozen=True, slots=True)
class KCycleGamma:
    """The K-cycle's coarse correction (Notay 2010, Algorithm 3.2).

    One correction per visit, solved below every intermediate level by at most two
    flexible-CG steps preconditioned by the next level's K-cycle.

    Attributes:
        threshold (float): Residual-reduction fraction that ends an inner solve after
            one step.
    """

    threshold: float


# The closed set of coarse corrections; a compiler handles all three exhaustively.
CycleGamma = VGamma | WGamma | KCycleGamma


@dataclass(frozen=True, slots=True)
class CycleShape:
    """What a cycle does at each level, independent of the hierarchy it runs on.

    Attributes:
        gamma (CycleGamma): Coarse correction per visit: ``VGamma`` (one), ``WGamma``
            (two) or ``KCycleGamma`` (the inner flexible-CG solve).
        n_pre (int): Pre-smoothing steps, from the zero guess.
        n_post (int): Post-smoothing steps.
    """

    gamma: CycleGamma
    n_pre: int
    n_post: int


@dataclass(frozen=True, slots=True)
class Compiled:
    """The hierarchy runs as ``cycle``, one call per apply, for every operand it takes.

    Its copies are bound to the values they were taken from, so a move or a pickle leaves
    ``Undecided`` in its place until a cycle's ``prepare`` decides the form again over the
    moved or loaded levels; ``AMGPreconditioner`` and ``BootCMatchPreconditioner`` do so on
    every move and load.

    Attributes:
        cycle (CompiledCycle): The compiled cycle of ``cycle.shape``.
    """

    cycle: CompiledCycle

    def __reduce__(self) -> tuple[type[Undecided], tuple[()]]:
        """Pickle as ``Undecided``: the extension's copy neither pickles nor rebuilds here.

        Returns:
            tuple[type[Undecided], tuple[()]]: A load calls ``Undecided()``.
        """
        return (Undecided, ())


class TorchCycleCause(StrEnum):
    """Why a cycle runs the torch recursion."""

    OFF_CONTRACT = "off_contract"
    """The finest matrix is off the native contract (``native.native_contract``)."""
    KEPT = "kept"
    """The cycle was built with ``keep_torch_cycle`` (the setup cycles, a torch reference)."""


@dataclass(frozen=True, slots=True)
class TorchCycle:
    """The torch cycle is the designated path: nothing refused the native one.

    Attributes:
        cause (TorchCycleCause): Off the native contract, or chosen with ``keep_torch_cycle``.
    """

    cause: TorchCycleCause = TorchCycleCause.OFF_CONTRACT


@dataclass(frozen=True, slots=True)
class Refused:
    """On the native contract, but the cycle has no native form.

    No compiler is registered for the device, a level or the coarse solve does not export,
    or the hierarchy was compiled for another cycle shape. The refusal is a property of the
    levels, decided once: ``prepare`` keeps it rather than trying again. A solve on the
    native contract refuses the native loop and an apply to a float64 CPU right-hand side
    raises ``NativeLoopUnavailable`` (``RefusalReason.NO_EXPORT``); any
    other right-hand side runs the torch cycle.
    """


@dataclass(frozen=True, slots=True)
class Undecided:
    """A move or a load dropped the decided form; nothing applies the hierarchy.

    A cycle's ``prepare`` decides the form again over the levels; every other consumer
    (``apply``, ``form``, the native loops) rejects it with ``HierarchyNotPreparedError``.
    """


type DecidedForm = Compiled | TorchCycle | Refused
"""How a prepared hierarchy's cycle runs: decided once, when the cycle prepares it."""

type CycleForm = DecidedForm | Undecided
"""A prepared hierarchy's form: decided, or dropped by a move or a load until ``prepare``."""


@dataclass(frozen=True, slots=True)
class PreparedLevels:
    """Every level prepared, the cycle's form not yet decided; no cycle applies it.

    ``prepare_hierarchy`` returns it and a cycle's ``prepare`` turns it into a
    ``PreparedHierarchy`` through ``exported``, the one transition that decides the form.

    Attributes:
        fine (tuple[PreparedFineLevel, ...]): Prepared non-coarsest levels, finest
            first (empty for a single-level, direct-solve hierarchy).
        coarsest (PreparedCoarsestLevel): The one prepared coarsest level.
        stop (CoarseningStop): Why nothing was coarsened below ``coarsest``, carried from
            the unprepared hierarchy.
    """

    fine: tuple[PreparedFineLevel, ...]
    coarsest: PreparedCoarsestLevel
    stop: CoarseningStop

    def __post_init__(self) -> None:
        """Validate the level kinds once; the cycles trust them."""
        _require_kinds(self.fine, self.coarsest, PreparedFineLevel, PreparedCoarsestLevel)

    @property
    def levels(self) -> tuple[PreparedLevel, ...]:
        """Read-only view: the prepared fine levels followed by the coarsest one.

        Returns:
            tuple[PreparedLevel, ...]: Levels from finest (index 0) to coarsest (index -1).
        """
        return (*self.fine, self.coarsest)

    def exported(self, form: CycleForm) -> PreparedHierarchy:
        """These levels with the cycle's form decided: the only way to a ``PreparedHierarchy``.

        Args:
            form (CycleForm): The export's result for these levels.

        Returns:
            PreparedHierarchy: The hierarchy a cycle applies.
        """
        return PreparedHierarchy(self, form, _EXPORTED)


_EXPORTED = object()
"""Held only by ``PreparedLevels.exported``: a ``PreparedHierarchy`` built any other way
would carry a form nobody decided for its levels."""


@dataclass(frozen=True, slots=True)
class PreparedHierarchy:
    """Prepared levels whose cycle form is decided; the only kind a cycle applies.

    Built by ``PreparedLevels.exported`` alone; a direct construction raises.

    Attributes:
        levels (PreparedLevels): The prepared levels, the source of truth for every form.
        form (CycleForm): How the cycle that prepared it runs: ``Compiled`` (the native
            cycle on the CPU), ``TorchCycle`` or ``Refused``; ``Undecided`` after a move or a
            load.
    """

    levels: PreparedLevels
    form: CycleForm
    key: InitVar[object] = None

    def __post_init__(self, key: object) -> None:
        """Refuse any construction but ``PreparedLevels.exported``.

        Raises:
            TypeError: If built directly.
        """
        if key is not _EXPORTED:
            raise TypeError("build a PreparedHierarchy with PreparedLevels.exported(form)")

    @property
    def fine(self) -> tuple[PreparedFineLevel, ...]:
        """The prepared non-coarsest levels, finest first.

        Returns:
            tuple[PreparedFineLevel, ...]: ``levels.fine``.
        """
        return self.levels.fine

    @property
    def coarsest(self) -> PreparedCoarsestLevel:
        """The prepared coarsest level.

        Returns:
            PreparedCoarsestLevel: ``levels.coarsest``.
        """
        return self.levels.coarsest

    def moved_to(self, device: torch.device, dtype: torch.dtype) -> PreparedHierarchy:
        """The levels moved, with ``Undecided`` as the form.

        A move may land on or leave the native contract and a compiled copy is bound to the
        values it was taken from.

        Args:
            device (torch.device): Target device.
            dtype (torch.dtype): Target floating dtype.

        Returns:
            PreparedHierarchy: The moved hierarchy; a cycle's ``prepare`` decides its form
                again.
        """
        return moved_to(self.levels, device, dtype).exported(Undecided())


def build_hierarchy(
    matrix: torch.Tensor, coarsening: CoarseningStrategy, depth: HierarchyDepth
) -> MultigridHierarchy:
    """Iteratively apply ``coarsening`` until ``depth`` is satisfied.

    A strategy implementing ``BuildsHierarchy`` builds all levels itself instead.
    Pure function of its arguments (apart from any state the strategy itself
    keeps), so trial hierarchies can be built without instantiating an
    ``AMGPreconditioner``.

    Cost:
        ``N`` the realized level count, ``z_l`` the stored entries and ``n_l`` the rows of level ``l``,
        ``C_op = sum_l z_l / z_0``, ``C_g = sum_l n_l / n_0``: ``N - 1`` sequential
        ``coarsening.build_transfer`` calls, each on the previous coarse matrix,
        ``W = sum_{l < N-1} W_bt,l``, ``I = sum_l I_bt,l``, ``Q = sum_l Q_bt,l``,
        ``D = sum_l D_bt,l``, ``L = sum_l L_bt,l`` and ``S = sum_l S_bt,l``, with the ``bt``
        terms the strategy's own Cost. The wrapping dataclasses cost nothing. A strategy
        implementing ``BuildsHierarchy`` replaces the loop with its own.

        Complexity: O(sum_l T_bt(z_l)) time, O(C_op z_0) memory (every level matrix is kept).

        Roofline: ``sum W / sum Q`` over the levels, memory-bound for the flop stages;
        graph stages are integer-bound (W = 0).

        Work-depth: levels build one after another, so D sums over levels and the
        host-sequential aggregation or matching of each level dominates.

    Args:
        matrix (torch.Tensor): Finest-level system matrix.
        coarsening (CoarseningStrategy): Strategy that builds each coarse
            level.
        depth (HierarchyDepth): When coarsening stops: a level count, or a row limit on
            the coarsest matrix.

    Returns:
        MultigridHierarchy: Frozen hierarchy of levels from fine to coarse.
    """
    if isinstance(coarsening, BuildsHierarchy):
        return coarsening.build_hierarchy(matrix, depth)
    fine: list[MultigridFineLevel] = []
    current_matrix = matrix
    while coarsens_further(depth, len(fine) + 1, current_matrix.shape[0]):
        coarse_matrix, transfer = coarsening.build_transfer(current_matrix)
        if is_stalled(depth, current_matrix.shape[0], coarse_matrix.shape[0]):
            stop = CoarseningStop.STALLED
            break
        fine.append(MultigridFineLevel(matrix=current_matrix, transfer=transfer))
        current_matrix = coarse_matrix
    else:
        stop = depth_met(depth, len(fine) + 1, current_matrix.shape[0])
    return MultigridHierarchy(
        fine=tuple(fine), coarsest=MultigridCoarsestLevel(matrix=current_matrix), stop=stop
    )


def assemble_hierarchy(
    matrices: Sequence[torch.Tensor],
    transfers: Sequence[TransferOperator],
    block_sizes: Sequence[int] | None = None,
    *,
    stop: CoarseningStop,
) -> MultigridHierarchy:
    """Hierarchy over level matrices and the transfers between consecutive levels.

    Cost:
        ``W = 0``, ``I = O(N)``, ``Q = 0``, ``D = 0``, ``L = 0``, ``S = 0``: ``N`` frozen
        dataclasses over the given tensors, no copy and no kernel.

        Complexity: O(N) time, O(N) memory (references only).

        Roofline: integer-bound (W = 0, I = O(N)); not a flop roofline.

        Work-depth: W/D is undefined (no work).

    Args:
        matrices (Sequence[torch.Tensor]): Level matrices, finest first, at least one.
        transfers (Sequence[TransferOperator]): One transfer per level except the
            coarsest, finest first.
        block_sizes (Sequence[int] | None): Dofs per node of each level except the
            coarsest, finest first; ``None`` is one dof per node everywhere.
        stop (CoarseningStop): Why the coarsening that built ``matrices`` ended on the
            last of them.

    Returns:
        MultigridHierarchy: Hierarchy sharing the given tensors.

    Raises:
        ValueError: If ``transfers`` or ``block_sizes`` is not exactly one shorter
            than ``matrices``.
    """
    *fine_matrices, coarsest = matrices
    if len(transfers) != len(fine_matrices):
        raise ValueError(
            f"{len(matrices)} level matrices need {len(fine_matrices)} transfers, "
            f"got {len(transfers)}"
        )
    sizes = [1] * len(fine_matrices) if block_sizes is None else block_sizes
    if len(sizes) != len(fine_matrices):
        raise ValueError(
            f"{len(matrices)} level matrices need {len(fine_matrices)} block sizes, "
            f"got {len(sizes)}"
        )
    return MultigridHierarchy(
        fine=tuple(
            MultigridFineLevel(matrix, transfer, size)
            for matrix, transfer, size in zip(fine_matrices, transfers, sizes, strict=True)
        ),
        coarsest=MultigridCoarsestLevel(coarsest),
        stop=stop,
    )


def prepare_hierarchy(
    hierarchy: MultigridHierarchy | PreparedHierarchy,
    smoother: MultigridSmoother,
    coarse_solver_factory: CoarseSolverFactory,
) -> PreparedLevels:
    """Bind smoothers to the non-coarsest levels and factorize the coarsest, once.

    A ``MultigridBlockSmoother`` is prepared with each level's ``block_size``; any other
    smoother with the matrix alone. Idempotent: an already prepared hierarchy gives its
    levels back as is, so repeated preparation never redoes factorizations or
    spectral-radius estimates.

    Cost:
        Once per hierarchy, ``z_l`` and ``n_l`` of level ``l``, ``c`` the coarsest order: one
        ``smoother.prepare`` per non-coarsest level and one ``coarse_solver_factory`` call,
        ``W = sum_l W_sm_prep,l + W_c_prep``, ``Q = sum_l Q_sm_prep,l + Q_c_prep``,
        ``D = max(max_l D_sm_prep,l, D_c_prep)`` (the levels are independent, though they are
        prepared one after another), ``L = sum_l L_sm_prep,l + L_c_prep`` and
        ``S = sum_l S_sm_prep,l + S_c_prep`` (``W_c_prep = 2 c^3 / 3``, ``D_c_prep = c`` for the
        default LU). All zero for an already prepared hierarchy (idempotent).

        Complexity: O(sum_l T_sm(z_l) + c^3) time, O(sum_l z_l + c^2) memory.

        Roofline: ``sum W / sum Q`` of the smoother setups is below 1 flop per byte; the
        coarsest factorization has W/Q = c / 24 (compute-bound for large ``c``).

        Work-depth: smoother setups are level-limited; the LU is sequential in ``c``.

    Args:
        hierarchy (MultigridHierarchy | PreparedHierarchy): Hierarchy to prepare.
        smoother (MultigridSmoother): Prepared against each non-coarsest level matrix.
        coarse_solver_factory (CoarseSolverFactory): Builds the solve from the coarsest
            matrix.

    Returns:
        PreparedLevels: Levels that all carry their prepared state; a cycle's ``prepare``
            exports them into a ``PreparedHierarchy``.
    """
    match hierarchy:
        case PreparedHierarchy():
            return hierarchy.levels
        case MultigridHierarchy(fine=fine, coarsest=coarsest, stop=stop):
            return PreparedLevels(
                fine=tuple(
                    PreparedFineLevel(level.matrix, level.transfer, _prepared(smoother, level))
                    for level in fine
                ),
                coarsest=PreparedCoarsestLevel(
                    coarsest.matrix, coarse_solver_factory(coarsest.matrix)
                ),
                stop=stop,
            )


def _prepared(smoother: MultigridSmoother, level: MultigridFineLevel) -> PreparedSmoother:
    """``smoother`` bound to ``level``, with its node blocks when the smoother uses them."""
    if isinstance(smoother, MultigridBlockSmoother):
        return smoother.prepare_blocks(level.matrix, level.block_size)
    return smoother.prepare(level.matrix)
