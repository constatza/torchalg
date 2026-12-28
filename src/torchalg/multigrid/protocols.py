"""AMG protocols - minimal extension points for multigrid components.

Ported from ``neuralls.domain.solver.preconditioners.implementations.amg.protocols``
with ``NDArray`` translated to ``torch.Tensor``. These
stay plain ``typing.Protocol`` definitions (structural typing, OCP extension
points), matching the reference exactly - no ``nn.Module`` involvement here,
since a ``Protocol`` never owns tensor state itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import torch

    from torchalg.preconditioners.base import Placement, PreconditionerContext

    from .depth import HierarchyDepth
    from .hierarchy import CycleShape, DecidedForm, MultigridHierarchy, PreparedHierarchy


class TransferOperator(Protocol):
    """Moves vectors between a fine and its coarse grid.

    OCP hook: implement to add dense or neural P/R operators.
    """

    def prolongate(self, coarse: torch.Tensor) -> torch.Tensor:
        """Map coarse-grid vector to fine grid (interpolation).

        Args:
            coarse (torch.Tensor): Coarse-grid vector of length n_coarse.

        Returns:
            torch.Tensor: Fine-grid vector of length n_fine.
        """
        ...

    def restrict(self, fine: torch.Tensor) -> torch.Tensor:
        """Map fine-grid vector to coarse grid (restriction).

        Args:
            fine (torch.Tensor): Fine-grid vector of length n_fine.

        Returns:
            torch.Tensor: Coarse-grid vector of length n_coarse.
        """
        ...

    def moved_to(self, device: torch.device, dtype: torch.dtype) -> TransferOperator:
        """Return this operator with its state on ``device`` (floating values in ``dtype``).

        Lets a prepared hierarchy follow ``preconditioner.to(...)`` instead of being
        rebuilt.

        Args:
            device (torch.device): Target device.
            dtype (torch.dtype): Target floating dtype.

        Returns:
            TransferOperator: The moved operator.
        """
        ...


class PreparedSmoother(Protocol):
    """A smoother bound to one level's matrix, with all matrix-dependent work done.

    Built once per level by ``MultigridSmoother.prepare`` (diagonal inverse, spectral-radius
    damping, triangular factors, level schedules, ...); every call afterwards only does
    sweeps.
    """

    def smooth(self, rhs: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` smoothing iterations to ``A x = rhs`` from the iterate ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side vector.
            x (torch.Tensor): Current iterate (not modified).
            steps (int): Number of smoothing steps.

        Returns:
            torch.Tensor: Updated iterate after smoothing.
        """
        ...

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` smoothing iterations from the zero initial guess.

        Equivalent to ``smooth(rhs, zeros_like(rhs), steps)`` but free to skip the
        residual matvec of the first sweep (``A @ 0``).

        Args:
            rhs (torch.Tensor): Right-hand side vector (or block of columns).
            steps (int): Number of smoothing steps.

        Returns:
            torch.Tensor: Iterate after smoothing.
        """
        ...

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return ``rhs - A x`` for the level matrix this smoother is bound to.

        The cycle forms every level residual here, so the operator used for the matvec
        is the one ``prepare`` stored (e.g. a CSR copy with int32 indices), not the raw
        level matrix.

        Args:
            rhs (torch.Tensor): Right-hand side vector (or block of columns).
            x (torch.Tensor): Current iterate.

        Returns:
            torch.Tensor: Residual, same shape as ``rhs``.
        """
        ...


class MultigridSmoother(Protocol):
    """Damps high-frequency error on one grid level.

    OCP hook: implement to add Gauss-Seidel, polynomial, or other smoothers. A smoother
    object holds only configuration (damping override, ...); the per-matrix state lives in
    the ``PreparedSmoother`` it returns, so one smoother serves many matrices.

    Attributes:
        placement (Placement): What bounds one sweep (``SPMV_BOUND`` for Jacobi,
            ``SEQUENTIAL_SWEEP`` for Gauss-Seidel); a preconditioner built on this smoother
            takes its device placement from it.
    """

    placement: Placement

    def prepare(self, A: torch.Tensor) -> PreparedSmoother:
        """Do every matrix-dependent one-off computation for ``A``.

        Args:
            A (torch.Tensor): System matrix on this level (dense or sparse CSR).

        Returns:
            PreparedSmoother: Smoother bound to ``A``.
        """
        ...


@runtime_checkable
class MultigridBlockSmoother(MultigridSmoother, Protocol):
    """A smoother that relaxes a level one node block at a time.

    ``prepare_hierarchy`` prepares it with each level's ``block_size`` (dofs per node,
    rows node-major) instead of calling ``prepare``; ``prepare`` alone is one dof per node.
    """

    def prepare_blocks(self, A: torch.Tensor, block_size: int) -> PreparedSmoother:
        """Do every matrix-dependent one-off computation for ``A`` in ``block_size`` blocks.

        Args:
            A (torch.Tensor): System matrix on this level (dense or sparse CSR).
            block_size (int): Dofs per node, dividing ``A``'s dimension.

        Returns:
            PreparedSmoother: Smoother bound to ``A``.
        """
        ...


class CoarseningStrategy(Protocol):
    """Builds one coarse level from a fine-grid matrix.

    OCP hook: implement to add classical AMG, aggregation, or neural coarsening.
    Neural variants additionally implement ``BindableInputs`` so that spatial
    data (positions, parameters) can be bound before ``build_transfer`` is called.
    """

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, TransferOperator]:
        """Build a coarse grid and the associated transfer operator.

        The matrix A is the only argument because it is always available at
        hierarchy-construction time. Neural strategies pre-bind any other
        needed tensors (positions, theta) via ``bind_inputs`` before this call.

        Args:
            A (torch.Tensor): Fine-grid matrix (n x n).

        Returns:
            tuple[torch.Tensor, TransferOperator]: ``(A_coarse, transfer)``
                where ``A_coarse`` is the Galerkin coarse matrix
                (n_c x n_c) and ``transfer`` maps between the two grids.
        """
        ...


@runtime_checkable
class BuildsHierarchy(Protocol):
    """A coarsening that builds the whole hierarchy itself, carrying state between levels.

    ``build_hierarchy`` hands such a strategy the finest matrix instead of calling
    ``build_transfer`` level by level: a level's coarsening may need data its finer
    level produced (smoothed aggregation's coarse near-null-space candidates), and
    the fine level may need treatment no coarse level gets (candidate improvement).
    """

    def build_hierarchy(self, matrix: torch.Tensor, depth: HierarchyDepth) -> MultigridHierarchy:
        """Build levels from the finest ``matrix`` until ``depth`` is satisfied."""
        ...


class CompiledCycle(Protocol):
    """A whole cycle over one prepared hierarchy, run as one call outside the torch cycle.

    A cycle's ``export`` builds it at ``prepare`` time and the hierarchy holds it as its
    ``Compiled`` form; the cycle applies it instead of its own recursion for every
    right-hand side it ``takes``, with results equal to the torch cycle to rounding. It
    stays bound to the values it copied, so ``Compiled`` drops it on a move or a pickle
    (``Undecided``).
    """

    @property
    def shape(self) -> CycleShape:
        """The cycle (gamma and smoothing steps) this was compiled for."""
        ...

    def takes(self, rhs: torch.Tensor) -> bool:
        """Whether this use runs ``__call__`` on ``rhs``; every other use gets the torch cycle.

        The one predicate the cycle's ``apply`` and the native loops share: ``rhs`` on the
        native contract.
        """
        ...

    def __call__(self, rhs: torch.Tensor) -> torch.Tensor:
        """One cycle from the zero guess."""
        ...


@runtime_checkable
class CompilesCycle(Protocol):
    """A cycle that may run as a ``CompiledCycle``; ``AMGPreconditioner`` exposes its form.

    Kept apart from ``MultigridCycle`` so cycles that never compile need not implement it.
    """

    def form(self, hierarchy: PreparedHierarchy) -> DecidedForm:
        """How ``apply`` runs over ``hierarchy``: ``Compiled``, ``TorchCycle`` or ``Refused``.

        Raises ``HierarchyNotPreparedError`` for an ``Undecided`` form.
        """
        ...


class MultigridCycle(Protocol):
    """Performs one multigrid correction cycle (V, W, F, ...).

    OCP hook: implement to add W-cycle, F-cycle, or custom cycles.

    Attributes:
        placement (Placement): What bounds one cycle application; a cycle takes it from
            its smoother, which dominates the work per level.
    """

    placement: Placement

    def prepare(self, hierarchy: MultigridHierarchy | PreparedHierarchy) -> PreparedHierarchy:
        """Do the one-off, hierarchy-dependent work ``apply`` needs (e.g. factor the coarse level).

        Idempotent. Must not store state on the cycle: one cycle instance serves many
        hierarchies.

        Args:
            hierarchy (MultigridHierarchy | PreparedHierarchy): Freshly built hierarchy; an
                already prepared one is returned as is.

        Returns:
            PreparedHierarchy: Hierarchy that ``apply`` accepts.
        """
        ...

    def apply(self, hierarchy: PreparedHierarchy, rhs: torch.Tensor) -> torch.Tensor:
        """Compute an approximate solution to the system on the finest grid.

        Args:
            hierarchy (PreparedHierarchy): Hierarchy returned by ``prepare``.
            rhs (torch.Tensor): Right-hand side vector on the finest grid.

        Returns:
            torch.Tensor: Approximate solution vector on the finest grid.
        """
        ...


class ExposesCycleForm(Protocol):
    """A preconditioner that binds a matrix and says how its apply runs, for a composite to join.

    ``AMGPreconditioner`` and ``BootCMatchPreconditioner`` are this shape: a composite sets
    each one up on its matrix, reads ``cycle_form()`` to decide whether the whole composite
    compiles, and applies it when the composite runs on torch. A native composite compiles
    only single-hierarchy cycles, so on the native contract a ``BootCMatchPreconditioner`` or
    another composite makes it ``Refused``. Kept apart from ``Preconditioner``
    so a stand-in needs only these four members.
    """

    @property
    def requires_flexible_cg(self) -> bool:
        """Whether the preconditioner is nonlinear, so a fixed composite cannot hold it."""
        ...

    def setup(self, matrix: torch.Tensor, context: PreconditionerContext | None = None) -> object:
        """Bind ``matrix`` and build the state ``apply`` and ``cycle_form`` read."""
        ...

    def apply(
        self, residual: torch.Tensor, context: PreconditionerContext | None = None
    ) -> torch.Tensor:
        """The correction ``B r`` of one application."""
        ...

    def cycle_form(self) -> DecidedForm:
        """How ``apply`` runs: ``Compiled``, ``TorchCycle`` or ``Refused``."""
        ...
