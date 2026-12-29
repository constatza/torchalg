"""Near-null-space candidates of an adaptive setup: how many there are and which are usable.

Adaptive smoothed aggregation develops its candidates one at a time and gives every
aggregate one coarse row per candidate. Three facts follow that both its dense and its sparse
implementation must enforce alike: a coarsest matrix has at least as many rows as there are
candidates, so a smaller row limit can never be met; a matrix already within the limit has no
hierarchy to develop candidates on, which bootstrap AMG refuses for its test vectors too; and a candidate that is zero or non-finite, given or
developed, spans nothing, so a hierarchy fitted to it has a zero or undefined coarse space.

``LevelComponents`` keeps a candidate usable on every component of a disconnected matrix.
Components coarsen at different rates, so a small one can end, as one node or as a few weakly
coupled ones, in no aggregate while others still coarsen. Relaxing ``A x = 0`` there drives the
candidate to zero, and the way back up would carry the zero to every fine row of the component,
so such a component keeps its values instead. Relaxation also shrinks a small component much
faster than a large one, until its squares underflow in the fit of an aggregate. ``A x = 0``
decouples over components, so each may be scaled freely, and after every relaxation all are
brought to the norm of the largest. A single relaxation is not rescaled inside: with uncoupled
1D Poisson blocks of 150 and 3000 rows in float32, 10 sweeps leave the small block a candidate
and 15 underflow to zero on it; in float64 60 sweeps do not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

    from .depth import CoarseSizeLimit


class CandidateDefect(StrEnum):
    """Why a candidate cannot enter the candidate set."""

    ZERO = "zero"
    """Every entry is zero: given so, or removed whole by relaxation or the trial cycles."""
    NON_FINITE = "non_finite"
    """An entry is infinite or not a number."""


class DegenerateCandidateError(ValueError):
    """A candidate is zero or non-finite, so no tentative prolongator fits it.

    Attributes:
        index (int): Position of the candidate in the candidate set, 0 for the first.
        defect (CandidateDefect): What is wrong with it.
    """

    def __init__(self, index: int, defect: CandidateDefect) -> None:
        """Record which candidate failed and how.

        Args:
            index (int): Position of the candidate in the candidate set.
            defect (CandidateDefect): What is wrong with it.
        """
        self.index = index
        self.defect = defect
        super().__init__(f"adaptive candidate {index} is {defect.value}")


class CandidateShapeError(ValueError):
    """Given candidates are not a matrix with at least one column.

    Attributes:
        shape (tuple[int, ...]): Shape of the tensor that was given.
    """

    def __init__(self, shape: tuple[int, ...]) -> None:
        """Record the shape.

        Args:
            shape (tuple[int, ...]): Shape of the tensor that was given.
        """
        self.shape = shape
        super().__init__(f"candidates must have shape (n, k) with k >= 1, got {shape}")


class CandidateRowsMismatchError(ValueError):
    """Given candidates have another row count than the finest matrix.

    Attributes:
        expected (int): Rows of the finest matrix.
        shape (tuple[int, ...]): Shape of the candidates that were given.
    """

    def __init__(self, expected: int, shape: tuple[int, ...]) -> None:
        """Record both sizes.

        Args:
            expected (int): Rows of the finest matrix.
            shape (tuple[int, ...]): Shape of the candidates that were given.
        """
        self.expected = expected
        self.shape = shape
        super().__init__(f"candidates must have {expected} rows, as the matrix, got shape {shape}")


class UnreachableCoarseLimitError(ValueError):
    """The coarse row limit is below the candidate count, so no hierarchy can meet it.

    Attributes:
        max_coarse (int): The requested row limit of the coarsest matrix.
        candidates (int): Candidates of the finished hierarchy, its rows per aggregate.
    """

    def __init__(self, max_coarse: int, candidates: int) -> None:
        """Record the limit and the candidate count it is below.

        Args:
            max_coarse (int): The requested row limit of the coarsest matrix.
            candidates (int): Candidates of the finished hierarchy.
        """
        self.max_coarse = max_coarse
        self.candidates = candidates
        super().__init__(
            f"max_coarse={max_coarse} is below the {candidates} candidates: a coarse level has "
            f"{candidates} rows per aggregate, so its smallest size is {candidates} rows"
        )


class NothingToCoarsenError(ValueError):
    """The finest matrix is already within the row limit, so the setup has no hierarchy.

    Attributes:
        rows (int): Rows of the finest matrix.
        max_coarse (int): The requested row limit of the coarsest matrix.
    """

    def __init__(self, rows: int, max_coarse: int) -> None:
        """Record both sizes.

        Args:
            rows (int): Rows of the finest matrix.
            max_coarse (int): The requested row limit of the coarsest matrix.
        """
        self.rows = rows
        self.max_coarse = max_coarse
        super().__init__(
            f"the matrix has {rows} rows, within max_coarse={max_coarse}: a setup that learns on "
            f"the matrix would have a single level; lower max_coarse"
        )


def checked_candidate_count(
    depth: CoarseSizeLimit, num_candidates: int, initial_candidates: torch.Tensor | None
) -> int:
    """Candidates of the finished hierarchy, of a request that a setup can meet.

    The count is the requested total, or the given candidates if they are more. Coarsening
    under a row limit below it only ends where nothing coarser exists, on a single
    aggregate, and the stop it reports is then never the size limit that was asked for.

    Args:
        depth (CoarseSizeLimit): The depth rule of the setup.
        num_candidates (int): Requested total, any given candidates included.
        initial_candidates (torch.Tensor | None): Given candidates ``(n, k)``.

    Returns:
        int: Columns of the final candidate set.

    Raises:
        CandidateShapeError: If ``initial_candidates`` is not 2-D with at least one column.
        UnreachableCoarseLimitError: If ``depth.max_coarse`` is below the count.
        DegenerateCandidateError: If a given candidate is zero or has a non-finite entry.
    """
    given = [] if initial_candidates is None else _column_scales(initial_candidates)
    count = max(num_candidates, len(given))
    if depth.max_coarse < count:
        raise UnreachableCoarseLimitError(depth.max_coarse, count)
    for index, scale in enumerate(given):
        _require_scale(scale, index)
    return count


def _column_scales(candidates: torch.Tensor) -> list[float]:
    """Largest absolute entry of every candidate.

    Raises:
        CandidateShapeError: If ``candidates`` is not 2-D with at least one row and column.
    """
    if candidates.ndim != 2 or candidates.numel() == 0:
        raise CandidateShapeError(tuple(candidates.shape))
    return candidates.abs().amax(dim=0).tolist()


def candidates_for(matrix: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """Given candidates on the device and in the dtype of the finest matrix.

    The conversion can underflow an entry to zero or overflow it to infinity, so
    ``checked_candidate_count`` is to be given its result.

    Args:
        matrix (torch.Tensor): Finest matrix.
        candidates (torch.Tensor): Given candidates.

    Returns:
        torch.Tensor: The converted candidates.

    Raises:
        CandidateRowsMismatchError: If ``candidates`` has not one row per row of ``matrix``.
    """
    if candidates.shape[:1] != matrix.shape[:1]:
        raise CandidateRowsMismatchError(matrix.shape[0], tuple(candidates.shape))
    return candidates.to(device=matrix.device, dtype=matrix.dtype)


def require_coarsening(rows: int, max_coarse: int) -> None:
    """Refuse a finest matrix whose row limit asks for no coarse level.

    Args:
        rows (int): Rows of the finest matrix.
        max_coarse (int): Row limit of the coarsest matrix.

    Raises:
        NothingToCoarsenError: If ``rows`` is within ``max_coarse``.
    """
    if rows <= max_coarse:
        raise NothingToCoarsenError(rows, max_coarse)


def _require_scale(scale: float, index: int) -> None:
    """Refuse candidate ``index`` if ``scale``, its largest absolute entry, is no scale.

    Raises:
        DegenerateCandidateError: If ``scale`` is zero or non-finite.
    """
    if not math.isfinite(scale):
        raise DegenerateCandidateError(index, CandidateDefect.NON_FINITE)
    if scale == 0:
        raise DegenerateCandidateError(index, CandidateDefect.ZERO)


def normalized_candidate(x: torch.Tensor, index: int) -> torch.Tensor:
    """Scale a developed candidate to unit maximum norm (PyAMG's ``x / norm(x, 'inf')``).

    Args:
        x (torch.Tensor): Developed fine-level candidate, shape ``(n,)``.
        index (int): Its position in the candidate set, for the error.

    Returns:
        torch.Tensor: ``x`` divided by its largest absolute entry.

    Raises:
        DegenerateCandidateError: If ``x`` is zero or has a non-finite entry.
    """
    scale = x.abs().max()
    _require_scale(scale.item(), index)
    return x / scale


def _component_of_nodes(matrix: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Smallest node of the connected component of every node of a symmetric level matrix.

    Every round links each tree root to the smallest root its tree is coupled to, then
    flattens the trees by pointer jumping. A root with a smaller neighbour disappears, and
    two rounds at least halve the roots of an unfinished component, so there are
    ``O(log n_nodes)`` rounds whatever the graph's diameter.

    Args:
        matrix (torch.Tensor): Level matrix, dense or sparse CSR; its nonzero entries couple.
        n_nodes (int): Nodes of the level, each owning the same count of consecutive rows.

    Returns:
        torch.Tensor: Component of every node, shape ``(n_nodes,)``.
    """
    entries = matrix.to_sparse_coo().coalesce()
    row, col = entries.indices()[:, entries.values() != 0] // (matrix.shape[0] // n_nodes)
    root = torch.arange(n_nodes, device=matrix.device)
    while True:
        linked = root.scatter_reduce(0, root[row], root[col], "amin")
        while not torch.equal(flatter := linked[linked], linked):
            linked = flatter
        if torch.equal(linked, root):
            return root
        root = linked


@dataclass(frozen=True, slots=True, eq=False)
class LevelComponents:
    """Connected components of one level matrix, on which a candidate develops independently.

    Attributes:
        component (torch.Tensor): Component of every row, in ``[0, n_l)``, shape ``(n_l,)``.
        held (torch.Tensor): Boolean mask ``(n_l,)`` of the rows whose component has no
            aggregated node: nothing coarser represents them, so relaxation must not change
            them. A node in no aggregate that is coupled, over any path, to an aggregated one is
            not held.
    """

    component: torch.Tensor
    held: torch.Tensor

    @classmethod
    def of_finest(cls, matrix: torch.Tensor) -> LevelComponents:
        """The components of the finest matrix, none of them held.

        A component without an aggregate stands only for itself here: its start is random and
        the smoother alone treats it.

        Args:
            matrix (torch.Tensor): Finest matrix, dense or sparse CSR.

        Returns:
            LevelComponents: Components of its rows.
        """
        component = _component_of_nodes(matrix, matrix.shape[0])
        return cls(component, torch.zeros_like(component, dtype=torch.bool))

    @classmethod
    def of_coarse(cls, matrix: torch.Tensor, aggregate: torch.Tensor) -> LevelComponents:
        """The components of a coarse level matrix, held where they have no aggregate.

        Args:
            matrix (torch.Tensor): Matrix of the level, dense or sparse CSR.
            aggregate (torch.Tensor): Aggregate of every node of the level, ``-1`` for a
                node in none; a node owns ``n_l / n_nodes`` consecutive rows.

        Returns:
            LevelComponents: Components of its rows.
        """
        n_nodes = aggregate.shape[0]
        component = _component_of_nodes(matrix, n_nodes)
        represented = torch.zeros(n_nodes, dtype=torch.bool, device=matrix.device)
        represented[component[aggregate >= 0]] = True
        rows_per_node = matrix.shape[0] // n_nodes
        return cls(
            component.repeat_interleave(rows_per_node),
            ~represented[component].repeat_interleave(rows_per_node),
        )

    def relaxed(
        self, x: torch.Tensor, kept: torch.Tensor, relax: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        """``relax(x)``, ``kept`` on the held rows, every component at the same maximum norm.

        The common norm is that of the largest component, so on a connected level this is
        ``relax(x)`` itself: the trial cycles stop on an absolute residual, as PyAMG's do, and
        another scale would change how many of them run.

        Args:
            x (torch.Tensor): Iterate on this level, on the way down or prolongated back up.
            kept (torch.Tensor): Values of the held rows, up to a scale per component: the
                unrelaxed iterate on the way down, the way down's result on the way up.
            relax (Callable[[torch.Tensor], torch.Tensor]): Relaxation or trial cycles on
                ``A x = 0``.

        Returns:
            torch.Tensor: The relaxed iterate; a component relaxed to zero stays zero.
        """
        relaxed = torch.where(self.held, kept, relax(x))
        size = relaxed.abs()
        largest = torch.zeros_like(size).scatter_reduce(0, self.component, size, "amax")
        return relaxed / torch.where(largest == 0, 1, largest / size.max())[self.component]
