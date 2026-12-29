"""Near-null-space candidates of an adaptive setup: how many there are and which are usable.

Adaptive smoothed aggregation develops its candidates one at a time and gives every
aggregate one coarse row per candidate. Three facts follow that both its dense and its sparse
implementation must enforce alike: a coarsest matrix has at least as many rows as there are
candidates, so a smaller row limit can never be met; a matrix already within the limit has no
hierarchy to develop candidates on; and a candidate that is zero or non-finite, given or
developed, spans nothing, so a hierarchy fitted to it has a zero or undefined coarse space.

``HeldRows`` keeps a candidate from becoming zero on one component of a disconnected matrix.
Components coarsen at different rates, so a small one shrinks to a single node while others
still coarsen. That node is coupled to nothing and in no aggregate; relaxing ``A x = 0`` on it is an exact solve,
which gives zero, and the way back up would carry the zero to every fine row of the component.
The held value keeps its magnitude, which falls with every relaxation of a small component:
1e-40 relative to the largest entry for uncoupled 1D Poisson blocks of 150 and 3000 rows at the
default five sweeps. Each aggregate is fitted on its own scale, so float64 loses nothing, but
in float32 such a value underflows and the candidate is zero on that component after all.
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
            f"the matrix has {rows} rows, within max_coarse={max_coarse}: adaptive setup has "
            f"a single level; lower max_coarse"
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
        UnreachableCoarseLimitError: If ``depth.max_coarse`` is below the count.
        DegenerateCandidateError: If a given candidate is zero or has a non-finite entry.
    """
    given = [] if initial_candidates is None else initial_candidates.abs().amax(dim=0).tolist()
    count = max(num_candidates, len(given))
    if depth.max_coarse < count:
        raise UnreachableCoarseLimitError(depth.max_coarse, count)
    for index, scale in enumerate(given):
        _require_scale(scale, index)
    return count


def require_coarsening(depth: CoarseSizeLimit, rows: int) -> None:
    """Refuse a finest matrix that ``depth`` asks for no coarse level of.

    Args:
        depth (CoarseSizeLimit): The depth rule of the setup.
        rows (int): Rows of the finest matrix.

    Raises:
        NothingToCoarsenError: If ``rows`` is within ``depth.max_coarse``.
    """
    if rows <= depth.max_coarse:
        raise NothingToCoarsenError(rows, depth.max_coarse)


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


def _uncoupled_nodes(matrix: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Mask of the nodes whose rows of ``matrix`` (dense or sparse CSR) reach no other node."""
    entries = matrix.to_sparse_coo().coalesce()
    row_node, col_node = entries.indices() // (matrix.shape[0] // n_nodes)
    coupled = (row_node != col_node) & (entries.values() != 0)
    uncoupled = torch.ones(n_nodes, dtype=torch.bool, device=matrix.device)
    uncoupled[row_node[coupled]] = False
    return uncoupled


@dataclass(frozen=True, slots=True, eq=False)
class HeldRows:
    """Rows of one level whose candidate values relaxation must leave as they are.

    On a coarse level these are the rows of every node that no entry of the level matrix
    couples to another node: such a value stands for a whole component of the finest matrix,
    relaxing it solves it to zero, and nothing coarser represents it. A node in no aggregate
    that is only weakly coupled is not held: it has neighbours to be smooth against, and
    holding it costs iterations on connected problems. The finest level holds nothing: an
    uncoupled node there stands only for itself, its start is random, and zero is its exact
    solution.

    Attributes:
        rows (torch.Tensor): Boolean mask of the held rows, shape ``(n_l,)``.
        values (torch.Tensor): The candidate before relaxation on this level, shape
            ``(n_l,)``; only its held rows are read.
    """

    rows: torch.Tensor
    values: torch.Tensor

    @classmethod
    def on_level(
        cls, level: int, candidate: torch.Tensor, aggregate: torch.Tensor, matrix: torch.Tensor
    ) -> HeldRows:
        """The held rows of ``level`` with their values in ``candidate``.

        Args:
            level (int): Position of the level, 0 for the finest.
            candidate (torch.Tensor): Candidate restricted to the level, not yet relaxed.
            aggregate (torch.Tensor): Aggregate of every node of the level, ``-1`` for a
                node in none, which every uncoupled node is; a node owns ``n_l / n_nodes``
                consecutive rows. The matrix is read only where there is such a node.
            matrix (torch.Tensor): Matrix of the level, dense or sparse CSR.

        Returns:
            HeldRows: Rows of the uncoupled nodes, none on the finest level.
        """
        if level == 0 or not bool((aggregate < 0).any()):
            return cls(torch.zeros_like(candidate, dtype=torch.bool), candidate)
        n_nodes = aggregate.shape[0]
        uncoupled = _uncoupled_nodes(matrix, n_nodes)
        return cls(torch.repeat_interleave(uncoupled, candidate.shape[0] // n_nodes), candidate)

    def relaxed(
        self, x: torch.Tensor, relax: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        """``relax(x)`` with the held values in place before and after it.

        Args:
            x (torch.Tensor): Iterate on this level, on the way down or prolongated back up.
            relax (Callable[[torch.Tensor], torch.Tensor]): Relaxation or trial cycles on
                ``A x = 0``.

        Returns:
            torch.Tensor: The relaxed iterate.
        """
        return self._restored(relax(self._restored(x)))

    def _restored(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(self.rows, self.values, x)
