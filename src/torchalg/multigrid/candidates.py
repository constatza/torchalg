"""Near-null-space candidates of an adaptive setup: how many there are and which are usable.

Adaptive smoothed aggregation develops its candidates one at a time and gives every
aggregate one coarse row per candidate. Two facts follow that both its dense and its sparse
implementation must enforce alike: a coarsest matrix has at least as many rows as there are
candidates, so a smaller row limit can never be met, and a candidate that came out zero or
non-finite spans nothing, so a hierarchy fitted to it has a zero or undefined coarse space.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .depth import CoarseSizeLimit


class CandidateDefect(StrEnum):
    """Why a developed candidate cannot enter the candidate set."""

    ZERO = "zero"
    """Every entry is zero: relaxation or the trial cycles removed the whole vector."""
    NON_FINITE = "non_finite"
    """An entry is infinite or not a number."""


class DegenerateCandidateError(ValueError):
    """A developed candidate is zero or non-finite, so no tentative prolongator fits it.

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


def final_candidate_count(num_candidates: int, initial_candidates: torch.Tensor | None) -> int:
    """Candidates of the finished hierarchy: the requested total, or the given ones if more.

    Args:
        num_candidates (int): Requested total, any given candidates included.
        initial_candidates (torch.Tensor | None): Given candidates ``(n, k)``.

    Returns:
        int: Columns of the final candidate set.
    """
    if initial_candidates is None:
        return num_candidates
    return max(num_candidates, initial_candidates.shape[1])


def require_reachable_limit(depth: CoarseSizeLimit, candidates: int) -> None:
    """Refuse a row limit that a hierarchy of ``candidates`` candidates cannot meet.

    Coarsening under such a limit only ends where nothing coarser exists, on a single
    aggregate, and the stop it reports is then never the size limit that was asked for.

    Args:
        depth (CoarseSizeLimit): The depth rule of the setup.
        candidates (int): Candidates of the finished hierarchy.

    Raises:
        UnreachableCoarseLimitError: If ``depth.max_coarse`` is below ``candidates``.
    """
    if depth.max_coarse < candidates:
        raise UnreachableCoarseLimitError(depth.max_coarse, candidates)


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
    if not torch.isfinite(scale):
        raise DegenerateCandidateError(index, CandidateDefect.NON_FINITE)
    if scale == 0:
        raise DegenerateCandidateError(index, CandidateDefect.ZERO)
    return x / scale
