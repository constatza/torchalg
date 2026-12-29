"""Adaptive SA candidates stay usable where coarsening ends on a degenerate level.

The first candidate comes back up from the second coarsest level: relaxing ``A x = 0`` on a
coarsest matrix that is diagonal or one row solves it exactly, and the candidate would be
zero. An uncoupled coarse node keeps its value for the same reason. Candidates beyond an
aggregate's local rank leave empty coarse rows, not an error. Dense and sparse setups must
agree on all of it and on which requests they refuse.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg import pcg
from torchalg.multigrid import AMGPreconditioner
from torchalg.multigrid.candidates import (
    CandidateDefect,
    DegenerateCandidateError,
    HeldRows,
    NothingToCoarsenError,
    UnreachableCoarseLimitError,
)
from torchalg.multigrid.depth import CoarseningStop, CoarseSizeLimit
from torchalg.preconditioners.implementations.amg import adaptive as dense_adaptive
from torchalg.sparse.preconditioners.amg import adaptive as sparse_adaptive

POISSON_ROWS = 200
BLOCKS = 12
BLOCK_ROWS = 10
PAIRS = 40
SMALL_BLOCK = 12
LARGE_BLOCK = 300

type AdaptiveSA = dense_adaptive.AdaptiveSAPreconditioner | sparse_adaptive.AdaptiveSAPreconditioner
type Setup = Callable[..., AdaptiveSA]
type Form = tuple[Setup, Callable[[torch.Tensor], torch.Tensor]]

FORMS: list[Form] = [
    (dense_adaptive.AdaptiveSAPreconditioner, lambda matrix: matrix),
    (sparse_adaptive.AdaptiveSAPreconditioner, lambda matrix: matrix.to_sparse_csr()),
]
FORM_IDS = ["dense", "sparse"]


@pytest.fixture
def poisson(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    """1D Poisson matrix; it coarsens down to a single node."""
    return poisson_1d_factory(POISSON_ROWS)


@pytest.fixture
def disconnected_blocks(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    """Twelve uncoupled 1D Poisson blocks: a diagonal coarse level of twelve rows.

    Each block ends as one aggregate, above the default limit of ten rows, so coarsening
    goes on to a level that has no coupling left.
    """
    return torch.block_diag(*[poisson_1d_factory(BLOCK_ROWS) for _ in range(BLOCKS)])


@pytest.fixture
def uncoupled_pairs(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    """Forty uncoupled 2 x 2 blocks: one aggregate each, on which relaxation leaves one mode."""
    return torch.block_diag(*[poisson_1d_factory(2) for _ in range(PAIRS)])


@pytest.fixture
def unequal_blocks(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    """Two uncoupled 1D Poisson blocks; the small one is a single node on an inner level."""
    return torch.block_diag(poisson_1d_factory(SMALL_BLOCK), poisson_1d_factory(LARGE_BLOCK))


@pytest.fixture
def equal_blocks(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    """The same total size in two equal blocks, which coarsen at the same rate."""
    half = poisson_1d_factory((SMALL_BLOCK + LARGE_BLOCK) // 2)
    return torch.block_diag(half, half)


def _action(preconditioner: AMGPreconditioner, rows: int, dtype: torch.dtype) -> torch.Tensor:
    """The preconditioner as an explicit matrix, one application per unit vector."""
    identity = torch.eye(rows, dtype=dtype)
    return torch.stack([preconditioner.apply(column) for column in identity], dim=1)


@pytest.mark.parametrize("form", FORMS, ids=FORM_IDS)
@pytest.mark.parametrize(("num_candidates", "max_coarse"), [(2, 1), (3, 2), (3, 1)])
def test_a_row_limit_below_the_candidate_count_is_refused_at_construction(
    form: Form, num_candidates: int, max_coarse: int
) -> None:
    preconditioner, _ = form

    with pytest.raises(UnreachableCoarseLimitError) as refusal:
        preconditioner(num_candidates=num_candidates, depth=CoarseSizeLimit(max_coarse))

    assert (refusal.value.max_coarse, refusal.value.candidates) == (max_coarse, num_candidates)


@pytest.mark.parametrize("form", FORMS, ids=FORM_IDS)
@pytest.mark.parametrize("num_candidates", [1, 2])
def test_candidates_survive_a_coarsest_level_without_coupling(
    disconnected_blocks: torch.Tensor, form: Form, num_candidates: int
) -> None:
    preconditioner, as_format = form

    ready = preconditioner(
        num_candidates=num_candidates, depth=CoarseSizeLimit(BLOCKS * num_candidates - 1)
    ).setup(as_format(disconnected_blocks))

    candidates = ready.result.candidates
    assert torch.isfinite(candidates).all()
    assert (candidates.abs().amax(dim=0) == 1).all()
    assert ready.hierarchy_facts.stop is CoarseningStop.NO_STRONG_CONNECTION
    assert ready.hierarchy_facts.levels[-1].rows == BLOCKS * num_candidates
    action = _action(ready, disconnected_blocks.shape[0], disconnected_blocks.dtype)
    torch.testing.assert_close(action, action.T, atol=1e-10, rtol=0)
    assert torch.linalg.eigvalsh((action + action.T) / 2).min() > 0


@pytest.mark.parametrize("form", FORMS, ids=FORM_IDS)
def test_candidates_beyond_the_local_rank_leave_empty_coarse_rows(
    uncoupled_pairs: torch.Tensor, form: Form
) -> None:
    """Both candidates agree on every pair, so half of the coarse rows hold nothing."""
    preconditioner, as_format = form
    matrix = as_format(uncoupled_pairs)
    rhs = torch.arange(1, 2 * PAIRS + 1, dtype=uncoupled_pairs.dtype)

    ready = preconditioner(num_candidates=2).setup(matrix)
    _, solve = pcg(matrix, rhs, preconditioner=ready, rtol=1e-10)

    empty_rows = (ready.result.matrices[-1].to_dense() == 0).all(dim=1)
    assert int(empty_rows.sum()) == PAIRS
    assert (solve.converged, solve.iterations) == (True, 2)


@pytest.mark.parametrize("form", FORMS, ids=FORM_IDS)
@pytest.mark.parametrize("num_candidates", [1, 2])
def test_no_candidate_vanishes_on_a_component_that_coarsens_faster(
    unequal_blocks: torch.Tensor, equal_blocks: torch.Tensor, form: Form, num_candidates: int
) -> None:
    """Zero on the small block, PCG would take at least 3 iterations more than on equal blocks."""
    preconditioner, as_format = form
    rhs = torch.arange(1, SMALL_BLOCK + LARGE_BLOCK + 1, dtype=unequal_blocks.dtype)
    iterations = []
    for blocks in (unequal_blocks, equal_blocks):
        matrix = as_format(blocks)
        ready = preconditioner(num_candidates=num_candidates).setup(matrix)
        assert int((ready.result.candidates == 0).sum()) == 0
        iterations.append(pcg(matrix, rhs, preconditioner=ready, rtol=1e-8)[1].iterations)

    unequal, equal = iterations
    assert unequal <= equal + 1


@pytest.fixture
def weak_and_uncoupled() -> torch.Tensor:
    """Four nodes of two dofs: one pair, a node weakly coupled to it, an uncoupled node."""
    nodes = torch.tensor(
        [[2.0, -1.0, 0.0, 0.0], [-1.0, 2.0, -0.01, 0.0], [0.0, -0.01, 2.0, 0.0], [0, 0, 0, 2.0]]
    )
    return torch.kron(nodes, torch.tensor([[2.0, 1.0], [1.0, 2.0]]))


@pytest.mark.parametrize("form", FORMS, ids=FORM_IDS)
def test_only_uncoupled_coarse_nodes_are_held(weak_and_uncoupled: torch.Tensor, form: Form) -> None:
    """A weakly coupled node in no aggregate is relaxed, as PyAMG relaxes it."""
    _, as_format = form
    candidate = torch.arange(1.0, 9.0)
    aggregate = torch.tensor([0, 0, -1, -1])

    finest, coarse = (
        HeldRows.on_level(level, candidate, aggregate, as_format(weak_and_uncoupled))
        for level in (0, 1)
    )

    assert coarse.relaxed(candidate, torch.zeros_like).tolist() == [0, 0, 0, 0, 0, 0, 7, 8]
    assert finest.relaxed(candidate, torch.zeros_like).tolist() == [0] * 8


@pytest.mark.parametrize("form", FORMS, ids=FORM_IDS)
def test_a_single_aggregate_coarsest_level_keeps_every_candidate(
    poisson: torch.Tensor, form: Form
) -> None:
    """Two candidates on one aggregate are exactly the two-row limit: the size limit ends it."""
    preconditioner, as_format = form

    ready = preconditioner(num_candidates=2, depth=CoarseSizeLimit(2)).setup(as_format(poisson))

    assert torch.isfinite(ready.result.candidates).all()
    assert ready.hierarchy_facts.stop is CoarseningStop.SIZE_LIMIT
    assert ready.hierarchy_facts.levels[-1].rows == 2


@pytest.mark.parametrize("form", FORMS, ids=FORM_IDS)
@pytest.mark.parametrize("num_candidates", [1, 2])
def test_a_matrix_within_the_row_limit_is_refused_for_every_candidate_count(
    poisson_1d_factory: Callable[[int], torch.Tensor], form: Form, num_candidates: int
) -> None:
    preconditioner, as_format = form

    with pytest.raises(NothingToCoarsenError) as refusal:
        preconditioner(num_candidates=num_candidates, depth=CoarseSizeLimit(BLOCK_ROWS)).setup(
            as_format(poisson_1d_factory(BLOCK_ROWS))
        )

    assert (refusal.value.rows, refusal.value.max_coarse) == (BLOCK_ROWS, BLOCK_ROWS)


@pytest.mark.parametrize("form", FORMS, ids=FORM_IDS)
@pytest.mark.parametrize(
    ("entry", "defect"),
    [
        (0.0, CandidateDefect.ZERO),
        (torch.nan, CandidateDefect.NON_FINITE),
        (torch.inf, CandidateDefect.NON_FINITE),
    ],
)
def test_a_degenerate_given_candidate_is_refused_at_construction(
    form: Form, entry: float, defect: CandidateDefect
) -> None:
    preconditioner, _ = form
    given = torch.stack([torch.ones(BLOCK_ROWS), torch.full((BLOCK_ROWS,), entry)], dim=1)

    with pytest.raises(DegenerateCandidateError) as refusal:
        preconditioner(num_candidates=2, initial_candidates=given)

    assert (refusal.value.index, refusal.value.defect) == (1, defect)
