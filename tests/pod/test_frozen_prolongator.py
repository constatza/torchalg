"""Tests for the two variants of the learned local prolongator fit, frozen and per-matrix."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tests.support.depth import capped_at
from torchalg import pcg
from torchalg.multigrid import AMGPreconditioner
from torchalg.multigrid.depth import CoarseningStop, LevelCount
from torchalg.preconditioners.implementations.pod import (
    FrozenFit,
    LocalProlongatorCoarsening,
    MemberPatternMismatchError,
    PatternMismatch,
    PerMatrixFit,
    RelativeFloor,
    SmoothedOperator,
    fit_frozen_prolongator,
    fit_local_prolongator,
    freeze_local_prolongator,
    frozen_prolongator_amg,
    local_prolongator_amg,
    mean_member_matrix,
)

from .conftest import LOCAL_SEED, LOCAL_SOURCES, LOCAL_THETA

Vector = Callable[[int, torch.dtype, int], torch.Tensor]

RITZ_PER_MEMBER = 2
N_LEVELS = 3
DEPTH = capped_at(N_LEVELS)
FLOOR = RelativeFloor(0.3)
SOLVE_RTOL = 1e-8
SOLVE_MAXITER = 100
SMOOTHING_ATOL = 1e-12


@pytest.fixture
def span_fit(local_construction: list[SmoothedOperator]) -> PerMatrixFit:
    """The per-matrix fit on the construction members."""
    return fit_local_prolongator(
        local_construction,
        LOCAL_SOURCES["pcg"],
        RITZ_PER_MEMBER,
        FLOOR,
        LOCAL_THETA,
        seed=LOCAL_SEED,
    )


@pytest.fixture
def frozen_fit(local_construction: list[SmoothedOperator]) -> FrozenFit:
    """The frozen fit on the mean of the construction members."""
    return fit_frozen_prolongator(
        local_construction,
        LOCAL_SOURCES["pcg"],
        RITZ_PER_MEMBER,
        FLOOR,
        LOCAL_THETA,
        DEPTH,
        seed=LOCAL_SEED,
    )


@pytest.fixture
def other_pattern(local_held_out: list[torch.Tensor]) -> torch.Tensor:
    """A held-out matrix with one more stored coupling, between the first and the last dof."""
    dense = local_held_out[0].to_dense()
    dense[0, -1] = dense[-1, 0] = -1e-3
    return dense.to_sparse_csr()


@pytest.fixture(params=["per-matrix", "frozen"])
def variant_amg(
    request: pytest.FixtureRequest, span_fit: PerMatrixFit, frozen_fit: FrozenFit
) -> AMGPreconditioner:
    """The preset of each fit variant, not set up."""
    if request.param == "frozen":
        return frozen_prolongator_amg(frozen_fit)
    return local_prolongator_amg(span_fit, DEPTH)


def test_each_variant_sets_up_and_solves_a_held_out_matrix(
    variant_amg: AMGPreconditioner, local_held_out: list[torch.Tensor], seeded_vector: Vector
) -> None:
    matrix = local_held_out[0]
    preconditioner = variant_amg.setup(matrix)
    rhs = seeded_vector(matrix.shape[0], matrix.dtype, 1)
    solution, result = pcg(
        matrix, rhs, preconditioner=preconditioner, rtol=SOLVE_RTOL, atol=0.0, maxiter=SOLVE_MAXITER
    )
    facts = preconditioner.hierarchy_facts
    assert result.converged
    assert float(torch.linalg.vector_norm(rhs - matrix @ solution)) <= SOLVE_RTOL * 10 * float(
        torch.linalg.vector_norm(rhs)
    )
    assert len(facts.levels) == N_LEVELS
    assert facts.stop is CoarseningStop.LEVEL_CAP


def test_frozen_on_its_reference_is_the_per_matrix_hierarchy(
    span_fit: PerMatrixFit, local_held_out: list[torch.Tensor]
) -> None:
    reference = local_held_out[0]
    depth = LevelCount(N_LEVELS)
    frozen = freeze_local_prolongator(span_fit, reference, depth)
    per_matrix = LocalProlongatorCoarsening(span_fit).build_hierarchy(reference, depth)
    replayed = LocalProlongatorCoarsening(frozen).build_hierarchy(reference, depth)
    assert replayed.stop is per_matrix.stop is frozen.stop
    for ours, theirs in zip(replayed.levels, per_matrix.levels, strict=True):
        torch.testing.assert_close(ours.matrix.to_dense(), theirs.matrix.to_dense())


def test_frozen_setup_only_smooths_the_stored_tentative_prolongators(
    frozen_fit: FrozenFit, local_held_out: list[torch.Tensor]
) -> None:
    strategy = LocalProlongatorCoarsening(frozen_fit)
    stored_rows = [frozen_fit.n_dofs, *(level.tentative.shape[1] for level in frozen_fit.levels)]
    for matrix in local_held_out:
        hierarchy = strategy.build_hierarchy(matrix, frozen_fit.depth)
        assert [level.matrix.shape[0] for level in hierarchy.levels] == stored_rows
        assert hierarchy.stop is frozen_fit.stop
        for built, stored in zip(hierarchy.fine, frozen_fit.levels, strict=True):
            level_matrix = built.matrix.to_dense()
            tentative = stored.tentative.to_dense()
            # P = P0 - omega D^-1 A P0 for one scalar omega: nothing but the stored P0 enters.
            change = level_matrix.diagonal().unsqueeze(1) * (
                tentative
                - built.transfer.prolongate(torch.eye(tentative.shape[1], dtype=tentative.dtype))
            )
            direction = level_matrix @ tentative
            omega = (change * direction).sum() / (direction * direction).sum()
            torch.testing.assert_close(change, omega * direction, atol=SMOOTHING_ATOL, rtol=0)


def test_mean_member_matrix_is_the_entrywise_mean(local_held_out: list[torch.Tensor]) -> None:
    mean = mean_member_matrix(local_held_out)
    expected = torch.stack([matrix.to_dense() for matrix in local_held_out]).mean(dim=0)
    torch.testing.assert_close(mean.to_dense(), expected)
    assert torch.equal(mean.col_indices(), local_held_out[0].col_indices())


def test_members_without_a_shared_pattern_are_refused(
    local_construction: list[SmoothedOperator], other_pattern: torch.Tensor
) -> None:
    first = local_construction[0]
    other = SmoothedOperator(other_pattern, first.preconditioner)
    with pytest.raises(MemberPatternMismatchError) as sparsity:
        fit_frozen_prolongator(
            [first, other],
            LOCAL_SOURCES["pcg"],
            RITZ_PER_MEMBER,
            FLOOR,
            LOCAL_THETA,
            DEPTH,
            seed=LOCAL_SEED,
        )
    assert (sparsity.value.member, sparsity.value.mismatch) == (1, PatternMismatch.SPARSITY)
    smaller = first.matrix.to_dense()[:-1, :-1].to_sparse_csr()
    with pytest.raises(MemberPatternMismatchError) as size:
        mean_member_matrix([first.matrix, first.matrix, smaller])
    assert (size.value.member, size.value.mismatch) == (2, PatternMismatch.SIZE)


def test_frozen_refusals(frozen_fit: FrozenFit, local_held_out: list[torch.Tensor]) -> None:
    strategy = LocalProlongatorCoarsening(frozen_fit)
    matrix = local_held_out[0]
    with pytest.raises(ValueError, match=r"fitted with"):
        strategy.build_hierarchy(matrix, LevelCount(N_LEVELS))
    with pytest.raises(ValueError, match=r"sparse CSR"):
        strategy.build_hierarchy(matrix.to_dense(), frozen_fit.depth)
    with pytest.raises(ValueError, match=r"at least one"):
        FrozenFit((), frozen_fit.depth, frozen_fit.stop)
    with pytest.raises(ValueError, match=r"chain"):
        FrozenFit((frozen_fit.levels[0], frozen_fit.levels[0]), frozen_fit.depth, frozen_fit.stop)
