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
    FrozenDepthMismatchError,
    FrozenFit,
    LocalProlongatorCoarsening,
    MatrixSizeMismatchError,
    MemberNotSparseCsrError,
    MemberPatternMismatchError,
    NoFrozenLevelError,
    NonPositiveDiagonalError,
    NotSparseCsrError,
    PatternMismatch,
    PerMatrixFit,
    RelativeFloor,
    SmoothedOperator,
    UnchainedLevelsError,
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
SYMMETRY_ATOL = 1e-10
MEMBER_SCALE = 1e4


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


def test_mean_member_matrix_is_the_mean_of_members_of_unit_mean_diagonal(
    local_held_out: list[torch.Tensor],
) -> None:
    mean = mean_member_matrix(local_held_out)
    dense = [matrix.to_dense() for matrix in local_held_out]
    expected = torch.stack([matrix / matrix.diagonal().mean() for matrix in dense]).mean(dim=0)
    torch.testing.assert_close(mean.to_dense(), expected)
    assert torch.equal(mean.col_indices(), local_held_out[0].col_indices())


@pytest.mark.parametrize("scale", [0.0, -1.0, torch.nan])
def test_a_member_without_a_positive_mean_diagonal_is_refused(
    local_held_out: list[torch.Tensor], scale: float
) -> None:
    first, second = local_held_out[:2]
    with pytest.raises(NonPositiveDiagonalError) as refusal:
        mean_member_matrix([first, second * scale])
    assert refusal.value.member == 1


def test_the_scale_of_a_member_does_not_change_the_frozen_aggregates(
    local_construction: list[SmoothedOperator], frozen_fit: FrozenFit
) -> None:
    """A member in other units is the same member: it must not decide the aggregates alone."""
    first, *rest = local_construction
    scaled = SmoothedOperator(
        (first.matrix.to_dense() * MEMBER_SCALE).to_sparse_csr(), first.preconditioner
    )
    reference = mean_member_matrix([operator.matrix for operator in local_construction])
    rescaled = mean_member_matrix([scaled.matrix, *(operator.matrix for operator in rest)])
    span = fit_local_prolongator(
        local_construction,
        LOCAL_SOURCES["pcg"],
        RITZ_PER_MEMBER,
        FLOOR,
        LOCAL_THETA,
        seed=LOCAL_SEED,
    )

    refrozen = freeze_local_prolongator(span, rescaled, DEPTH)

    torch.testing.assert_close(rescaled.to_dense(), reference.to_dense())
    assert len(refrozen.levels) == len(frozen_fit.levels)
    for ours, theirs in zip(refrozen.levels, frozen_fit.levels, strict=True):
        assert torch.equal(ours.aggregate, theirs.aggregate)


def test_the_same_seed_gives_the_same_frozen_fit_bit_for_bit(
    local_construction: list[SmoothedOperator], frozen_fit: FrozenFit
) -> None:
    again = fit_frozen_prolongator(
        local_construction,
        LOCAL_SOURCES["pcg"],
        RITZ_PER_MEMBER,
        FLOOR,
        LOCAL_THETA,
        DEPTH,
        seed=LOCAL_SEED,
    )

    assert again.stop is frozen_fit.stop
    assert len(again.levels) == len(frozen_fit.levels)
    for ours, theirs in zip(again.levels, frozen_fit.levels, strict=True):
        assert torch.equal(ours.aggregate, theirs.aggregate)
        assert torch.equal(ours.tentative.col_indices(), theirs.tentative.col_indices())
        assert torch.equal(ours.tentative.values(), theirs.tentative.values())


def test_a_held_out_matrix_of_another_pattern_is_set_up_and_solved(
    frozen_fit: FrozenFit, other_pattern: torch.Tensor, seeded_vector: Vector
) -> None:
    """The size is the contract, not the pattern: the stored aggregates still coarsen it."""
    preconditioner = frozen_prolongator_amg(frozen_fit).setup(other_pattern)
    rhs = seeded_vector(other_pattern.shape[0], other_pattern.dtype, 1)

    _, result = pcg(
        other_pattern,
        rhs,
        preconditioner=preconditioner,
        rtol=SOLVE_RTOL,
        atol=0.0,
        maxiter=SOLVE_MAXITER,
    )

    assert result.converged


def test_the_frozen_preconditioner_is_symmetric_positive_definite(
    frozen_fit: FrozenFit, local_held_out: list[torch.Tensor]
) -> None:
    matrix = local_held_out[0]
    preconditioner = frozen_prolongator_amg(frozen_fit).setup(matrix)
    identity = torch.eye(matrix.shape[0], dtype=matrix.dtype)

    action = torch.stack([preconditioner.apply(column) for column in identity], dim=1)

    torch.testing.assert_close(action, action.T, atol=SYMMETRY_ATOL, rtol=0)
    assert torch.linalg.eigvalsh((action + action.T) / 2).min() > 0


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
    with pytest.raises(MemberNotSparseCsrError) as layout:
        mean_member_matrix([first.matrix, first.matrix.to_dense()])
    assert (layout.value.member, layout.value.layout) == (1, torch.strided)


def test_frozen_refusals(frozen_fit: FrozenFit, local_held_out: list[torch.Tensor]) -> None:
    strategy = LocalProlongatorCoarsening(frozen_fit)
    matrix = local_held_out[0]
    deeper = LevelCount(N_LEVELS + 1)
    with pytest.raises(FrozenDepthMismatchError) as depth:
        strategy.build_hierarchy(matrix, deeper)
    assert (depth.value.stored, depth.value.requested) == (frozen_fit.depth, deeper)
    smaller = matrix.to_dense()[:-1, :-1].to_sparse_csr()
    with pytest.raises(MatrixSizeMismatchError) as size:
        strategy.build_hierarchy(smaller, frozen_fit.depth)
    assert (size.value.expected, size.value.shape) == (matrix.shape[0], tuple(smaller.shape))
    with pytest.raises(NotSparseCsrError) as layout:
        strategy.build_hierarchy(matrix.to_dense(), frozen_fit.depth)
    assert (layout.value.role, layout.value.layout) == ("matrix", torch.strided)
    with pytest.raises(NoFrozenLevelError):
        FrozenFit((), frozen_fit.stop)
    finest = frozen_fit.levels[0]
    with pytest.raises(UnchainedLevelsError) as chain:
        FrozenFit((finest, finest), frozen_fit.stop)
    rows, columns = finest.tentative.shape
    assert (chain.value.level, chain.value.columns, chain.value.rows) == (0, columns, rows)
