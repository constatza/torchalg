"""Tests for the learned local prolongator: the fit, the hierarchy it builds and its purity."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tests.support.depth import capped_at
from torchalg import pcg
from torchalg.multigrid.depth import LevelCount
from torchalg.preconditioners.implementations.pod import (
    DampedSubspace,
    LocalProlongatorCoarsening,
    LocalProlongatorFit,
    NoFloor,
    PlainCGErrors,
    PreconditionedCGErrors,
    RelativeFloor,
    SmoothedOperator,
    SnapshotSource,
    cg_error_snapshots,
    fit_local_prolongator,
    local_prolongator_amg,
    pooled_ritz_candidates,
)
from torchalg.preconditioners.implementations.pod.local_prolongator import (
    _node_aggregate,
    _orthonormal_pool,
)
from torchalg.sparse.preconditioners.amg.aggregation import sparse_strong_aggregation

from .conftest import LOCAL_CG_STEPS, LOCAL_SEED, LOCAL_SNAPSHOTS, LOCAL_SOURCES, LOCAL_THETA

Vector = Callable[[int, torch.dtype, int], torch.Tensor]

RITZ_PER_MEMBER = 2
N_LEVELS = 3
SOLVE_RTOL = 1e-8
SOLVE_MAXITER = 100
GALERKIN_ATOL = 1e-10
ORTHONORMAL_ATOL = 1e-10
SMOOTH_FRACTION = 0.5
"""A learned direction's Rayleigh quotient is below this fraction of a random vector's."""
CG_MATCH_ATOL = 1e-10


@pytest.fixture
def fit(local_construction: list[SmoothedOperator]) -> LocalProlongatorFit:
    """Fit on the construction members with the relative floor ``0.3``."""
    return fit_local_prolongator(
        local_construction,
        LOCAL_SOURCES["pcg"],
        RITZ_PER_MEMBER,
        RelativeFloor(0.3),
        LOCAL_THETA,
        seed=LOCAL_SEED,
    )


def _homogeneous_cg_iterate(matrix: torch.Tensor, start: torch.Tensor, steps: int) -> torch.Tensor:
    """Textbook CG on ``A y = 0`` from ``y_0 = start``: the iterate after ``steps`` steps."""
    iterate = start.clone()
    residual = -(matrix @ iterate)
    direction = residual.clone()
    for _ in range(steps):
        image = matrix @ direction
        step = (residual @ residual) / (direction @ image)
        iterate = iterate + step * direction
        new_residual = residual - step * image
        direction = new_residual + (new_residual @ new_residual) / (residual @ residual) * direction
        residual = new_residual
    return iterate


def test_every_source_gives_a_smooth_span_of_the_declared_size(
    local_construction: list[SmoothedOperator], local_source: SnapshotSource
) -> None:
    span = pooled_ritz_candidates(
        local_construction, local_source, RITZ_PER_MEMBER, seed=LOCAL_SEED
    )
    n = local_construction[0].matrix.shape[0]
    assert span.shape == (n, RITZ_PER_MEMBER * len(local_construction))
    for operator in local_construction:
        dense = operator.matrix.to_dense()
        rayleigh = ((dense @ span) * span).sum(dim=0)  # the columns are orthonormal
        random_vector_value = dense.diagonal().mean()  # E[z^T A z / z^T z] for Gaussian z
        assert bool((rayleigh < SMOOTH_FRACTION * random_vector_value).all())


def test_plain_cg_errors_are_the_cg_iterates_on_the_homogeneous_system(
    local_held_out: list[torch.Tensor],
) -> None:
    matrix = local_held_out[0]
    errors = cg_error_snapshots([matrix], LOCAL_SNAPSHOTS, LOCAL_CG_STEPS, LOCAL_SEED).rows
    starts = torch.randn(
        matrix.shape[0],
        LOCAL_SNAPSHOTS,
        dtype=matrix.dtype,
        generator=torch.Generator().manual_seed(LOCAL_SEED),
    )
    iterates = torch.stack(
        [_homogeneous_cg_iterate(matrix, start, LOCAL_CG_STEPS) for start in starts.T]
    )
    torch.testing.assert_close(errors, iterates, atol=CG_MATCH_ATOL, rtol=0)


@pytest.mark.parametrize(
    ("source", "arguments"),
    [
        (PlainCGErrors, {"steps": 0, "snapshots_per_member": 1}),
        (PlainCGErrors, {"steps": 1, "snapshots_per_member": 0}),
        (PreconditionedCGErrors, {"steps": 0, "snapshots_per_member": 1}),
        (PreconditionedCGErrors, {"steps": 1, "snapshots_per_member": 0}),
        (DampedSubspace, {"width": 0, "sweeps": 1, "qr_every": 1}),
        (DampedSubspace, {"width": 1, "sweeps": 0, "qr_every": 1}),
        (DampedSubspace, {"width": 1, "sweeps": 1, "qr_every": 0}),
    ],
)
def test_a_source_refuses_a_count_below_one(
    source: type[SnapshotSource], arguments: dict[str, int]
) -> None:
    with pytest.raises(ValueError, match=r">= 1"):
        source(**arguments)


def test_every_source_fits_a_prolongator_that_converges_on_a_held_out_matrix(
    local_construction: list[SmoothedOperator],
    local_held_out: list[torch.Tensor],
    local_source: SnapshotSource,
    seeded_vector: Vector,
) -> None:
    fit = fit_local_prolongator(
        local_construction,
        local_source,
        RITZ_PER_MEMBER,
        RelativeFloor(0.3),
        LOCAL_THETA,
        seed=LOCAL_SEED,
    )
    matrix = local_held_out[0]
    preconditioner = local_prolongator_amg(fit, capped_at(N_LEVELS)).setup(matrix)
    rhs = seeded_vector(matrix.shape[0], matrix.dtype, 1)
    solution, result = pcg(
        matrix, rhs, preconditioner=preconditioner, rtol=SOLVE_RTOL, atol=0.0, maxiter=SOLVE_MAXITER
    )
    assert result.converged
    assert float(torch.linalg.vector_norm(rhs - matrix @ solution)) <= SOLVE_RTOL * 10 * float(
        torch.linalg.vector_norm(rhs)
    )


def _level_matrices(strategy: LocalProlongatorCoarsening, matrix: torch.Tensor) -> list:
    hierarchy = strategy.build_hierarchy(matrix, LevelCount(N_LEVELS))
    return [level.matrix.to_dense() for level in hierarchy.levels]


def test_fit_is_the_orthonormal_pooled_span(
    fit: LocalProlongatorFit, local_construction: list[SmoothedOperator]
) -> None:
    span = fit.candidates
    n = local_construction[0].matrix.shape[0]
    assert span.shape == (n, RITZ_PER_MEMBER * len(local_construction))
    torch.testing.assert_close(
        span.mT @ span, torch.eye(span.shape[1], dtype=span.dtype), atol=ORTHONORMAL_ATOL, rtol=0
    )


def test_held_out_hierarchy_has_galerkin_levels_wider_than_sa(
    fit: LocalProlongatorFit, local_held_out: list[torch.Tensor], seeded_vector: Vector
) -> None:
    matrix = local_held_out[0]
    hierarchy = LocalProlongatorCoarsening(fit).build_hierarchy(matrix, LevelCount(N_LEVELS))
    sizes = [level.matrix.shape[0] for level in hierarchy.levels]
    assert len(sizes) == N_LEVELS
    assert sizes[0] == matrix.shape[0]
    assert sizes == sorted(sizes, reverse=True)
    n_aggregates = int(sparse_strong_aggregation(matrix, fit.theta).max()) + 1
    assert sizes[1] > n_aggregates
    coarse = seeded_vector(sizes[1], matrix.dtype, 0)
    prolongated = hierarchy.fine[0].transfer.prolongate(coarse)
    torch.testing.assert_close(
        coarse @ (hierarchy.levels[1].matrix @ coarse),
        prolongated @ (matrix @ prolongated),
        atol=GALERKIN_ATOL,
        rtol=0,
    )
    keep_all = LocalProlongatorCoarsening(LocalProlongatorFit(fit.candidates, NoFloor(), fit.theta))
    assert (
        keep_all.build_hierarchy(matrix, LevelCount(N_LEVELS)).levels[1].matrix.shape[0] >= sizes[1]
    )


def test_build_is_deterministic(
    fit: LocalProlongatorFit,
    local_construction: list[SmoothedOperator],
    local_held_out: list[torch.Tensor],
) -> None:
    refit = fit_local_prolongator(
        local_construction,
        LOCAL_SOURCES["pcg"],
        RITZ_PER_MEMBER,
        RelativeFloor(0.3),
        LOCAL_THETA,
        seed=LOCAL_SEED,
    )
    torch.testing.assert_close(refit.candidates, fit.candidates)
    first = _level_matrices(LocalProlongatorCoarsening(fit), local_held_out[0])
    second = _level_matrices(LocalProlongatorCoarsening(refit), local_held_out[0])
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b)


def test_held_out_matrices_leak_no_state(
    fit: LocalProlongatorFit, local_held_out: list[torch.Tensor]
) -> None:
    shared = LocalProlongatorCoarsening(fit)
    first_alone = _level_matrices(LocalProlongatorCoarsening(fit), local_held_out[0])
    second_alone = _level_matrices(LocalProlongatorCoarsening(fit), local_held_out[1])
    first_again = _level_matrices(shared, local_held_out[0])
    second_after = _level_matrices(shared, local_held_out[1])
    first_last = _level_matrices(shared, local_held_out[0])
    for alone, reused in (
        (first_alone, first_again),
        (second_alone, second_after),
        (first_alone, first_last),
    ):
        for a, b in zip(alone, reused, strict=True):
            torch.testing.assert_close(a, b)


def test_refusals(
    fit: LocalProlongatorFit,
    nan_span: torch.Tensor,
    local_construction: list[SmoothedOperator],
    local_held_out: list[torch.Tensor],
) -> None:
    strategy = LocalProlongatorCoarsening(fit)
    matrix = local_held_out[0]
    with pytest.raises(ValueError, match=r"eta"):
        RelativeFloor(0.0)
    with pytest.raises(ValueError, match=r"theta"):
        LocalProlongatorFit(fit.candidates, NoFloor(), 1.0)
    with pytest.raises(ValueError, match=r"finite"):
        LocalProlongatorFit(nan_span, NoFloor(), LOCAL_THETA)
    with pytest.raises(ValueError, match=r"sparse CSR"):
        strategy.build_hierarchy(matrix.to_dense(), LevelCount(N_LEVELS))
    with pytest.raises(ValueError, match=r"sparse CSR"):
        strategy.build_hierarchy(matrix.to_dense()[:-1, :-1].to_sparse_csr(), LevelCount(N_LEVELS))
    with pytest.raises(ValueError, match=r"ritz_per_member"):
        pooled_ritz_candidates(local_construction, LOCAL_SOURCES["pcg"], 0, seed=LOCAL_SEED)
    with pytest.raises(ValueError, match=r"empty"):
        pooled_ritz_candidates([], LOCAL_SOURCES["pcg"], 1, seed=LOCAL_SEED)


def _sizes(fit: LocalProlongatorFit, matrix: torch.Tensor) -> list[int]:
    hierarchy = LocalProlongatorCoarsening(fit).build_hierarchy(matrix, LevelCount(N_LEVELS))
    return [level.matrix.shape[0] for level in hierarchy.levels]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("floor", [NoFloor(), RelativeFloor(0.3)])
def test_every_floor_and_dtype_never_grows_a_level(
    fit: LocalProlongatorFit,
    local_held_out: list[torch.Tensor],
    dtype: torch.dtype,
    floor: NoFloor | RelativeFloor,
) -> None:
    matrix = local_held_out[0].to(dtype)
    sizes = _sizes(LocalProlongatorFit(fit.candidates, floor, fit.theta), matrix)
    assert sizes == sorted(sizes, reverse=True)


@pytest.mark.parametrize("floor", [NoFloor(), RelativeFloor(0.3)])
def test_a_span_constant_on_every_aggregate_adds_no_direction(
    constant_span: torch.Tensor, local_held_out: list[torch.Tensor], floor: NoFloor | RelativeFloor
) -> None:
    matrix = local_held_out[0]
    n_aggregates = int(sparse_strong_aggregation(matrix, LOCAL_THETA).max()) + 1
    sizes = _sizes(LocalProlongatorFit(constant_span, floor, LOCAL_THETA), matrix)
    assert sizes[1] == n_aggregates


def test_aggregates_smaller_than_the_candidate_count_keep_fewer_directions(
    wide_span: torch.Tensor, local_held_out: list[torch.Tensor]
) -> None:
    sizes = _sizes(LocalProlongatorFit(wide_span, NoFloor(), LOCAL_THETA), local_held_out[0])
    assert sizes == sorted(sizes, reverse=True)


def test_dofs_of_one_node_share_an_aggregate_from_the_second_level_on(
    fit: LocalProlongatorFit, local_held_out: list[torch.Tensor]
) -> None:
    strategy = LocalProlongatorCoarsening(fit)
    matrix = local_held_out[0]
    state = strategy._fine_state(matrix)
    matrix, _, state = strategy._build_level(matrix, state)
    aggregate = _node_aggregate(matrix, state.node_of, fit.theta)
    nodes_with_several_dofs = torch.bincount(state.node_of) > 1
    assert bool(nodes_with_several_dofs.any())
    for node in range(int(state.node_of.max()) + 1):
        assert aggregate[state.node_of == node].unique().numel() == 1


def test_pooling_overlapping_members_adds_no_direction(wide_span: torch.Tensor) -> None:
    first, second = wide_span[:, :3], wide_span[:, 2:5]
    pooled = _orthonormal_pool([first, second, first])
    assert pooled.shape == (wide_span.shape[0], 5)
    torch.testing.assert_close(
        pooled @ pooled.mT, wide_span[:, :5] @ wide_span[:, :5].mT, atol=ORTHONORMAL_ATOL, rtol=0
    )


def test_relative_floor_one_keeps_the_dominant_direction(
    fit: LocalProlongatorFit, local_held_out: list[torch.Tensor]
) -> None:
    matrix = local_held_out[0]
    n_aggregates = int(sparse_strong_aggregation(matrix, LOCAL_THETA).max()) + 1
    assert (
        _sizes(LocalProlongatorFit(fit.candidates, RelativeFloor(1.0), fit.theta), matrix)[1]
        > n_aggregates
    )
