"""Tests for the learned local prolongator: the fit, the hierarchy it builds and its purity."""

from __future__ import annotations

import pytest
import torch

from torchalg import pcg
from torchalg.preconditioners.implementations.pod import (
    LocalProlongatorCoarsening,
    LocalProlongatorFit,
    NoFloor,
    RelativeFloor,
    SmoothedOperator,
    fit_local_prolongator,
    local_prolongator_amg,
    pooled_ritz_candidates,
)

from .conftest import LOCAL_CG_STEPS, LOCAL_SNAPSHOTS, LOCAL_THETA

RITZ_PER_MEMBER = 2
N_LEVELS = 3
SOLVE_RTOL = 1e-8
SOLVE_MAXITER = 100
GALERKIN_ATOL = 1e-10
ORTHONORMAL_ATOL = 1e-10


@pytest.fixture
def fit(local_construction: list[SmoothedOperator]) -> LocalProlongatorFit:
    """Fit on the construction members with the relative floor ``0.3``."""
    return fit_local_prolongator(
        local_construction,
        RITZ_PER_MEMBER,
        RelativeFloor(0.3),
        LOCAL_THETA,
        snapshots_per_member=LOCAL_SNAPSHOTS,
        cg_steps=LOCAL_CG_STEPS,
    )


def _level_matrices(strategy: LocalProlongatorCoarsening, matrix: torch.Tensor) -> list:
    hierarchy = strategy.build_hierarchy(matrix, N_LEVELS)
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
    fit: LocalProlongatorFit, local_held_out: list[torch.Tensor]
) -> None:
    matrix = local_held_out[0]
    hierarchy = LocalProlongatorCoarsening(fit).build_hierarchy(matrix, N_LEVELS)
    sizes = [level.matrix.shape[0] for level in hierarchy.levels]
    assert len(sizes) == N_LEVELS
    assert sizes[0] == matrix.shape[0]
    assert sizes == sorted(sizes, reverse=True)
    coarse = torch.randn(sizes[1], dtype=matrix.dtype, generator=torch.Generator().manual_seed(0))
    prolongated = hierarchy.fine[0].transfer.prolongate(coarse)
    torch.testing.assert_close(
        coarse @ (hierarchy.levels[1].matrix @ coarse),
        prolongated @ (matrix @ prolongated),
        atol=GALERKIN_ATOL,
        rtol=0,
    )
    keep_all = LocalProlongatorCoarsening(LocalProlongatorFit(fit.candidates, NoFloor(), fit.theta))
    assert keep_all.build_hierarchy(matrix, N_LEVELS).levels[1].matrix.shape[0] >= sizes[1]


def test_build_is_deterministic(
    fit: LocalProlongatorFit,
    local_construction: list[SmoothedOperator],
    local_held_out: list[torch.Tensor],
) -> None:
    refit = fit_local_prolongator(
        local_construction,
        RITZ_PER_MEMBER,
        RelativeFloor(0.3),
        LOCAL_THETA,
        snapshots_per_member=LOCAL_SNAPSHOTS,
        cg_steps=LOCAL_CG_STEPS,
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


def test_preconditioned_cg_converges_on_a_held_out_matrix(
    fit: LocalProlongatorFit, local_held_out: list[torch.Tensor]
) -> None:
    matrix = local_held_out[0]
    rhs = torch.randn(
        matrix.shape[0], dtype=matrix.dtype, generator=torch.Generator().manual_seed(1)
    )
    preconditioner = local_prolongator_amg(fit, N_LEVELS).setup(matrix)
    solution, result = pcg(
        matrix, rhs, preconditioner=preconditioner, rtol=SOLVE_RTOL, atol=0.0, maxiter=SOLVE_MAXITER
    )
    assert result.converged
    assert float(torch.linalg.vector_norm(rhs - matrix @ solution)) <= SOLVE_RTOL * 10 * float(
        torch.linalg.vector_norm(rhs)
    )


def test_refusals(
    fit: LocalProlongatorFit,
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
        LocalProlongatorFit(fit.candidates * torch.nan, NoFloor(), LOCAL_THETA)
    with pytest.raises(ValueError, match=r"sparse CSR"):
        strategy.build_hierarchy(matrix.to_dense(), N_LEVELS)
    with pytest.raises(ValueError, match=r"sparse CSR"):
        strategy.build_hierarchy(matrix.to_dense()[:-1, :-1].to_sparse_csr(), N_LEVELS)
    with pytest.raises(ValueError, match=r"n_levels"):
        strategy.build_hierarchy(matrix, 1)
    with pytest.raises(ValueError, match=r"ritz_per_member"):
        pooled_ritz_candidates(local_construction, 0)
    with pytest.raises(ValueError, match=r"empty"):
        pooled_ritz_candidates([], 1)
