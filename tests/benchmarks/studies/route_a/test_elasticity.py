"""Tests for the synthetic 2D elasticity ladder generator."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from benchmarks.studies.route_a.elasticity import (
    ElasticityProblem,
    elasticity_problem,
    element_stiffness,
)

from torchalg import pcg
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg

from .conftest import SMALL_NX, SMALL_NY

ROUNDOFF = 1e-12
SOLVE_RTOL = 1e-8
SOLVE_MAXITER = 200


def test_size_and_shapes(small_problem: ElasticityProblem) -> None:
    n = 2 * SMALL_NX * (SMALL_NY + 1)
    assert small_problem.matrix.shape == (n, n)
    assert small_problem.matrix.layout == torch.sparse_csr
    assert small_problem.matrix.dtype == torch.float64
    assert small_problem.candidates.shape == (n, 3)
    assert small_problem.dofs_per_node == 2


def test_symmetric(small_problem: ElasticityProblem) -> None:
    dense = small_problem.matrix.to_dense()
    torch.testing.assert_close(dense, dense.T, rtol=ROUNDOFF, atol=ROUNDOFF)


def test_positive_definite(small_problem: ElasticityProblem) -> None:
    assert torch.linalg.eigvalsh(small_problem.matrix.to_dense()).min() > 0


def test_element_stiffness_annihilates_rigid_body_modes(unit_square_modes: torch.Tensor) -> None:
    stiffness = torch.from_numpy(element_stiffness())
    residual = stiffness @ unit_square_modes
    torch.testing.assert_close(residual, torch.zeros_like(residual), atol=ROUNDOFF, rtol=0.0)
    assert torch.linalg.matrix_rank(stiffness) == 5


def test_candidates_are_near_null_away_from_clamp(
    small_problem: ElasticityProblem, interior_dofs: torch.Tensor
) -> None:
    image = small_problem.matrix @ small_problem.candidates
    interior = image[interior_dofs]
    torch.testing.assert_close(interior, torch.zeros_like(interior), atol=1e-10, rtol=0.0)
    assert image[~interior_dofs].abs().max() > 1e-3


@pytest.mark.parametrize("scaled", ["doubled_problem", "uniform_field_problem"])
def test_modulus_scales_matrix(
    request: pytest.FixtureRequest, small_problem: ElasticityProblem, scaled: str
) -> None:
    other = request.getfixturevalue(scaled).matrix.to_dense()
    factor = 2.0 if scaled == "doubled_problem" else 1.0
    torch.testing.assert_close(other, factor * small_problem.matrix.to_dense())


@pytest.mark.parametrize(
    "arguments",
    [
        {"nx": 0, "ny": 2},
        {"nx": 2, "ny": 0},
        {"nx": 2, "ny": 2, "young_modulus": 0.0},
        {"nx": 2, "ny": 2, "young_modulus": float("nan")},
        {"nx": 2, "ny": 2, "poisson_ratio": 0.5},
        {"nx": 2, "ny": 2, "poisson_ratio": -1.0},
        {"nx": 2, "ny": 3, "young_modulus": torch.ones(2, 3)},
        {"nx": 2, "ny": 2, "young_modulus": -torch.ones(2, 2)},
    ],
)
def test_invalid_input_rejected(arguments: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        elasticity_problem(**arguments)


def test_sa_pcg_with_rigid_body_candidates_converges(
    solve_problem: ElasticityProblem, solve_rhs: torch.Tensor
) -> None:
    amg = vcycle_amg(
        candidates=solve_problem.candidates, dofs_per_node=solve_problem.dofs_per_node
    ).setup(solve_problem.matrix)
    _, result = pcg(
        solve_problem.matrix,
        solve_rhs,
        preconditioner=amg,
        rtol=SOLVE_RTOL,
        maxiter=SOLVE_MAXITER,
    )
    assert result.converged
