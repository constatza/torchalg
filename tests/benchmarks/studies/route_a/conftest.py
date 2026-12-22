"""Fixtures for ``benchmarks.studies.route_a.elasticity``: small ladder problems and reference modes."""

from __future__ import annotations

import pytest
import torch
from benchmarks.studies.route_a.elasticity import (
    DEFAULT_YOUNG_MODULUS,
    ElasticityProblem,
    elasticity_problem,
)

SMALL_NX = 5
SMALL_NY = 4
SOLVE_SIDE = 16
RHS_SEED = 0


@pytest.fixture
def small_problem() -> ElasticityProblem:
    return elasticity_problem(SMALL_NX, SMALL_NY)


@pytest.fixture
def doubled_problem() -> ElasticityProblem:
    return elasticity_problem(SMALL_NX, SMALL_NY, young_modulus=2.0 * DEFAULT_YOUNG_MODULUS)


@pytest.fixture
def uniform_field_problem() -> ElasticityProblem:
    field = torch.full((SMALL_NY, SMALL_NX), DEFAULT_YOUNG_MODULUS, dtype=torch.float64)
    return elasticity_problem(SMALL_NX, SMALL_NY, young_modulus=field)


@pytest.fixture
def interior_dofs() -> torch.Tensor:
    """Dof mask of nodes not sharing an element with the clamped edge (column ``i >= 2``)."""
    columns = torch.arange(1, SMALL_NX + 1).repeat(SMALL_NY + 1)
    return (columns >= 2).repeat_interleave(2)


@pytest.fixture
def unit_square_modes() -> torch.Tensor:
    """Rigid-body modes of one element, nodes counter-clockwise from ``(0, 0)``."""
    nodes = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    modes = torch.zeros(8, 3, dtype=torch.float64)
    modes[0::2, 0] = 1.0
    modes[1::2, 1] = 1.0
    modes[0::2, 2] = -nodes[:, 1]
    modes[1::2, 2] = nodes[:, 0]
    return modes


@pytest.fixture
def solve_problem() -> ElasticityProblem:
    return elasticity_problem(SOLVE_SIDE, SOLVE_SIDE)


@pytest.fixture
def solve_rhs(solve_problem: ElasticityProblem) -> torch.Tensor:
    generator = torch.Generator().manual_seed(RHS_SEED)
    return torch.randn(solve_problem.matrix.shape[0], generator=generator, dtype=torch.float64)
