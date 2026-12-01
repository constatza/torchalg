"""A small seeded 2-D Laplacian, a block of right-hand sides and synthetic traffic shapes."""

from __future__ import annotations

import pytest
import torch
from benchmarks.algorithms.batched_k import (
    AMGLevel,
    AMGShape,
    CsrSize,
    IC0Shape,
    IdentityShape,
    JacobiShape,
    Method,
    PreconditionerShape,
    SystemShape,
    build_preconditioner,
    system_matrix,
)
from benchmarks.cases import MatrixCase, lap2d_case

from torchalg.preconditioners.base import Preconditioner

SEED = 0
TARGET_N = 400
COLUMNS = 3

ROWS = 1000
ENTRIES = 5000
COARSE_ROWS = 100
COARSE_ENTRIES = 900


@pytest.fixture(scope="module")
def case() -> MatrixCase:
    return lap2d_case(TARGET_N)


@pytest.fixture(scope="module")
def matrix(case: MatrixCase) -> torch.Tensor:
    return system_matrix(case)


@pytest.fixture(scope="module")
def block(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(SEED)
    return torch.randn(matrix.shape[0], COLUMNS, dtype=torch.float64, generator=generator)


@pytest.fixture(params=list(Method), ids=str)
def method(request: pytest.FixtureRequest) -> Method:
    return request.param


@pytest.fixture
def preconditioner(method: Method, case: MatrixCase, matrix: torch.Tensor) -> Preconditioner:
    return build_preconditioner(method, case, matrix)


@pytest.fixture
def amg_gs(case: MatrixCase, matrix: torch.Tensor) -> Preconditioner:
    return build_preconditioner(Method.AMG_GS, case, matrix)


def _lower(size: CsrSize) -> CsrSize:
    return CsrSize(size.rows, (size.entries + size.rows) // 2)


@pytest.fixture(
    params=[
        IdentityShape(),
        JacobiShape(),
        IC0Shape(_lower(CsrSize(ROWS, ENTRIES)), _lower(CsrSize(ROWS, ENTRIES))),
        AMGShape(
            levels=(
                AMGLevel(
                    CsrSize(ROWS, ENTRIES),
                    prolongation=CsrSize(ROWS, ROWS),
                    restriction=CsrSize(COARSE_ROWS, ROWS),
                ),
            ),
            coarse_rows=COARSE_ROWS,
            n_pre=2,
            n_post=2,
        ),
    ],
    ids=["identity", "jacobi", "ic0", "amg_gs"],
)
def preconditioner_shape(request: pytest.FixtureRequest) -> PreconditionerShape:
    return request.param


@pytest.fixture
def system_shape(preconditioner_shape: PreconditionerShape) -> SystemShape:
    return SystemShape(CsrSize(ROWS, ENTRIES), preconditioner_shape)


@pytest.fixture
def ic0_system_shape() -> SystemShape:
    lower = _lower(CsrSize(ROWS, ENTRIES))
    return SystemShape(CsrSize(ROWS, ENTRIES), IC0Shape(lower, lower))
