"""One-column native solves and sweeps equal a column of the block path bitwise.

A contiguous ``(n, 1)`` right-hand side crosses the boundary on its own path (borrowed
or copied once, the result moved out); a wider block keeps the per-column copies. Both
must give the same bits.
"""

from __future__ import annotations

from typing import Literal

import pytest
import torch

from torchalg.utils import native


@pytest.fixture
def lower_csr(spd_dense: torch.Tensor) -> torch.Tensor:
    return spd_dense.tril().to_sparse_csr()


@pytest.fixture
def upper_csr(spd_dense: torch.Tensor) -> torch.Tensor:
    return spd_dense.triu().to_sparse_csr()


@pytest.fixture
def column(spd_dense: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(5)
    return torch.randn(spd_dense.shape[0], 1, generator=generator, dtype=torch.float64)


@pytest.fixture
def start(spd_dense: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(6)
    return torch.randn(spd_dense.shape[0], 1, generator=generator, dtype=torch.float64)


@pytest.mark.parametrize(
    ("fixture", "direction"), [("lower_csr", "forward"), ("upper_csr", "backward")]
)
def test_triangular_column_equals_the_block_path(
    fixture: str,
    direction: Literal["forward", "backward"],
    request: pytest.FixtureRequest,
    column: torch.Tensor,
) -> None:
    solver = native.triangular_solver(request.getfixturevalue(fixture), direction)

    block = native.triangular_solve(solver, column.repeat(1, 2))
    single = native.triangular_solve(solver, column)

    assert single.shape == column.shape
    assert torch.equal(single[:, 0], block[:, 0])


@pytest.mark.parametrize("from_start", [False, True], ids=["zero", "start"])
def test_gauss_seidel_column_equals_the_block_path(
    from_start: bool, spd_csr: torch.Tensor, column: torch.Tensor, start: torch.Tensor
) -> None:
    handle = native.gauss_seidel(spd_csr, 0.0)
    x = start if from_start else None

    block = native.gauss_seidel_smooth(
        handle, column.repeat(1, 2), None if x is None else x.repeat(1, 2), 3
    )
    single = native.gauss_seidel_smooth(handle, column, x, 3)

    assert single.shape == column.shape
    assert torch.equal(single[:, 0], block[:, 0])
