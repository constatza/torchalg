"""Every ``utils.native`` CSR wrapper accepts int64 ``crow`` with int32 ``col``.

``torch.sparse_csr_tensor(..., check_invariants=False)`` skips torch's same-dtype check,
and torchalg builds matrices that way (the torch strength path pairs an int64 ``cumsum``
row pointer with the input's int32 columns), so the wrappers widen the pair to one dtype.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest
import torch

from torchalg.utils import native


def _with_indices(matrix: torch.Tensor, crow: torch.dtype, col: torch.dtype) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        matrix.crow_indices().to(crow),
        matrix.col_indices().to(col),
        matrix.values(),
        matrix.shape,
        check_invariants=False,
    )


@pytest.fixture
def uniform(lap2d_dense: torch.Tensor) -> torch.Tensor:
    """The 2-D Laplacian with int32 ``crow`` and ``col``."""
    return _with_indices(lap2d_dense.to_sparse_csr(), torch.int32, torch.int32)


@pytest.fixture
def mixed(uniform: torch.Tensor) -> torch.Tensor:
    """The same matrix with an int64 ``crow`` and int32 ``col``."""
    return _with_indices(uniform, torch.int64, torch.int32)


@pytest.fixture
def lower(lap2d_dense: torch.Tensor) -> torch.Tensor:
    """The lower triangle of the 2-D Laplacian, int32 indices."""
    return _with_indices(lap2d_dense.tril().to_sparse_csr(), torch.int32, torch.int32)


@pytest.fixture
def mixed_lower(lower: torch.Tensor) -> torch.Tensor:
    return _with_indices(lower, torch.int64, torch.int32)


@pytest.fixture
def ones(lap2d_dense: torch.Tensor) -> torch.Tensor:
    return torch.ones(lap2d_dense.shape[0], dtype=torch.float64)


def _tensors(out: Any) -> list[torch.Tensor]:
    """Every tensor of a wrapper's result: a tensor, a tuple or a frozen dataclass."""
    if isinstance(out, torch.Tensor):
        return [out]
    if dataclasses.is_dataclass(out):
        out = tuple(getattr(out, f.name) for f in dataclasses.fields(out))
    return [t for item in out for t in _tensors(item)]


def _parts(m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    return m.crow_indices(), m.col_indices(), m.values(), m.shape[0]


def _upper(m: torch.Tensor) -> torch.Tensor:
    """The upper triangle of ``m`` keeping its ``crow`` and ``col`` dtypes."""
    crow, col = m.crow_indices(), m.col_indices()
    row = torch.repeat_interleave(torch.arange(m.shape[0]), crow.diff().long())
    keep = col.long() >= row
    kept_crow = torch.cat(
        [crow[:1], torch.cumsum(torch.bincount(row[keep], minlength=m.shape[0]), 0)]
    )
    return torch.sparse_csr_tensor(
        kept_crow.to(crow.dtype), col[keep], m.values()[keep], m.shape, check_invariants=False
    )


CALLS: dict[str, Callable[[torch.Tensor, torch.Tensor], Any]] = {
    "csr_diagonal": lambda m, _: native.csr_diagonal(
        m.crow_indices(), m.col_indices(), m.values(), *m.shape
    ),
    "depth_neighborhood": lambda m, _: native.depth_neighborhood(
        m.crow_indices(), m.col_indices(), m.shape[0], 2
    ),
    "ic0_factor": lambda m, _: native.ic0_factor(*_parts(m)),
    "ilu0_factor": lambda m, _: native.ilu0_factor(*_parts(m)),
    "standard_aggregation": lambda m, _: native.standard_aggregation(
        m.crow_indices(), m.col_indices(), m.shape[0]
    ),
    "strength_of_connection": lambda m, _: native.strength_of_connection(*_parts(m), 0.25),
    "node_strength": lambda m, _: native.node_strength(*_parts(m), 0.0625),
    "strength_aggregation": lambda m, _: native.strength_aggregation(*_parts(m), 0.25),
    "bootcmatch_matching": lambda m, b: native.bootcmatch_matching(
        m.crow_indices(), m.col_indices(), m.values().abs(), b < 0
    ),
    "gauss_seidel": lambda m, b: native.gauss_seidel_smooth(
        native.gauss_seidel(m, 0.0), b.unsqueeze(1), None, 2
    ),
    "ls_candidates": lambda m, b: native.ls_candidates(
        m.crow_indices(), m.col_indices(), b.cumsum(0) % 3 == 0, 2
    ),
    "triangular_solve_backward": lambda m, b: native.triangular_solve(
        native.triangular_solver(_upper(m), "backward"), b.unsqueeze(1)
    ),
    "arnoldi": lambda m, b: native.arnoldi(m, b / b.norm(), 4),
}


@pytest.mark.parametrize("name", sorted(CALLS))
def test_mixed_widths_equal_uniform_widths(
    name: str, uniform: torch.Tensor, mixed: torch.Tensor, ones: torch.Tensor
) -> None:
    want = _tensors(CALLS[name](uniform, ones))

    got = _tensors(CALLS[name](mixed, ones))

    assert len(got) == len(want)
    assert all(torch.equal(g, w) for g, w in zip(got, want, strict=True))


def test_triangular_solver_accepts_mixed_widths(
    lower: torch.Tensor, mixed_lower: torch.Tensor, ones: torch.Tensor
) -> None:
    want = native.triangular_solve(native.triangular_solver(lower, "forward"), ones.unsqueeze(1))

    got = native.triangular_solve(
        native.triangular_solver(mixed_lower, "forward"), ones.unsqueeze(1)
    )

    assert torch.equal(got, want)
