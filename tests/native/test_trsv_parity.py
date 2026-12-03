"""Native triangular solves against the MKL path (rounding class: one solve rel <= 1e-12)."""

from __future__ import annotations

import copy
from typing import Literal

import pytest
import torch

from torchalg import LoopPolicy, factories
from torchalg.sparse.kernels.triangular import (
    LibraryTriangularSolve,
    NativeTriangularSolve,
    PreparedTriangularSolve,
    prepare_triangular_solve,
)
from torchalg.sparse.preconditioners.ic0 import IC0Preconditioner
from torchalg.sparse.preconditioners.ilu import ILUPreconditioner
from torchalg.utils import native

REL_TOL = 1e-12

Direction = Literal["forward", "backward"]


@pytest.fixture(params=["forward", "backward"])
def direction(request: pytest.FixtureRequest) -> Direction:
    """Both triangular halves."""
    return request.param


@pytest.fixture(params=[1, 4], ids=["k1", "k4"])
def rhs(request: pytest.FixtureRequest, ilu_csr: torch.Tensor) -> torch.Tensor:
    """Seeded ``(n, k)`` right-hand sides."""
    generator = torch.Generator().manual_seed(7)
    return torch.randn(ilu_csr.shape[0], request.param, generator=generator, dtype=torch.float64)


@pytest.fixture
def zero_pivot_csr(ilu_csr: torch.Tensor) -> torch.Tensor:
    """``ilu_csr`` with the stored diagonal of row 3 zeroed."""
    counts = ilu_csr.crow_indices().diff().long()
    row = torch.repeat_interleave(torch.arange(ilu_csr.shape[0]), counts)
    zero = (ilu_csr.col_indices().long() == row) & (row == 3)
    return torch.sparse_csr_tensor(
        ilu_csr.crow_indices(),
        ilu_csr.col_indices(),
        ilu_csr.values().masked_fill(zero, 0.0),
        ilu_csr.shape,
        check_invariants=False,
    )


@pytest.fixture
def native_solves(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """Right-hand sides handed to the native substitution."""
    calls: list[torch.Tensor] = []
    real = native.triangular_solve

    def spy(solver: native.TriangularSolver, target: torch.Tensor) -> torch.Tensor:
        calls.append(target)
        return real(solver, target)

    monkeypatch.setattr(native, "triangular_solve", spy)
    return calls


def _rel(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual - expected).norm() / expected.norm())


def _native(matrix: torch.Tensor, direction: Direction) -> NativeTriangularSolve:
    solver = prepare_triangular_solve(matrix, direction)
    assert isinstance(solver, NativeTriangularSolve)
    return solver


def test_solve_matches_library_path(
    ilu_csr: torch.Tensor, direction: Direction, rhs: torch.Tensor
) -> None:
    oracle = LibraryTriangularSolve(ilu_csr, direction)

    assert _rel(_native(ilu_csr, direction).solve(rhs), oracle.solve(rhs)) <= REL_TOL


def test_vector_target_keeps_its_shape(ilu_csr: torch.Tensor, direction: Direction) -> None:
    target = torch.ones(ilu_csr.shape[0], dtype=torch.float64)

    result = _native(ilu_csr, direction).solve(target)

    assert result.shape == target.shape
    assert _rel(result, LibraryTriangularSolve(ilu_csr, direction).solve(target)) <= REL_TOL


def test_strided_target_is_read_correctly(ilu_csr: torch.Tensor, direction: Direction) -> None:
    generator = torch.Generator().manual_seed(1)
    block = torch.randn(ilu_csr.shape[0], 3, dtype=torch.float64, generator=generator)
    solver = _native(ilu_csr, direction)

    assert torch.equal(solver.solve(block[:, 1]), solver.solve(block[:, 1].contiguous()))


def test_zero_pivot_keeps_the_level_scheduled_freeze(
    zero_pivot_csr: torch.Tensor, direction: Direction
) -> None:
    assert isinstance(prepare_triangular_solve(zero_pivot_csr, direction), PreparedTriangularSolve)


def test_identity_rows_match_library_path(
    ilu_csr: torch.Tensor, direction: Direction, rhs: torch.Tensor
) -> None:
    frozen = torch.zeros(ilu_csr.shape[0], dtype=torch.bool)
    frozen[::5] = True

    masked = _native(ilu_csr, direction).with_identity_rows(frozen)
    oracle = LibraryTriangularSolve(ilu_csr, direction).with_identity_rows(frozen)

    assert isinstance(masked, NativeTriangularSolve)
    assert _rel(masked.solve(rhs), oracle.solve(rhs)) <= REL_TOL
    assert torch.equal(masked.solve(rhs)[frozen], rhs[frozen])


def test_deepcopy_and_copy_share_the_native_handle(
    ilu_csr: torch.Tensor, direction: Direction
) -> None:
    solver = _native(ilu_csr, direction)
    handle = solver._handle

    assert handle is not None
    assert copy.deepcopy(handle) is handle
    assert copy.copy(handle) is handle


def test_to_rebuilds_or_drops_the_handle(ilu_csr: torch.Tensor, direction: Direction) -> None:
    solver = _native(ilu_csr, direction)

    assert solver.to(torch.float64)._handle is not None
    assert solver.to(torch.float32)._handle is None


def test_plain_float64_goes_native(
    ilu_csr: torch.Tensor,
    direction: Direction,
    rhs: torch.Tensor,
    native_solves: list[torch.Tensor],
) -> None:
    _native(ilu_csr, direction).solve(rhs)

    assert len(native_solves) == 1


def test_grad_requiring_target_stays_torch_and_backprops(
    ilu_csr: torch.Tensor,
    direction: Direction,
    rhs: torch.Tensor,
    native_solves: list[torch.Tensor],
) -> None:
    target = rhs.clone().requires_grad_()

    _native(ilu_csr, direction).solve(target).sum().backward()

    assert native_solves == []
    assert target.grad is not None
    assert torch.isfinite(target.grad).all()


def test_grad_requiring_values_stay_library(ilu_csr: torch.Tensor, direction: Direction) -> None:
    matrix = torch.sparse_csr_tensor(
        ilu_csr.crow_indices(),
        ilu_csr.col_indices(),
        ilu_csr.values().clone().requires_grad_(),
        ilu_csr.shape,
        check_invariants=False,
    )

    assert type(prepare_triangular_solve(matrix, direction)) is LibraryTriangularSolve


def _tracked(matrix: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        matrix.crow_indices(), matrix.col_indices(), values, matrix.shape, check_invariants=False
    )


@pytest.fixture
def tracked_values(ilu_csr: torch.Tensor) -> torch.Tensor:
    """Leaf copy of ``ilu_csr``'s values that requires grad."""
    return ilu_csr.values().clone().requires_grad_()


@pytest.fixture
def oracle_values(ilu_csr: torch.Tensor) -> torch.Tensor:
    """A second, independent leaf copy of the same values for the library oracle."""
    return ilu_csr.values().clone().requires_grad_()


@pytest.fixture
def moved_under_no_grad(
    ilu_csr: torch.Tensor, tracked_values: torch.Tensor, direction: Direction
) -> NativeTriangularSolve:
    """A native solver whose grad-tracked triangle got a copy through ``.to()`` under no_grad.

    A same-dtype ``.to()`` keeps the triangle tensor (still requiring grad), and outside
    autograd the copy qualifies, so the solver holds a handle for a tracked triangle.
    """
    solver = NativeTriangularSolve(_tracked(ilu_csr, tracked_values), direction)
    with torch.no_grad():
        solver.to(torch.float64)
    return solver


def test_tracked_triangle_backprops_after_a_move_under_no_grad(
    ilu_csr: torch.Tensor,
    direction: Direction,
    moved_under_no_grad: NativeTriangularSolve,
    tracked_values: torch.Tensor,
    oracle_values: torch.Tensor,
    rhs: torch.Tensor,
    native_solves: list[torch.Tensor],
) -> None:
    oracle = LibraryTriangularSolve(_tracked(ilu_csr, oracle_values), direction)

    moved_under_no_grad.solve(rhs).sum().backward()
    oracle.solve(rhs).sum().backward()

    assert moved_under_no_grad.native_copy is not None
    assert native_solves == []
    assert tracked_values.grad is not None
    assert oracle_values.grad is not None
    assert torch.equal(tracked_values.grad, oracle_values.grad)


def test_float32_stays_library(ilu_csr: torch.Tensor, direction: Direction) -> None:
    single = torch.sparse_csr_tensor(
        ilu_csr.crow_indices(),
        ilu_csr.col_indices(),
        ilu_csr.values().float(),
        ilu_csr.shape,
        check_invariants=False,
    )

    assert type(prepare_triangular_solve(single, direction)) is LibraryTriangularSolve


@pytest.mark.parametrize("fixture", ["lap2d_dense", "box3d_dense"])
@pytest.mark.parametrize("preconditioner", [IC0Preconditioner, ILUPreconditioner])
def test_pcg_iteration_count_matches_library_path(
    fixture: str,
    preconditioner: type[IC0Preconditioner | ILUPreconditioner],
    request: pytest.FixtureRequest,
) -> None:
    matrix = request.getfixturevalue(fixture).to_sparse_csr()
    target = torch.ones(matrix.shape[0], dtype=torch.float64)

    _, native_info = factories.pcg(matrix, target, preconditioner=preconditioner().setup(matrix))
    request.getfixturevalue("force_library_triangular")
    _, oracle_info = factories.pcg(
        matrix, target, preconditioner=preconditioner().setup(matrix), loop=LoopPolicy.TORCH
    )

    assert native_info.converged
    assert native_info.iterations == oracle_info.iterations
