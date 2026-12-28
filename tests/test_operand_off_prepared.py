"""A component prepared for native kernels refuses an operand off what it was prepared for.

Prepare-time dispatch picks the native object for a float64 CPU matrix; an apply-time
operand of another dtype raises ``NativeLoopUnavailable(OPERAND_OFF_PREPARED)`` instead of
running torch behind the caller's back.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tests.support.depth import capped_at
from torchalg.models.execution import NativeLoopUnavailable, RefusalReason
from torchalg.multigrid import Compiled
from torchalg.sparse.kernels.triangular import NativeTriangularSolve
from torchalg.sparse.preconditioners.amg._gauss_seidel import (
    NativeSymmetricGaussSeidel,
    SweepProducts,
    prepare_csr_gauss_seidel,
)
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg


@pytest.fixture
def csr_float64(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    """Tiny float64 CPU CSR Poisson matrix: the native contract."""
    return poisson_1d_factory(12).to(torch.float64).to_sparse_csr()


@pytest.fixture
def rhs_float32(csr_float64: torch.Tensor) -> torch.Tensor:
    """Float32 right-hand side, off the float64 contract the components are prepared for."""
    return torch.ones(csr_float64.shape[0], dtype=torch.float32)


def _assert_off_prepared(error: pytest.ExceptionInfo[NativeLoopUnavailable]) -> None:
    assert error.value.reason is RefusalReason.OPERAND_OFF_PREPARED


def test_gauss_seidel_refuses_float32_operand(
    csr_float64: torch.Tensor, rhs_float32: torch.Tensor
) -> None:
    prepared = prepare_csr_gauss_seidel(csr_float64, SweepProducts.EXPLICIT)
    assert isinstance(prepared, NativeSymmetricGaussSeidel)
    with pytest.raises(NativeLoopUnavailable) as error:
        prepared.smooth(rhs_float32, torch.zeros_like(rhs_float32), 1)
    _assert_off_prepared(error)
    with pytest.raises(NativeLoopUnavailable) as error:
        prepared.smooth_from_zero(rhs_float32, 1)
    _assert_off_prepared(error)


def test_compiled_cycle_refuses_float32_operand(
    csr_float64: torch.Tensor, rhs_float32: torch.Tensor
) -> None:
    amg = vcycle_amg(depth=capped_at(2)).setup(csr_float64)
    assert amg._hierarchy is not None
    assert isinstance(amg._hierarchy.form, Compiled)
    with pytest.raises(NativeLoopUnavailable) as error:
        amg.apply(rhs_float32)
    _assert_off_prepared(error)


def test_native_triangular_solve_refuses_float32_operand(
    csr_float64: torch.Tensor, rhs_float32: torch.Tensor
) -> None:
    solver = NativeTriangularSolve(csr_float64, "forward")
    assert solver.native_copy is not None
    with pytest.raises(NativeLoopUnavailable) as error:
        solver.solve(rhs_float32)
    _assert_off_prepared(error)
