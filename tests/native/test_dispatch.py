"""Native dispatch: IC(0) for float64 values outside autograd, and the PCG loop's plan.

The PCG plan takes CSR matrices of either index width (int64 narrowed once to int32 on the
Python side) and solves that track ``x_exact``; FULL tracing keeps the torch loop.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

from torchalg import _native_pcg, pcg
from torchalg.models.execution import TorchReason
from torchalg.monitoring import TraceMode
from torchalg.preconditioners.base import Identity
from torchalg.sparse.preconditioners.ic0 import IC0_FACTORS_BY_DEVICE, sparse_ic0
from torchalg.strategies.convergence import CombinedToleranceCriterion
from torchalg.strategies.direction import TwoTermRecurrenceStrategy
from torchalg.utils import native


@pytest.fixture
def native_calls(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """Value tensors handed to the native factorization."""
    calls: list[torch.Tensor] = []
    real = native.ic0_factor

    def spy(crow: torch.Tensor, col: torch.Tensor, values: torch.Tensor, n: int):
        calls.append(values)
        return real(crow, col, values, n)

    monkeypatch.setattr(native, "ic0_factor", spy)
    return calls


def _with_values(matrix: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        matrix.crow_indices(), matrix.col_indices(), values, matrix.shape, check_invariants=False
    )


def test_cpu_registry_entry_exists() -> None:
    assert "cpu" in IC0_FACTORS_BY_DEVICE


def test_plain_float64_goes_native(spd_csr: torch.Tensor, native_calls: list[torch.Tensor]) -> None:
    sparse_ic0(spd_csr)

    assert len(native_calls) == 1


def test_grad_requiring_values_stay_torch_and_backprop(
    spd_csr: torch.Tensor, native_calls: list[torch.Tensor]
) -> None:
    values = spd_csr.values().clone().requires_grad_()

    factor = sparse_ic0(_with_values(spd_csr, values))
    factor.values().sum().backward()

    assert native_calls == []
    assert values.grad is not None
    assert torch.isfinite(values.grad).all()


def test_grad_requiring_values_under_no_grad_go_native(
    spd_csr: torch.Tensor, native_calls: list[torch.Tensor]
) -> None:
    values = spd_csr.values().clone().requires_grad_()

    with torch.no_grad():
        factor = sparse_ic0(_with_values(spd_csr, values))

    assert len(native_calls) == 1
    assert not factor.values().requires_grad


def test_float32_stays_torch(spd_csr: torch.Tensor, native_calls: list[torch.Tensor]) -> None:
    single = _with_values(spd_csr, spd_csr.values().float())

    assert sparse_ic0(single).values().dtype == torch.float32
    assert native_calls == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matrix_stays_torch(spd_csr: torch.Tensor, native_calls: list[torch.Tensor]) -> None:
    sparse_ic0(spd_csr.to("cuda"))

    assert native_calls == []


def test_eligible_is_false_for_float32_and_autograd() -> None:
    values = torch.ones(3, dtype=torch.float64, requires_grad=True)

    assert not native.eligible(values)
    with torch.no_grad():
        assert native.eligible(values)
    assert not native.eligible(torch.ones(3, dtype=torch.float32))


type Plan = Callable[[TraceMode, torch.Tensor | None], _native_pcg.PcgPlan | TorchReason]


@pytest.fixture
def plan(spd_csr: torch.Tensor) -> Plan:
    """``pcg_plan`` of an identity-preconditioned solve of ``spd_csr`` at a trace mode."""
    rhs = torch.ones(spd_csr.shape[0], dtype=torch.float64)

    def plan_for(
        trace_mode: TraceMode, x_exact: torch.Tensor | None
    ) -> _native_pcg.PcgPlan | TorchReason:
        return _native_pcg.pcg_plan(
            direction_strategy=TwoTermRecurrenceStrategy(),
            criterion=CombinedToleranceCriterion(rtol=1e-8, atol=0.0),
            trace_mode=trace_mode,
            x_exact=x_exact,
            preconditioner=Identity(),
            matrix=spd_csr,
            b=rhs,
            x0=None,
        )

    return plan_for


def test_pcg_plan_takes_both_index_widths_as_int32(plan: Plan) -> None:
    made = plan(TraceMode.MINIMAL, None)

    assert not isinstance(made, TorchReason)
    assert made.matrix.crow_indices().dtype == torch.int32
    assert made.matrix.col_indices().dtype == torch.int32


def test_pcg_plan_carries_x_exact(plan: Plan, spd_csr: torch.Tensor) -> None:
    exact = torch.zeros(spd_csr.shape[0], dtype=torch.float64)

    made = plan(TraceMode.MINIMAL, exact)

    assert not isinstance(made, TorchReason)
    assert made.x_exact is exact


@pytest.mark.parametrize(
    ("trace_mode", "x_exact", "reason"),
    [
        pytest.param(TraceMode.FULL, None, TorchReason.FULL_TRACE, id="full-trace"),
        pytest.param(
            TraceMode.MINIMAL,
            torch.zeros(3, dtype=torch.float64),
            TorchReason.OPERANDS,
            id="x-exact-length",
        ),
        pytest.param(
            TraceMode.MINIMAL,
            torch.zeros(1, dtype=torch.float32),
            TorchReason.OPERANDS,
            id="x-exact-float32",
        ),
    ],
)
def test_pcg_plan_keeps_torch(
    plan: Plan, trace_mode: TraceMode, x_exact: torch.Tensor | None, reason: TorchReason
) -> None:
    assert plan(trace_mode, x_exact) is reason


@pytest.fixture
def pcg_calls(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """Matrices handed to the native PCG loop."""
    calls: list[torch.Tensor] = []
    real = native.pcg

    def spy(matrix: torch.Tensor, *args: Any, **kwargs: Any) -> native.PcgRun:
        calls.append(matrix)
        return real(matrix, *args, **kwargs)

    monkeypatch.setattr(native, "pcg", spy)
    return calls


def test_grad_requiring_csr_solves_natively_outside_autograd(
    spd_csr: torch.Tensor, pcg_calls: list[torch.Tensor]
) -> None:
    """Placement keeps a grad-requiring matrix's own indices; the plan narrows them once."""
    tracked = _with_values(spd_csr, spd_csr.values().clone().requires_grad_())
    rhs = torch.ones(spd_csr.shape[0], dtype=torch.float64)

    _, info = pcg(tracked, rhs, rtol=1e-8)

    assert info.converged
    assert [m.crow_indices().dtype for m in pcg_calls] == [torch.int32]
