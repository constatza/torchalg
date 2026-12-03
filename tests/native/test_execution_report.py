"""``SolverResult.execution``, the loop policy and the native-contract refusals."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
import torch

from torchalg import (
    LoopPolicy,
    _native_pcg,
    flexible_cg,
    pcg,
)
from torchalg._native_pcg import BatchedPcgPlan, batched_pcg_plan
from torchalg.batched_cg import BatchedPCGSolver
from torchalg.deflation import Deflation
from torchalg.execution import dispatch
from torchalg.factories import deflated_pcg
from torchalg.models.execution import (
    NativeApply,
    NativeLoop,
    NativeLoopUnavailable,
    PlacementSource,
    TorchLoop,
    TorchReason,
)
from torchalg.multigrid import Compiled, Refused, TorchCycle
from torchalg.preconditioners.base import Identity, Preconditioner
from torchalg.preconditioners.implementations.callable import CallablePreconditioner
from torchalg.sparse.preconditioners.amg import _native_cycle as native_cycle_module
from torchalg.sparse.preconditioners.amg.smoothers import GaussSeidelSmoother
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.sparse.preconditioners.ic0 import IC0Preconditioner
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner
from torchalg.utils import native
from torchalg.utils.spectral import _default_torch_krylov, _krylov_loop

_RTOL = 1e-8
_THETA = 0.02
_DEFLATION_MODES = 4

type Build = Callable[[torch.Tensor], Preconditioner | None]

_NATIVE_KINDS: dict[str, tuple[Build, NativeApply]] = {
    "identity": (lambda _a: None, NativeApply.NONE),
    "jacobi": (lambda a: JacobiPreconditioner().setup(a), NativeApply.JACOBI),
    "ic0": (lambda a: IC0Preconditioner().setup(a), NativeApply.TRIANGULAR),
    "gs-amg": (
        lambda a: vcycle_amg(n_levels=2, theta=_THETA, smoother=GaussSeidelSmoother()).setup(a),
        NativeApply.CYCLE,
    ),
    "jacobi-amg": (lambda a: vcycle_amg(n_levels=2, theta=_THETA).setup(a), NativeApply.CYCLE),
}


@pytest.fixture(params=list(_NATIVE_KINDS))
def native_kind(request: pytest.FixtureRequest) -> tuple[Build, NativeApply]:
    """A preconditioner builder and the apply the native loop runs for it."""
    return _NATIVE_KINDS[request.param]


@pytest.fixture
def unexported() -> Preconditioner:
    """A plain function preconditioner: it has no native export."""
    return CallablePreconditioner(lambda residual: residual.clone())


@pytest.fixture
def block(spd_rhs: torch.Tensor) -> torch.Tensor:
    """A two-column ``(n, 2)`` right-hand-side block with ``spd_rhs`` as its first column."""
    return torch.stack([spd_rhs, 2.0 * spd_rhs], dim=1)


@pytest.fixture
def deflation(grid_csr: torch.Tensor) -> Deflation:
    """A deflation over a seeded orthonormal basis of ``grid_csr``."""
    generator = torch.Generator().manual_seed(5)
    random = torch.rand(
        grid_csr.shape[0], _DEFLATION_MODES, generator=generator, dtype=torch.float64
    )
    return Deflation.build(grid_csr, torch.linalg.qr(random).Q.contiguous())


def test_reports_the_native_apply(
    native_kind: tuple[Build, NativeApply], grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    build, apply = native_kind

    _, result = pcg(grid_csr, spd_rhs, preconditioner=build(grid_csr), rtol=_RTOL)

    assert result.execution.loop == NativeLoop(apply)
    assert result.execution.placement.device == torch.device("cpu")


def test_an_unexported_preconditioner_raises_on_the_native_contract(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, unexported: Preconditioner
) -> None:
    with pytest.raises(NativeLoopUnavailable) as raised:
        pcg(grid_csr, spd_rhs, preconditioner=unexported, rtol=_RTOL)

    assert raised.value.reason is TorchReason.NO_EXPORT


def test_an_unexported_preconditioner_runs_torch_when_forced(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, unexported: Preconditioner
) -> None:
    _, result = pcg(grid_csr, spd_rhs, preconditioner=unexported, rtol=_RTOL, loop=LoopPolicy.TORCH)

    assert result.execution.loop == TorchLoop(TorchReason.FORCED)
    assert result.converged


def test_native_policy_raises_with_the_refusal(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, unexported: Preconditioner
) -> None:
    with pytest.raises(NativeLoopUnavailable) as raised:
        pcg(grid_csr, spd_rhs, preconditioner=unexported, loop=LoopPolicy.NATIVE)

    assert raised.value.reason is TorchReason.NO_EXPORT


def test_native_policy_runs_native_when_it_can(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    _, result = pcg(grid_csr, spd_rhs, loop=LoopPolicy.NATIVE)

    assert result.execution.loop == NativeLoop(NativeApply.NONE)


def test_torch_policy_forces_the_torch_loop(
    native_kind: tuple[Build, NativeApply], grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    build, _ = native_kind

    _, result = pcg(
        grid_csr,
        spd_rhs,
        preconditioner=build(grid_csr),
        rtol=_RTOL,
        loop=LoopPolicy.TORCH,
    )

    assert result.execution.loop == TorchLoop(TorchReason.FORCED)
    assert result.converged


def test_flexible_cg_raises_on_the_native_contract(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    with pytest.raises(NativeLoopUnavailable) as raised:
        flexible_cg(grid_csr, spd_rhs)

    assert raised.value.reason is TorchReason.DIRECTION_STRATEGY


def test_flexible_cg_runs_torch_when_forced(grid_csr: torch.Tensor, spd_rhs: torch.Tensor) -> None:
    _, result = flexible_cg(grid_csr, spd_rhs, loop=LoopPolicy.TORCH)

    assert result.execution.loop == TorchLoop(TorchReason.FORCED)


def test_dense_operand_runs_torch_without_raising(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    _, result = pcg(grid_csr.to_dense(), spd_rhs, rtol=_RTOL)

    assert result.execution.loop == TorchLoop(TorchReason.CSR_OPERAND)
    assert result.converged


def test_callable_operator_reports_resident_placement(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    _, result = pcg(lambda v: grid_csr @ v, spd_rhs, rtol=_RTOL)

    assert result.execution.loop == TorchLoop(TorchReason.CALLABLE_OPERATOR)
    assert result.execution.placement.source is PlacementSource.RESIDENT


def test_placement_source_follows_the_call_style(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    cpu = torch.device("cpu")

    _, caller = pcg(grid_csr, spd_rhs, device=cpu)
    _, policy = pcg(grid_csr, spd_rhs)

    assert caller.execution.placement.source is PlacementSource.CALLER
    assert policy.execution.placement.source is PlacementSource.POLICY
    assert policy.execution.placement.device == cpu


def test_float32_operands_run_torch_without_raising(
    float32_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    preconditioner = IC0Preconditioner()
    preconditioner.setup(float32_csr)

    _, result = pcg(float32_csr, spd_rhs.float(), preconditioner=preconditioner, rtol=1e-4)

    assert result.execution.loop == TorchLoop(TorchReason.OPERANDS)


def test_dispatch_returns_the_registry_entry_or_the_default() -> None:
    registry = {"cpu": "native"}

    assert dispatch(registry, torch.device("cpu"), "torch") == "native"
    assert dispatch(registry, torch.device("meta"), "torch") == "torch"


def test_non_finite_native_run_raises_with_its_reason(
    monkeypatch: pytest.MonkeyPatch, grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    real = _native_pcg.run_pcg_plan

    def non_finite(*args: Any) -> native.PcgRun:
        return replace(real(*args), status=native.PcgStatus.NON_FINITE)

    monkeypatch.setattr("torchalg.conjugate_gradient.run_pcg_plan", non_finite)

    with pytest.raises(NativeLoopUnavailable) as raised:
        pcg(grid_csr, spd_rhs, rtol=_RTOL)

    assert raised.value.reason is TorchReason.NATIVE_NON_FINITE


def test_moving_a_native_cycle_drops_it(grid_csr: torch.Tensor) -> None:
    amg = vcycle_amg(n_levels=2, theta=_THETA, smoother=GaussSeidelSmoother()).setup(grid_csr)
    form = amg.cycle_form()
    assert isinstance(form, Compiled)

    assert isinstance(form.moved_to(torch.device("cpu"), torch.float64), TorchCycle)


def test_deflated_pcg_reports_the_native_loop(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, deflation: Deflation
) -> None:
    _, result = deflated_pcg(grid_csr, spd_rhs, deflation=deflation, rtol=_RTOL)

    assert result.execution.loop == NativeLoop(NativeApply.NONE)


def test_deflated_pcg_native_policy_runs_native(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, deflation: Deflation
) -> None:
    _, result = deflated_pcg(
        grid_csr, spd_rhs, deflation=deflation, rtol=_RTOL, loop=LoopPolicy.NATIVE
    )

    assert result.execution.loop == NativeLoop(NativeApply.NONE)


def test_deflated_pcg_dense_operand_keeps_the_torch_loop(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, deflation: Deflation
) -> None:
    _, result = deflated_pcg(grid_csr.to_dense(), spd_rhs, deflation=deflation, rtol=_RTOL)

    assert result.execution.loop == TorchLoop(TorchReason.CSR_OPERAND)


def test_float32_deflation_is_refused_by_the_plan(
    spd_rhs: torch.Tensor, deflation: Deflation
) -> None:
    single = replace(deflation, basis=deflation.basis.float())

    assert _native_pcg._deflation_refusal(single, spd_rhs) is TorchReason.DEFLATION
    assert _native_pcg._deflation_refusal(deflation, spd_rhs) is None


def test_deflated_pcg_native_policy_raises_on_a_dense_operand(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, deflation: Deflation
) -> None:
    with pytest.raises(NativeLoopUnavailable) as raised:
        deflated_pcg(grid_csr.to_dense(), spd_rhs, deflation=deflation, loop=LoopPolicy.NATIVE)

    assert raised.value.reason is TorchReason.CSR_OPERAND


def test_krylov_lookup_miss_runs_the_torch_loop() -> None:
    assert _krylov_loop(torch.device("meta")) is _default_torch_krylov


def test_cpu_orthogonalizer_is_a_registered_entry_not_a_miss() -> None:
    from torchalg.utils.spectral import ORTHOGONALIZER_BY_DEVICE

    assert "cpu" in ORTHOGONALIZER_BY_DEVICE


def test_batched_callable_operator_is_the_torch_reason(block: torch.Tensor) -> None:
    plan = batched_pcg_plan(matrix=lambda v: v, b=block, preconditioner=Identity())

    assert plan is TorchReason.CALLABLE_OPERATOR


def test_batched_jacobi_apply_is_planned(grid_csr: torch.Tensor, block: torch.Tensor) -> None:
    jacobi = JacobiPreconditioner().setup(grid_csr)

    plan = batched_pcg_plan(matrix=grid_csr, b=block, preconditioner=jacobi)

    assert isinstance(plan, BatchedPcgPlan)


def test_batched_native_plan_is_accepted(grid_csr: torch.Tensor, block: torch.Tensor) -> None:
    ic0 = IC0Preconditioner().setup(grid_csr)

    plan = batched_pcg_plan(matrix=grid_csr, b=block, preconditioner=ic0)

    assert isinstance(plan, BatchedPcgPlan)


def test_batched_jacobi_runs_the_column_loop_when_forced(
    grid_csr: torch.Tensor, block: torch.Tensor
) -> None:
    jacobi = JacobiPreconditioner().setup(grid_csr)

    forced = BatchedPCGSolver(jacobi).solve(grid_csr, block, iterations=3, loop=LoopPolicy.TORCH)

    assert forced.shape == block.shape
    assert torch.isfinite(forced).all()


def test_unexportable_hierarchy_is_refused(
    monkeypatch: pytest.MonkeyPatch, grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    monkeypatch.setattr(native_cycle_module, "_native_coarse", lambda _coarse: None)
    amg = vcycle_amg(n_levels=2, theta=_THETA, smoother=GaussSeidelSmoother()).setup(grid_csr)

    assert isinstance(amg.cycle_form(), Refused)
    with pytest.raises(NativeLoopUnavailable) as raised:
        pcg(grid_csr, spd_rhs, preconditioner=amg, rtol=_RTOL)

    assert raised.value.reason is TorchReason.NO_EXPORT
