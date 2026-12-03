"""``SolverResult.execution``, the loop policy and the native-contract refusals."""

from __future__ import annotations

import pickle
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
from torchalg.deflation import DeflatedOperator, Deflation
from torchalg.execution import dispatch
from torchalg.factories import deflated_pcg
from torchalg.models.execution import (
    DesignatedReason,
    NativeApply,
    NativeLoop,
    NativeLoopUnavailable,
    PlacementSource,
    RefusalReason,
    TorchLoop,
)
from torchalg.multigrid import (
    AMGPreconditioner,
    Compiled,
    HierarchyNotPreparedError,
    KCycle,
    Refused,
    TorchCycle,
    Undecided,
    keep_torch_cycle,
)
from torchalg.preconditioners.base import Identity, Preconditioner
from torchalg.preconditioners.implementations.callable import CallablePreconditioner
from torchalg.sparse.preconditioners.amg import _native_cycle as native_cycle_module
from torchalg.sparse.preconditioners.amg.bootcmatch import BootCMatchPreconditioner
from torchalg.sparse.preconditioners.amg.coarse_solve import dense_lu_coarse_solver
from torchalg.sparse.preconditioners.amg.smoothers import (
    GaussSeidelSmoother,
)
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.sparse.preconditioners.ic0 import IC0Preconditioner
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner
from torchalg.strategies.norms import energy_norm
from torchalg.utils import native
from torchalg.utils.bootcmatch_options import SolveCycle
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

    assert raised.value.reason is RefusalReason.NO_EXPORT


def test_an_unexported_preconditioner_runs_torch_when_forced(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, unexported: Preconditioner
) -> None:
    _, result = pcg(grid_csr, spd_rhs, preconditioner=unexported, rtol=_RTOL, loop=LoopPolicy.TORCH)

    assert result.execution.loop == TorchLoop(DesignatedReason.FORCED)
    assert result.converged


def test_native_policy_raises_with_the_refusal(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, unexported: Preconditioner
) -> None:
    with pytest.raises(NativeLoopUnavailable) as raised:
        pcg(grid_csr, spd_rhs, preconditioner=unexported, loop=LoopPolicy.NATIVE)

    assert raised.value.reason is RefusalReason.NO_EXPORT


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

    assert result.execution.loop == TorchLoop(DesignatedReason.FORCED)
    assert result.converged


def test_flexible_cg_runs_torch_as_its_designated_loop(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    _, result = flexible_cg(grid_csr, spd_rhs)

    assert result.execution.loop == TorchLoop(DesignatedReason.DIRECTION_STRATEGY)
    assert result.converged


def test_flexible_cg_raises_under_the_native_policy(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    with pytest.raises(NativeLoopUnavailable) as raised:
        flexible_cg(grid_csr, spd_rhs, loop=LoopPolicy.NATIVE)

    assert raised.value.reason is DesignatedReason.DIRECTION_STRATEGY


def test_reorthogonalized_pcg_runs_torch_as_its_designated_loop(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    _, result = pcg(grid_csr, spd_rhs, m_max=2)

    assert result.execution.loop == TorchLoop(DesignatedReason.DIRECTION_STRATEGY)


def test_flexible_cg_with_a_native_preconditioner_runs_torch_designated(
    native_kind: tuple[Build, NativeApply], grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    build, _ = native_kind

    _, result = flexible_cg(grid_csr, spd_rhs, preconditioner=build(grid_csr), rtol=_RTOL)

    assert result.execution.loop == TorchLoop(DesignatedReason.DIRECTION_STRATEGY)
    assert result.converged


def test_flexible_cg_runs_a_callable_preconditioner_as_a_torch_leaf(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, unexported: Preconditioner
) -> None:
    """A callable or neural apply under FCG on the contract: torch designated, no raise."""
    _, result = flexible_cg(grid_csr, spd_rhs, preconditioner=unexported, rtol=_RTOL)

    assert result.execution.loop == TorchLoop(DesignatedReason.DIRECTION_STRATEGY)
    assert result.converged


def test_flexible_cg_never_refuses_its_stopping_test(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    """The direction strategy is decided before the criterion: no ``CRITERION_NORM`` raise."""
    _, result = flexible_cg(grid_csr, spd_rhs, norm=energy_norm(grid_csr), rtol=_RTOL)

    assert result.execution.loop == TorchLoop(DesignatedReason.DIRECTION_STRATEGY)


def test_designated_and_refusal_values_are_distinct() -> None:
    """``StrEnum`` members compare by value: a shared value would equate the two kinds."""
    assert not {str(r) for r in DesignatedReason} & {str(r) for r in RefusalReason}


def test_pickle_round_trip_compiles_amg_again(grid_csr: torch.Tensor) -> None:
    amg = vcycle_amg(n_levels=2, theta=_THETA, smoother=GaussSeidelSmoother()).setup(grid_csr)

    loaded = pickle.loads(pickle.dumps(amg))

    assert isinstance(loaded.cycle_form(), Compiled)


def _ones(n: int) -> torch.Tensor:
    """A picklable BootCMatch ``draw``: the seeded default is a local lambda."""
    return torch.ones(n, dtype=torch.float64)


@pytest.fixture
def native_bootcmatch(grid_csr: torch.Tensor) -> BootCMatchPreconditioner:
    """A two-hierarchy V-cycle BootCMatch on the contract: every hierarchy compiled."""
    preconditioner = BootCMatchPreconditioner(
        draw=_ones, max_hierarchies=2, solve_cycle=SolveCycle.V_CYCLE
    ).setup(grid_csr)
    assert all(isinstance(h.form, Compiled) for h in preconditioner.hierarchies)
    return preconditioner


def test_pickle_round_trip_compiles_bootcmatch_again(
    native_bootcmatch: BootCMatchPreconditioner,
) -> None:
    loaded = pickle.loads(pickle.dumps(native_bootcmatch))

    assert all(isinstance(h.form, Compiled) for h in loaded.hierarchies)


def test_move_round_trip_compiles_bootcmatch_again(
    native_bootcmatch: BootCMatchPreconditioner,
) -> None:
    moved = native_bootcmatch.to(torch.float32)
    assert all(isinstance(h.form, TorchCycle) for h in moved.hierarchies)

    back = moved.double()

    assert all(isinstance(h.form, Compiled) for h in back.hierarchies)


def test_an_undecided_hierarchy_is_rejected(grid_csr: torch.Tensor, spd_rhs: torch.Tensor) -> None:
    amg = vcycle_amg(n_levels=2, theta=_THETA, smoother=GaussSeidelSmoother()).setup(grid_csr)
    hierarchy = amg._hierarchy
    assert hierarchy is not None
    moved = hierarchy.moved_to(torch.device("cpu"), torch.float64)
    assert isinstance(moved.form, Undecided)

    with pytest.raises(HierarchyNotPreparedError):
        amg._cycle.apply(moved, spd_rhs)
    assert isinstance(amg._cycle.prepare(moved).form, Compiled)


def _k_cycle_amg(matrix: torch.Tensor, **export: Any) -> AMGPreconditioner:
    return AMGPreconditioner(
        coarsening=vcycle_amg(n_levels=3, theta=_THETA).coarsening,
        cycle=KCycle(GaussSeidelSmoother(), coarse_solver_factory=dense_lu_coarse_solver, **export),
        n_levels=3,
    ).setup(matrix)


def test_k_cycle_is_refused_on_the_contract(grid_csr: torch.Tensor, spd_rhs: torch.Tensor) -> None:
    """One answer: the hierarchy's form and the solver's view agree, and the apply raises."""
    amg = _k_cycle_amg(grid_csr)

    assert amg._hierarchy is not None
    assert isinstance(amg._hierarchy.form, Refused)
    assert isinstance(amg.cycle_form(), Refused)
    with pytest.raises(NativeLoopUnavailable) as raised:
        amg.apply(spd_rhs)
    assert raised.value.reason is RefusalReason.NO_EXPORT


@pytest.mark.parametrize("cycle", ["k", "v"])
def test_refused_hierarchy_raises_under_forced_torch_and_fcg(
    cycle: str, monkeypatch: pytest.MonkeyPatch, grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    """A K-cycle and a V-cycle with no native form behave the same off the native loop."""
    monkeypatch.setattr(native_cycle_module, "_native_coarse", lambda _coarse: None)
    amg = (
        _k_cycle_amg(grid_csr)
        if cycle == "k"
        else vcycle_amg(n_levels=2, theta=_THETA, smoother=GaussSeidelSmoother()).setup(grid_csr)
    )
    assert isinstance(amg.cycle_form(), Refused)

    for solve in (
        lambda: pcg(grid_csr, spd_rhs, preconditioner=amg, loop=LoopPolicy.TORCH),
        lambda: flexible_cg(grid_csr, spd_rhs, preconditioner=amg),
    ):
        with pytest.raises(NativeLoopUnavailable) as raised:
            solve()
        assert raised.value.reason is RefusalReason.NO_EXPORT


def test_k_cycle_built_to_keep_torch_runs_on_the_contract(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    amg = _k_cycle_amg(grid_csr, export=keep_torch_cycle)

    assert isinstance(amg.cycle_form(), TorchCycle)
    _, result = flexible_cg(grid_csr, spd_rhs, preconditioner=amg, rtol=_RTOL)
    assert result.converged


def test_flexible_cg_runs_torch_when_forced(grid_csr: torch.Tensor, spd_rhs: torch.Tensor) -> None:
    _, result = flexible_cg(grid_csr, spd_rhs, loop=LoopPolicy.TORCH)

    assert result.execution.loop == TorchLoop(DesignatedReason.FORCED)


def test_dense_operand_runs_torch_without_raising(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    _, result = pcg(grid_csr.to_dense(), spd_rhs, rtol=_RTOL)

    assert result.execution.loop == TorchLoop(DesignatedReason.CSR_OPERAND)
    assert result.converged


def test_callable_operator_reports_resident_placement(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor
) -> None:
    _, result = pcg(lambda v: grid_csr @ v, spd_rhs, rtol=_RTOL)

    assert result.execution.loop == TorchLoop(DesignatedReason.CALLABLE_OPERATOR)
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

    assert result.execution.loop == TorchLoop(DesignatedReason.OPERANDS)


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

    assert raised.value.reason is RefusalReason.NATIVE_NON_FINITE


def test_moving_a_native_cycle_drops_it(grid_csr: torch.Tensor) -> None:
    amg = vcycle_amg(n_levels=2, theta=_THETA, smoother=GaussSeidelSmoother()).setup(grid_csr)
    form = amg.cycle_form()
    assert isinstance(form, Compiled)

    assert isinstance(form.moved_to(torch.device("cpu"), torch.float64), Undecided)
    assert isinstance(pickle.loads(pickle.dumps(form)), Undecided)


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

    assert result.execution.loop == TorchLoop(DesignatedReason.CSR_OPERAND)


def test_float32_deflation_is_off_the_contract(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, deflation: Deflation
) -> None:
    """Torch is its designated path (``DEFLATION``), not a refusal that raises."""
    single = replace(deflation, basis=deflation.basis.float())

    parsed = _native_pcg.parse_contract(DeflatedOperator(grid_csr, single), spd_rhs)
    on = _native_pcg.parse_contract(DeflatedOperator(grid_csr, deflation), spd_rhs)

    assert parsed is DesignatedReason.DEFLATION
    assert isinstance(on, _native_pcg.OnContract)


def test_deflated_pcg_native_policy_raises_on_a_dense_operand(
    grid_csr: torch.Tensor, spd_rhs: torch.Tensor, deflation: Deflation
) -> None:
    with pytest.raises(NativeLoopUnavailable) as raised:
        deflated_pcg(grid_csr.to_dense(), spd_rhs, deflation=deflation, loop=LoopPolicy.NATIVE)

    assert raised.value.reason is DesignatedReason.CSR_OPERAND


def test_krylov_lookup_miss_runs_the_torch_loop() -> None:
    assert _krylov_loop(torch.device("meta")) is _default_torch_krylov


def test_cpu_orthogonalizer_is_a_registered_entry_not_a_miss() -> None:
    from torchalg.utils.spectral import ORTHOGONALIZER_BY_DEVICE

    assert "cpu" in ORTHOGONALIZER_BY_DEVICE


def test_batched_callable_operator_is_the_torch_reason(block: torch.Tensor) -> None:
    plan = batched_pcg_plan(matrix=lambda v: v, b=block, preconditioner=Identity())

    assert plan is DesignatedReason.CALLABLE_OPERATOR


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

    assert raised.value.reason is RefusalReason.NO_EXPORT
