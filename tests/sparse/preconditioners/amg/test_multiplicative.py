"""``MultiplicativeComposite``: a fixed multiplicative-Schwarz composite of component cycles."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import pytest
import torch

from tests.multigrid.conftest import StubComponent
from torchalg import LoopPolicy, pcg
from torchalg.models.execution import (
    NativeApply,
    NativeLoop,
    NativeLoopUnavailable,
    RefusalReason,
)
from torchalg.multigrid.hierarchy import Compiled, TorchCycle
from torchalg.multigrid.multiplicative import (
    CompositeOrder,
    MultiplicativeComposite,
    multiplicative_sweep,
)
from torchalg.preconditioners.base import Placement, PreconditionerNotReadyError

if TYPE_CHECKING:
    from collections.abc import Callable

    from torchalg.multigrid import AMGPreconditioner
    from torchalg.utils.spans import CoarseBasis

ROUNDING = 1e-10
SWEEP_ROUNDING = 1e-12
TORCH_PATH_ROUNDING = 1e-4
ORDERS = [CompositeOrder.MULTIPLICATIVE, CompositeOrder.SYMMETRIZED]


def _dense_composite(
    matrix: torch.Tensor,
    m_dense: torch.Tensor,
    coarse_dense: torch.Tensor,
    order: CompositeOrder,
    residual: torch.Tensor,
) -> torch.Tensor:
    """``z = M r; z += C (r - A z); [z += M (r - A z)]`` from dense operators."""
    z = m_dense @ residual
    z = z + coarse_dense @ (residual - matrix @ z)
    if order is CompositeOrder.SYMMETRIZED:
        z = z + m_dense @ (residual - matrix @ z)
    return z


def _component_matrix(component: AMGPreconditioner, size: int) -> torch.Tensor:
    return component.apply(torch.eye(size, dtype=torch.float64))


@pytest.fixture(params=ORDERS, ids=lambda order: order.name.lower())
def order(request: pytest.FixtureRequest) -> CompositeOrder:
    """Each composite order."""
    return request.param


def test_native_composite_equals_the_dense_formula(
    smoothed_aggregation_amg: AMGPreconditioner,
    coarse_only: AMGPreconditioner,
    coarse_basis: CoarseBasis,
    coarse_laplacian_csr: torch.Tensor,
    coarse_laplacian_dense: torch.Tensor,
    coarse_residual: torch.Tensor,
    order: CompositeOrder,
) -> None:
    composite = MultiplicativeComposite((smoothed_aggregation_amg, coarse_only), order)
    composite.setup(coarse_laplacian_csr)
    assert isinstance(composite.cycle_form(), Compiled)
    smoothed_aggregation_amg.setup(coarse_laplacian_csr)  # the composite owns a copy
    size = coarse_laplacian_dense.shape[0]
    phi = coarse_basis.basis
    coarse_dense = phi @ torch.linalg.solve(phi.mT @ coarse_laplacian_dense @ phi, phi.mT)
    expected = _dense_composite(
        coarse_laplacian_dense,
        _component_matrix(smoothed_aggregation_amg, size),
        coarse_dense,
        order,
        coarse_residual,
    )
    torch.testing.assert_close(
        composite.apply(coarse_residual), expected, rtol=ROUNDING, atol=ROUNDING
    )


def test_native_equals_torch_path(
    component_pair: Callable[[torch.dtype], tuple[AMGPreconditioner, AMGPreconditioner]],
    coarse_laplacian_csr: torch.Tensor,
    coarse_residual: torch.Tensor,
    order: CompositeOrder,
) -> None:
    """The torch sweep runs off the contract (float32 CSR); the same cycle, to float32 rounding."""
    native = MultiplicativeComposite(component_pair(torch.float64), order)
    native.setup(coarse_laplacian_csr)
    on_torch = MultiplicativeComposite(component_pair(torch.float32), order)
    on_torch.setup(coarse_laplacian_csr.to(torch.float32))
    assert isinstance(native.cycle_form(), Compiled)
    assert isinstance(on_torch.cycle_form(), TorchCycle)
    torch.testing.assert_close(
        native.apply(coarse_residual),
        on_torch.apply(coarse_residual.to(torch.float32)).to(torch.float64),
        rtol=TORCH_PATH_ROUNDING,
        atol=TORCH_PATH_ROUNDING,
    )


def test_refused_component_raises_on_the_native_contract(
    smoothed_aggregation_amg: AMGPreconditioner,
    refused_component: StubComponent,
    coarse_laplacian_csr: torch.Tensor,
    coarse_residual: torch.Tensor,
) -> None:
    composite = MultiplicativeComposite(
        (smoothed_aggregation_amg, refused_component), CompositeOrder.SYMMETRIZED
    )
    composite.setup(coarse_laplacian_csr)
    with pytest.raises(NativeLoopUnavailable) as error:
        composite.apply(coarse_residual)
    assert error.value.reason is RefusalReason.NO_EXPORT


def test_flexible_component_is_refused_at_construction(
    smoothed_aggregation_amg: AMGPreconditioner, flexible_component: StubComponent
) -> None:
    with pytest.raises(ValueError, match="flexible"):
        MultiplicativeComposite(
            (smoothed_aggregation_amg, flexible_component), CompositeOrder.SYMMETRIZED
        )


def test_no_component_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="at least one"):
        MultiplicativeComposite((), CompositeOrder.SYMMETRIZED)


def test_fixed_composite_does_not_require_flexible_cg(
    smoothed_aggregation_amg: AMGPreconditioner,
) -> None:
    composite = MultiplicativeComposite((smoothed_aggregation_amg,), CompositeOrder.SYMMETRIZED)
    assert not composite.requires_flexible_cg


def test_not_ready_before_setup(
    smoothed_aggregation_amg: AMGPreconditioner, coarse_residual: torch.Tensor
) -> None:
    composite = MultiplicativeComposite((smoothed_aggregation_amg,), CompositeOrder.SYMMETRIZED)
    assert not composite.is_ready
    with pytest.raises(PreconditionerNotReadyError):
        composite.apply(coarse_residual)
    with pytest.raises(PreconditionerNotReadyError):
        composite.cycle_form()
    with pytest.raises(PreconditionerNotReadyError):
        composite.native_pcg_preconditioner()


def test_failed_setup_keeps_the_composite_unready(
    smoothed_aggregation_amg: AMGPreconditioner,
    failing_component: StubComponent,
    coarse_laplacian_csr: torch.Tensor,
) -> None:
    composite = MultiplicativeComposite(
        (smoothed_aggregation_amg, failing_component), CompositeOrder.SYMMETRIZED
    )
    with pytest.raises(RuntimeError, match="setup failed"):
        composite.setup(coarse_laplacian_csr)
    assert not composite.is_ready


def test_failed_resetup_leaves_the_composite_unready(
    smoothed_aggregation_amg: AMGPreconditioner,
    second_setup_fails: StubComponent,
    coarse_laplacian_csr: torch.Tensor,
) -> None:
    composite = MultiplicativeComposite(
        (smoothed_aggregation_amg, second_setup_fails), CompositeOrder.SYMMETRIZED
    )
    composite.setup(coarse_laplacian_csr)
    assert composite.is_ready
    with pytest.raises(RuntimeError, match="setup failed"):
        composite.setup(coarse_laplacian_csr)
    assert not composite.is_ready


def test_components_are_owned_by_the_composite(
    smoothed_aggregation_amg: AMGPreconditioner,
    coarse_only: AMGPreconditioner,
    component_pair: Callable[[torch.dtype], tuple[AMGPreconditioner, AMGPreconditioner]],
    coarse_laplacian_csr: torch.Tensor,
    scaled_laplacian_csr: torch.Tensor,
    coarse_residual: torch.Tensor,
    order: CompositeOrder,
) -> None:
    """One ``M`` given to two composites set up on different matrices keeps each ``A``."""
    shared = (smoothed_aggregation_amg, coarse_only)
    first = MultiplicativeComposite(shared, order).setup(coarse_laplacian_csr)
    second = MultiplicativeComposite(shared, order).setup(scaled_laplacian_csr)
    alone = MultiplicativeComposite(component_pair(torch.float64), order).setup(
        coarse_laplacian_csr
    )
    assert not smoothed_aggregation_amg.is_ready
    torch.testing.assert_close(
        first.apply(coarse_residual), alone.apply(coarse_residual), rtol=0.0, atol=0.0
    )
    assert not torch.allclose(first.apply(coarse_residual), second.apply(coarse_residual))


def test_placement_is_sequential_when_any_component_is(
    refused_component: StubComponent, sequential_component: StubComponent
) -> None:
    mixed = MultiplicativeComposite((refused_component, sequential_component), ORDERS[0])
    spmv = MultiplicativeComposite((refused_component,), ORDERS[0])
    assert mixed.placement is Placement.SEQUENTIAL_SWEEP
    assert spmv.placement is Placement.SPMV_BOUND


def test_move_to_float32_decides_the_torch_path_again(
    component_pair: Callable[[torch.dtype], tuple[AMGPreconditioner, AMGPreconditioner]],
    coarse_laplacian_csr: torch.Tensor,
    coarse_residual: torch.Tensor,
    order: CompositeOrder,
) -> None:
    moved = MultiplicativeComposite(component_pair(torch.float64), order)
    moved.setup(coarse_laplacian_csr)
    moved.to(torch.float32)
    recomputed = MultiplicativeComposite(component_pair(torch.float32), order)
    recomputed.setup(coarse_laplacian_csr.to(torch.float32))
    assert moved.is_ready
    assert isinstance(moved.cycle_form(), TorchCycle)
    residual = coarse_residual.to(torch.float32)
    torch.testing.assert_close(
        moved.apply(residual),
        recomputed.apply(residual),
        rtol=TORCH_PATH_ROUNDING,
        atol=TORCH_PATH_ROUNDING,
    )


def test_pickle_round_trip_applies_natively_like_the_original(
    component_pair: Callable[[torch.dtype], tuple[AMGPreconditioner, AMGPreconditioner]],
    coarse_laplacian_csr: torch.Tensor,
    coarse_residual: torch.Tensor,
    order: CompositeOrder,
) -> None:
    original = MultiplicativeComposite(component_pair(torch.float64), order)
    original.setup(coarse_laplacian_csr)
    loaded = pickle.loads(pickle.dumps(original))
    assert isinstance(loaded.cycle_form(), Compiled)
    torch.testing.assert_close(
        loaded.apply(coarse_residual), original.apply(coarse_residual), rtol=0.0, atol=0.0
    )


def test_native_composite_equals_the_torch_sweep_in_float64(
    component_pair: Callable[[torch.dtype], tuple[AMGPreconditioner, AMGPreconditioner]],
    torch_component_pair: tuple[AMGPreconditioner, AMGPreconditioner],
    coarse_laplacian_csr: torch.Tensor,
    coarse_residual: torch.Tensor,
    order: CompositeOrder,
) -> None:
    """The torch sweep over components that keep their torch cycles, in float64."""
    native = MultiplicativeComposite(component_pair(torch.float64), order)
    native.setup(coarse_laplacian_csr)
    for component in torch_component_pair:
        component.setup(coarse_laplacian_csr)
    want = multiplicative_sweep(
        coarse_laplacian_csr,
        [component.apply for component in torch_component_pair],
        order,
        coarse_residual,
    )
    torch.testing.assert_close(
        native.apply(coarse_residual), want, rtol=SWEEP_ROUNDING, atol=SWEEP_ROUNDING
    )


def test_pcg_converges_with_the_composite(
    smoothed_aggregation_amg: AMGPreconditioner,
    coarse_only: AMGPreconditioner,
    coarse_laplacian_csr: torch.Tensor,
    coarse_residual: torch.Tensor,
) -> None:
    composite = MultiplicativeComposite(
        (smoothed_aggregation_amg, coarse_only), CompositeOrder.SYMMETRIZED
    )
    composite.setup(coarse_laplacian_csr)
    solution, result = pcg(
        coarse_laplacian_csr, coarse_residual, preconditioner=composite, loop=LoopPolicy.NATIVE
    )
    assert result.converged
    assert result.execution.loop == NativeLoop(NativeApply.CYCLE)
    residual = coarse_residual - coarse_laplacian_csr @ solution
    assert torch.linalg.vector_norm(residual) <= 1e-6 * torch.linalg.vector_norm(coarse_residual)
