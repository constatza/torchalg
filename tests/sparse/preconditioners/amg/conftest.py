"""Fixtures for the multiplicative composite of component preconditioners."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import torchalg.sparse.preconditioners.amg  # noqa: F401  (registers the native cycle compiler)
from tests.multigrid.conftest import StubComponent
from tests.native.conftest import with_cycle_export
from tests.support.depth import capped_at
from torchalg.multigrid import keep_torch_cycle
from torchalg.preconditioners.base import Placement
from torchalg.preconditioners.implementations.pod import coarse_only_pod_preconditioner
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.utils.spans import CoarseBasis

if TYPE_CHECKING:
    from collections.abc import Callable

    from torchalg.multigrid import AMGPreconditioner


@pytest.fixture
def smoothed_aggregation_amg() -> AMGPreconditioner:
    """A two-level sparse smoothed-aggregation V(1,1) AMG with the default Jacobi smoother."""
    return vcycle_amg(depth=capped_at(2), n_pre=1, n_post=1)


@pytest.fixture
def coarse_only(coarse_basis: CoarseBasis) -> AMGPreconditioner:
    """The coarse-only POD preconditioner of the Laplacian's lowest modes."""
    return coarse_only_pod_preconditioner(coarse_basis)


@pytest.fixture
def refused_component() -> StubComponent:
    """A component whose cycle has no native form."""
    return StubComponent()


@pytest.fixture
def flexible_component() -> StubComponent:
    """A nonlinear component, which a fixed composite must refuse."""
    return StubComponent(requires_flexible_cg=True)


@pytest.fixture
def failing_component() -> StubComponent:
    """A component whose ``setup`` raises."""
    return StubComponent(setups_before_failure=0)


@pytest.fixture
def component_pair(
    coarse_basis: CoarseBasis,
) -> Callable[[torch.dtype], tuple[AMGPreconditioner, AMGPreconditioner]]:
    """Factory of a fresh ``(smoothed aggregation AMG, coarse-only POD)`` pair in a dtype."""

    def build(dtype: torch.dtype) -> tuple[AMGPreconditioner, AMGPreconditioner]:
        return (
            vcycle_amg(depth=capped_at(2), n_pre=1, n_post=1),
            coarse_only_pod_preconditioner(CoarseBasis(coarse_basis.basis.to(dtype))),
        )

    return build


@pytest.fixture
def second_setup_fails() -> StubComponent:
    """A component whose first ``setup`` succeeds and whose second raises."""
    return StubComponent(setups_before_failure=1)


@pytest.fixture
def sequential_component() -> StubComponent:
    """A component bound by a sequential sweep."""
    return StubComponent(placement=Placement.SEQUENTIAL_SWEEP)


@pytest.fixture
def torch_component_pair(
    coarse_basis: CoarseBasis,
) -> tuple[AMGPreconditioner, AMGPreconditioner]:
    """The ``(AMG, coarse-only POD)`` pair whose cycles keep the torch cycle in float64."""
    return (
        with_cycle_export(vcycle_amg(depth=capped_at(2), n_pre=1, n_post=1), keep_torch_cycle),
        with_cycle_export(coarse_only_pod_preconditioner(coarse_basis), keep_torch_cycle),
    )


@pytest.fixture
def scaled_laplacian_csr(coarse_laplacian_dense: torch.Tensor) -> torch.Tensor:
    """``2 A`` as float64 CPU CSR: a second matrix on the native contract."""
    return (2.0 * coarse_laplacian_dense).to_sparse_csr()
