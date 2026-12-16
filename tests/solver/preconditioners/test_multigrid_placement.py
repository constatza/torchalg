"""Placement of multigrid preconditioners follows their solve-time smoother (dense tree)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from torchalg.multigrid import VCycle, WCycle
from torchalg.preconditioners.base import Placement
from torchalg.preconditioners.implementations.amg import (
    AdaptiveSAPreconditioner,
    BootstrapAMGPreconditioner,
    GaussSeidelSmoother,
    JacobiSmoother,
    MultigridSmoother,
    vcycle_amg,
    wcycle_amg,
)
from torchalg.preconditioners.implementations.amg.bootcmatch import BootCMatchPreconditioner
from torchalg.preconditioners.implementations.pod.variants import pod2g_preconditioner
from torchalg.utils.pod_basis import BasisRoute, FixedRank, fit_pod
from torchalg.utils.spans import Snapshots

if TYPE_CHECKING:
    from collections.abc import Callable

    from torchalg.preconditioners.base import Preconditioner

POD_RANK = 2


@pytest.fixture
def snapshots() -> torch.Tensor:
    """Tiny snapshot ensemble for the POD preset."""
    generator = torch.Generator().manual_seed(0)
    return torch.randn(4, 8, generator=generator, dtype=torch.float64)


@pytest.mark.parametrize(
    ("smoother", "expected"),
    [
        (JacobiSmoother(), Placement.SPMV_BOUND),
        (GaussSeidelSmoother(), Placement.SEQUENTIAL_SWEEP),
    ],
    ids=["jacobi", "gauss_seidel"],
)
class TestSmootherPlacement:
    @pytest.mark.parametrize("cycle_class", [VCycle])
    def test_cycle_exposes_the_smoother_kind(
        self,
        cycle_class: type[VCycle | WCycle],
        smoother: JacobiSmoother | GaussSeidelSmoother,
        expected: Placement,
    ) -> None:
        assert cycle_class(smoother).placement is expected


def _pod2g(smoother: MultigridSmoother | None, snapshots: torch.Tensor) -> Preconditioner:
    """POD-2G on ``snapshots``; ``None`` leaves the preset's default smoother."""
    basis = fit_pod(Snapshots(snapshots), FixedRank(POD_RANK), BasisRoute.SVD)
    if smoother is None:
        return pod2g_preconditioner(basis)
    return pod2g_preconditioner(basis, smoother=smoother)


# Each entry builds a preset around ``smoother``; ``None`` leaves the preset's default.
_PRESET_FACTORIES: dict[str, Callable[..., Preconditioner]] = {
    "vcycle_amg": lambda smoother, snapshots: vcycle_amg(smoother=smoother),
    "wcycle_amg": lambda smoother, snapshots: wcycle_amg(smoother=smoother),
    "pod2g": _pod2g,
    "adaptive_sa": lambda smoother, snapshots: AdaptiveSAPreconditioner(smoother=smoother),
    "bootstrap": lambda smoother, snapshots: BootstrapAMGPreconditioner(smoother=smoother),
    "bootcmatch": lambda smoother, snapshots: BootCMatchPreconditioner(smoother=smoother),
}


@pytest.mark.parametrize("factory", _PRESET_FACTORIES.values(), ids=list(_PRESET_FACTORIES))
class TestPresetPlacement:
    def test_instance_placement_does_not_leak_to_the_class(
        self, factory: Callable[..., Preconditioner], snapshots: torch.Tensor
    ) -> None:
        sequential = factory(GaussSeidelSmoother(), snapshots)
        jacobi = factory(JacobiSmoother(), snapshots)
        assert sequential.placement is Placement.SEQUENTIAL_SWEEP
        assert jacobi.placement is Placement.SPMV_BOUND


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        (_PRESET_FACTORIES["vcycle_amg"], Placement.SPMV_BOUND),
        (_PRESET_FACTORIES["wcycle_amg"], Placement.SPMV_BOUND),
        (_PRESET_FACTORIES["pod2g"], Placement.SPMV_BOUND),
        (_PRESET_FACTORIES["adaptive_sa"], Placement.SEQUENTIAL_SWEEP),
        (_PRESET_FACTORIES["bootstrap"], Placement.SEQUENTIAL_SWEEP),
        (_PRESET_FACTORIES["bootcmatch"], Placement.SPMV_BOUND),
    ],
    ids=list(_PRESET_FACTORIES),
)
def test_default_placement_follows_the_default_smoother(
    factory: Callable[..., Preconditioner], expected: Placement, snapshots: torch.Tensor
) -> None:
    """Jacobi by default; Gauss-Seidel for adaptive SA (PyAMG's default) and bootstrap AMG."""
    assert factory(None, snapshots).placement is expected
