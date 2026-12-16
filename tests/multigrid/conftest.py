"""Fixtures for the multigrid unit tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pytest
import torch

from torchalg.multigrid.hierarchy import (
    Compiled,
    CycleShape,
    DecidedForm,
    Refused,
    TorchCycle,
    TorchCycleCause,
    VGamma,
)
from torchalg.preconditioners.base import Placement

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torchalg.multigrid.protocols import CompiledCycle
    from torchalg.preconditioners.base import PreconditionerContext


@dataclass(frozen=True, slots=True)
class StubCompiledCycle:
    """A compiled cycle that is never run; ``composite_form`` only passes it along.

    ``label`` tells two stubs apart, so a swap of them is a failing comparison.
    """

    label: str = ""
    shape: CycleShape = field(default_factory=lambda: CycleShape(VGamma(), 1, 1))

    def takes(self, rhs: torch.Tensor) -> bool:
        """Accept every operand."""
        return True

    def __call__(self, rhs: torch.Tensor) -> torch.Tensor:
        """Return ``rhs``."""
        return rhs


@dataclass(slots=True)
class StubComponent:
    """A component that reports a fixed form and applies the identity.

    ``form`` builds the reported form on demand: a composite deep copies its components, and a
    copied ``Compiled`` form is ``Undecided`` (a compiled copy is never carried over).
    ``setups_before_failure`` is the number of ``setup`` calls that succeed before the next
    one raises; ``None`` never fails.
    """

    form: Callable[[], DecidedForm] = Refused
    requires_flexible_cg: bool = False
    setups_before_failure: int | None = None
    placement: Placement = Placement.SPMV_BOUND
    setups: int = 0

    def setup(
        self, matrix: torch.Tensor, context: PreconditionerContext | None = None
    ) -> StubComponent:
        """Count the call, or fail when built to."""
        self.setups += 1
        if self.setups_before_failure is not None and self.setups > self.setups_before_failure:
            raise RuntimeError("setup failed")
        return self

    def apply(
        self, residual: torch.Tensor, context: PreconditionerContext | None = None
    ) -> torch.Tensor:
        """Return ``residual``."""
        return residual.clone()

    def cycle_form(self) -> DecidedForm:
        """The fixed form."""
        return self.form()


@dataclass(slots=True)
class CompileRecorder:
    """A ``compile`` callback that records its arguments and returns a fixed form."""

    result: Compiled | Refused
    calls: list[tuple[tuple[CompiledCycle, ...], tuple[int, ...]]] = field(default_factory=list)

    def __call__(self, cycles: Sequence[CompiledCycle], order: Sequence[int]) -> Compiled | Refused:
        """Record ``(cycles, order)`` and return ``result``."""
        self.calls.append((tuple(cycles), tuple(order)))
        return self.result


@pytest.fixture
def compiled_forms() -> tuple[Compiled, Compiled]:
    """Two compiled forms over distinct stub cycles."""
    return Compiled(StubCompiledCycle("first")), Compiled(StubCompiledCycle("second"))


@pytest.fixture
def torch_forms() -> tuple[TorchCycle, TorchCycle]:
    """Two distinct torch-cycle forms, told apart by cause."""
    return TorchCycle(TorchCycleCause.KEPT), TorchCycle(TorchCycleCause.OFF_CONTRACT)


@pytest.fixture
def compile_recorder() -> CompileRecorder:
    """A fresh recording ``compile`` callback."""
    return CompileRecorder(result=Compiled(StubCompiledCycle("result")))


@pytest.fixture
def sweep_matrix() -> torch.Tensor:
    """A small dense ``A`` for the sweep."""
    return torch.tensor([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]], dtype=torch.float64)


@pytest.fixture
def sweep_maps() -> tuple[torch.Tensor, torch.Tensor]:
    """Two dense linear maps standing in for two cycles."""
    first = torch.tensor([[0.25, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    second = torch.tensor([[0.3, 0.1, 0.0], [0.1, 0.4, 0.1], [0.0, 0.1, 0.6]], dtype=torch.float64)
    return first, second


@pytest.fixture
def sweep_residual() -> torch.Tensor:
    """A residual vector."""
    return torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)


@pytest.fixture
def compiled_component() -> StubComponent:
    """A component whose cycle compiled, for a composite that asks the registry."""
    return StubComponent(form=lambda: Compiled(StubCompiledCycle("component")))
