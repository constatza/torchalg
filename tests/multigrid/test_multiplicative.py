"""``composite_form`` and ``multiplicative_sweep``: the multiplicative composite's pieces."""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

import pytest
import torch

from torchalg.multigrid.hierarchy import Compiled, Refused, TorchCycle
from torchalg.multigrid.multiplicative import (
    CompositeOrder,
    application_order,
    composite_form,
    multiplicative_sweep,
)

if TYPE_CHECKING:
    from .conftest import CompileRecorder, StubComponent


def test_application_order_multiplicative_is_one_pass() -> None:
    assert application_order((0, 1, 2), CompositeOrder.MULTIPLICATIVE) == (0, 1, 2)


def test_application_order_symmetrized_returns_back() -> None:
    assert application_order((0, 1, 2), CompositeOrder.SYMMETRIZED) == (0, 1, 2, 1, 0)


def test_refused_wins_over_torch_and_compiled(
    compiled_forms: tuple[Compiled, Compiled],
    torch_forms: tuple[TorchCycle, TorchCycle],
    compile_recorder: CompileRecorder,
) -> None:
    forms = [compiled_forms[0], torch_forms[0], Refused(), compiled_forms[1]]
    assert composite_form(forms, CompositeOrder.SYMMETRIZED, compile_recorder) == Refused()
    assert compile_recorder.calls == []


def test_first_torch_cycle_wins_over_compiled(
    compiled_forms: tuple[Compiled, Compiled],
    torch_forms: tuple[TorchCycle, TorchCycle],
    compile_recorder: CompileRecorder,
) -> None:
    forms = [compiled_forms[0], torch_forms[0], torch_forms[1], compiled_forms[1]]
    result = composite_form(forms, CompositeOrder.MULTIPLICATIVE, compile_recorder)
    assert result is torch_forms[0]
    assert compile_recorder.calls == []


@pytest.mark.parametrize(
    ("order", "indices"),
    [
        (CompositeOrder.SYMMETRIZED, (0, 1, 0)),
        (CompositeOrder.MULTIPLICATIVE, (0, 1)),
    ],
)
def test_all_compiled_calls_compile_with_the_order_indices(
    compiled_forms: tuple[Compiled, Compiled],
    compile_recorder: CompileRecorder,
    order: CompositeOrder,
    indices: tuple[int, ...],
) -> None:
    result = composite_form(list(compiled_forms), order, compile_recorder)
    assert result == compile_recorder.result
    assert compile_recorder.calls == [((compiled_forms[0].cycle, compiled_forms[1].cycle), indices)]


@pytest.mark.parametrize("order", list(CompositeOrder))
def test_sweep_matches_dense_hand_computation(
    sweep_matrix: torch.Tensor,
    sweep_maps: tuple[torch.Tensor, torch.Tensor],
    sweep_residual: torch.Tensor,
    order: CompositeOrder,
) -> None:
    first, second = sweep_maps
    expected = torch.zeros_like(sweep_residual)
    visits = (first, second) if order is CompositeOrder.MULTIPLICATIVE else (first, second, first)
    for step in visits:
        expected = expected + step @ (sweep_residual - sweep_matrix @ expected)

    actual = multiplicative_sweep(
        sweep_matrix,
        [lambda r: first @ r, lambda r: second @ r],
        order,
        sweep_residual,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_unregistered_device_type_refuses_the_composite(
    monkeypatch: pytest.MonkeyPatch, compiled_component: StubComponent
) -> None:
    from torchalg.multigrid import multiplicative

    monkeypatch.setattr(multiplicative, "_COMPILERS", {})
    monkeypatch.setattr(
        multiplicative, "COMPOSITE_EXPORT_BY_DEVICE", MappingProxyType(multiplicative._COMPILERS)
    )
    composite = multiplicative.MultiplicativeComposite(
        (compiled_component,), CompositeOrder.SYMMETRIZED
    )
    composite.setup(torch.eye(3, dtype=torch.float64))
    assert composite.cycle_form() == Refused()


def test_register_composite_export_fills_the_read_only_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torchalg.multigrid import multiplicative

    registry: dict[str, multiplicative.CompositeCompiler] = {}
    monkeypatch.setattr(multiplicative, "_COMPILERS", registry)
    monkeypatch.setattr(multiplicative, "COMPOSITE_EXPORT_BY_DEVICE", MappingProxyType(registry))
    multiplicative.register_composite_export("fake", multiplicative._no_compiler)
    assert multiplicative.COMPOSITE_EXPORT_BY_DEVICE["fake"] is multiplicative._no_compiler
    assert isinstance(multiplicative.COMPOSITE_EXPORT_BY_DEVICE, MappingProxyType)
