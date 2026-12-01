"""``benchmarks.algorithms.batched_k``: the traffic model and the equal-work checks."""

from __future__ import annotations

import pytest
import torch
from benchmarks.algorithms.batched_k import (
    FIXED_ITERATIONS,
    Leg,
    Method,
    SystemShape,
    amg_block_difference,
    iteration_bytes,
    native_batched_seconds,
    native_block_equals_columns,
    panel_widths,
    panels_of,
    per_column_difference,
    runs_native_block,
    torch_loop,
)

from torchalg._native_pcg import batched_pcg_plan, preconditioner_export
from torchalg.preconditioners.base import Preconditioner

AGREEMENT = 1e-12
BANDWIDTH = 1e10
CACHE_BYTES = 4e5
PANEL = 2
"""Splits the fixture's 3 columns into an uneven pair of panels."""
NATIVE_BATCHED_METHODS = [Method.IC0, Method.AMG_GS]
"""The methods ``BatchedPCGSolver`` dispatches to the native batched loop."""


def test_one_column_costs_the_same_in_both_native_loops(system_shape: SystemShape) -> None:
    single = iteration_bytes(Leg.NATIVE_SINGLE, system_shape, 1).total
    assert iteration_bytes(Leg.NATIVE_BATCHED, system_shape, 1).total == pytest.approx(single)


@pytest.mark.parametrize("k", [2, 16])
def test_native_single_repeats_every_byte_per_column(system_shape: SystemShape, k: int) -> None:
    single = iteration_bytes(Leg.NATIVE_SINGLE, system_shape, 1).total
    assert iteration_bytes(Leg.NATIVE_SINGLE, system_shape, k).total == pytest.approx(k * single)


@pytest.mark.parametrize("k", [2, 16])
def test_native_batched_reads_each_matrix_once(system_shape: SystemShape, k: int) -> None:
    one, two = (iteration_bytes(Leg.NATIVE_BATCHED, system_shape, c).total for c in (1, 2))
    batched = iteration_bytes(Leg.NATIVE_BATCHED, system_shape, k).total
    assert batched == pytest.approx(one + (k - 1) * (two - one))
    assert batched < iteration_bytes(Leg.NATIVE_SINGLE, system_shape, k).total


def test_torch_ic0_reads_the_factor_once_per_four_columns(ic0_system_shape: SystemShape) -> None:
    totals = [iteration_bytes(Leg.TORCH_BATCHED, ic0_system_shape, k).total for k in (3, 4, 5)]
    assert totals[2] - totals[1] > totals[1] - totals[0]


def test_panels_win_only_when_the_full_block_spills(system_shape: SystemShape) -> None:
    def flat(_working_set: float, _threads: int) -> float:
        return BANDWIDTH

    def tiered(working_set: float, _threads: int) -> float:
        return BANDWIDTH if working_set <= CACHE_BYTES else BANDWIDTH / 10

    k = 16
    unpanelled = iteration_bytes(Leg.NATIVE_BATCHED, system_shape, k).total / BANDWIDTH
    assert native_batched_seconds(system_shape, k, 1, flat) == pytest.approx(unpanelled)
    assert native_batched_seconds(system_shape, k, 1, tiered) < unpanelled * 10


def test_every_method_runs_the_native_single_loop(preconditioner: Preconditioner) -> None:
    assert preconditioner_export(preconditioner) is not None


def test_batched_and_per_column_solves_agree(
    matrix: torch.Tensor, preconditioner: Preconditioner, block: torch.Tensor
) -> None:
    difference = per_column_difference(matrix, preconditioner, block, FIXED_ITERATIONS)
    assert difference <= AGREEMENT


def test_native_block_runs_for_the_dispatched_methods_only(
    method: Method, matrix: torch.Tensor, preconditioner: Preconditioner, block: torch.Tensor
) -> None:
    assert runs_native_block(matrix, preconditioner, block) == (method in NATIVE_BATCHED_METHODS)


@pytest.mark.parametrize("method", NATIVE_BATCHED_METHODS, ids=str)
def test_torch_loop_pins_the_batched_solver_to_torch(
    matrix: torch.Tensor, preconditioner: Preconditioner, block: torch.Tensor
) -> None:
    assert batched_pcg_plan(matrix=matrix, b=block, preconditioner=preconditioner) is not None
    with torch_loop():
        assert batched_pcg_plan(matrix=matrix, b=block, preconditioner=preconditioner) is None
    assert batched_pcg_plan(matrix=matrix, b=block, preconditioner=preconditioner) is not None


@pytest.mark.parametrize("method", NATIVE_BATCHED_METHODS, ids=str)
def test_native_block_and_its_panels_equal_native_columns_bitwise(
    matrix: torch.Tensor, preconditioner: Preconditioner, block: torch.Tensor
) -> None:
    assert native_block_equals_columns(
        matrix, preconditioner, block, FIXED_ITERATIONS, widths=(PANEL,)
    )


@pytest.mark.parametrize(("k", "widths"), [(1, ()), (4, ()), (16, (4, 8)), (64, (4, 8, 16))])
def test_panels_split_the_block_into_two_or_more(k: int, widths: tuple[int, ...]) -> None:
    assert panel_widths(k) == widths


def test_panels_rebuild_the_block(block: torch.Tensor) -> None:
    panels = panels_of(block, PANEL)
    assert all(panel.is_contiguous() for panel in panels)
    assert torch.equal(torch.cat(panels, dim=1), block)


def test_panelled_and_per_column_solves_agree(
    matrix: torch.Tensor, preconditioner: Preconditioner, block: torch.Tensor
) -> None:
    difference = per_column_difference(
        matrix, preconditioner, block, FIXED_ITERATIONS, widths=(PANEL,)
    )
    assert difference <= AGREEMENT


def test_amg_block_apply_matches_per_column_applies(
    amg_gs: Preconditioner, block: torch.Tensor
) -> None:
    assert amg_block_difference(amg_gs, block) <= AGREEMENT
