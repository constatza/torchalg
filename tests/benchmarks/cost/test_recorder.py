"""Exact W/Q/L/S totals of ``benchmarks.cost.recorder`` on hand-counted kernels.

Q is the compulsory traffic of one ideal pass: every distinct input read once plus every
output written once, at the tensors' real widths (float64 values, int64 CSR indices).
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from contextlib import AbstractContextManager

import pytest
import torch
from benchmarks.cost.recorder import OpCounts, count_ops

F64 = 8
I64 = 8


@pytest.fixture(
    params=[contextlib.nullcontext, torch.no_grad, torch.inference_mode],
    ids=["grad", "no_grad", "inference"],
)
def grad_mode(request: pytest.FixtureRequest) -> Callable[[], AbstractContextManager[object]]:
    """Inference mode dispatches composite ops (``matmul``, ``item``) undecomposed."""
    return request.param


def _count(
    grad_mode: Callable[[], AbstractContextManager[object]], fn: Callable[[], object]
) -> OpCounts:
    with grad_mode():
        return count_ops(fn)


def test_dense_matvec(grad_mode, dense_matrix: torch.Tensor, vector: torch.Tensor) -> None:
    n = vector.numel()
    assert _count(grad_mode, lambda: dense_matrix @ vector) == OpCounts(
        flops=2 * n * n, bytes=(n * n + n + n) * F64, launches=1, syncs=0
    )


def test_repeated_operand_is_read_once(dense_matrix: torch.Tensor) -> None:
    n = dense_matrix.shape[0]
    assert _count(torch.inference_mode, lambda: dense_matrix @ dense_matrix) == OpCounts(
        flops=2 * n**3, bytes=2 * n * n * F64, launches=1, syncs=0
    )


def test_csr_spmv(grad_mode, tridiagonal_csr: torch.Tensor, vector: torch.Tensor) -> None:
    n, nnz = vector.numel(), tridiagonal_csr._nnz()
    matrix_bytes = nnz * F64 + nnz * I64 + (n + 1) * I64
    assert _count(grad_mode, lambda: tridiagonal_csr @ vector) == OpCounts(
        flops=2 * nnz, bytes=matrix_bytes + 2 * n * F64, launches=1, syncs=0
    )


def test_dot(vector: torch.Tensor, other_vector: torch.Tensor) -> None:
    n = vector.numel()
    assert _count(torch.inference_mode, lambda: torch.dot(vector, other_vector)) == OpCounts(
        flops=2 * n, bytes=(2 * n + 1) * F64, launches=1, syncs=0
    )


def test_column_vecdot_under_inference_is_one_dot(
    column_block: torch.Tensor, other_column_block: torch.Tensor
) -> None:
    """Inference mode dispatches ``linalg_vecdot`` whole; other modes decompose it."""
    n, k = column_block.shape
    with torch.inference_mode():
        counts = count_ops(lambda: torch.linalg.vecdot(column_block, other_column_block, dim=0))
    assert counts == OpCounts(flops=2 * n * k, bytes=(2 * n * k + k) * F64, launches=1, syncs=0)


@pytest.mark.parametrize("norm", [torch.linalg.norm, torch.linalg.vector_norm, torch.norm])
def test_vector_norm_is_two_flops_per_element(
    norm: Callable[[torch.Tensor], torch.Tensor], vector: torch.Tensor
) -> None:
    n = vector.numel()
    assert _count(torch.inference_mode, lambda: norm(vector)) == OpCounts(
        flops=2 * n, bytes=(n + 1) * F64, launches=1, syncs=0
    )


def test_item_is_one_host_sync(grad_mode, scalar: torch.Tensor) -> None:
    assert _count(grad_mode, scalar.item) == OpCounts(flops=0, bytes=F64, launches=1, syncs=1)


def test_views_are_free(dense_matrix: torch.Tensor) -> None:
    assert _count(torch.inference_mode, lambda: dense_matrix.T[1:]) == OpCounts(0, 0, 0, 0)


def test_totals_accumulate_over_ops(vector: torch.Tensor, other_vector: torch.Tensor) -> None:
    n = vector.numel()
    assert count_ops(lambda: torch.dot(vector, other_vector).item()) == OpCounts(
        flops=2 * n, bytes=(2 * n + 2) * F64, launches=2, syncs=1
    )


type MaskedOp = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], object]

DATA_DEPENDENT_SHAPES: dict[str, MaskedOp] = {
    "nonzero": lambda _v, m, _r: m.nonzero(),
    "nonzero_as_tuple": lambda _v, m, _r: m.nonzero(as_tuple=True),
    "argwhere": lambda _v, m, _r: torch.argwhere(m),
    "where_condition_only": lambda _v, m, _r: torch.where(m),
    "masked_select": lambda v, m, _r: v.masked_select(m),
    "boolean_mask_index": lambda v, m, _r: v[m],
    "boolean_mask_index_put": lambda v, m, _r: v.clone().index_put_((m,), v[:1]),
    "unique": lambda _v, _m, r: torch.unique(r),
    "unique_with_inverse_and_counts": lambda _v, _m, r: torch.unique(
        r, return_inverse=True, return_counts=True
    ),
    "unique_dim": lambda _v, _m, r: torch.unique(r.view(-1, 1), dim=0),
    "unique_consecutive": lambda _v, _m, r: torch.unique_consecutive(r),
    "bincount": lambda _v, _m, r: torch.bincount(r, minlength=r.numel()),
    "repeat_interleave_counts": lambda _v, _m, r: torch.repeat_interleave(r),
    "repeat_interleave_by_tensor": lambda v, _m, r: torch.repeat_interleave(v, r),
}
"""Ops whose output size depends on tensor values: on an accelerator the host reads it back."""

STATIC_SHAPES: dict[str, MaskedOp] = {
    "integer_index": lambda v, _m, r: v[r],
    "masked_fill": lambda v, m, _r: v.masked_fill(m, 0.0),
    "boolean_mask_assign_scalar": lambda v, m, _r: v.clone().__setitem__(m, 0.0),
    "where_select": lambda v, m, _r: torch.where(m, v, 0.0),
    # The repeats fixture sums to the vector length, so ``output_size`` is exact.
    "repeat_interleave_sized": lambda v, _m, r: torch.repeat_interleave(
        v, r, output_size=v.numel()
    ),
    "repeat_interleave_by_int": lambda v, _m, _r: torch.repeat_interleave(v, 2),
}
"""Their static-shape counterparts, which never wait on the device."""


COMPOSITE_SHAPES = frozenset(
    {
        "repeat_interleave_by_tensor",
        "repeat_interleave_sized",
        "repeat_interleave_by_int",
        "where_select",
    }
)
"""Ops whose recorded op counts differ between grad modes (they decompose differently outside
inference mode), so every grad mode is worth checking. Measured on CPU: every other op records
identical counts under all three modes."""

_OTHER_MODES = [contextlib.nullcontext, torch.no_grad]


def _shape_cases(ops: dict[str, MaskedOp]) -> list[object]:
    """Every op under inference mode; composite ops also under the other grad modes."""
    cases: list[object] = []
    for name, op in ops.items():
        modes = [torch.inference_mode] + (_OTHER_MODES if name in COMPOSITE_SHAPES else [])
        cases += [pytest.param(mode, op, id=f"{name}-{mode.__name__}") for mode in modes]
    return cases


@pytest.mark.parametrize(("mode", "op"), _shape_cases(DATA_DEPENDENT_SHAPES))
def test_data_dependent_shape_is_one_host_sync(
    mode, op: MaskedOp, vector: torch.Tensor, mask: torch.Tensor, repeats: torch.Tensor
) -> None:
    assert _count(mode, lambda: op(vector, mask, repeats)).syncs == 1


@pytest.mark.parametrize(("mode", "op"), _shape_cases(STATIC_SHAPES))
def test_static_shape_is_no_host_sync(
    mode, op: MaskedOp, vector: torch.Tensor, mask: torch.Tensor, repeats: torch.Tensor
) -> None:
    assert _count(mode, lambda: op(vector, mask, repeats)).syncs == 0


def test_nonzero_counts(mask: torch.Tensor) -> None:
    selected = int(mask.sum())
    assert _count(torch.inference_mode, mask.nonzero) == OpCounts(
        flops=0, bytes=mask.numel() + selected * I64, launches=1, syncs=1
    )


def test_boolean_mask_gather_counts(vector: torch.Tensor, mask: torch.Tensor) -> None:
    selected = int(mask.sum())
    assert _count(torch.inference_mode, lambda: vector[mask]) == OpCounts(
        flops=0, bytes=mask.numel() + 2 * selected * F64, launches=1, syncs=1
    )
