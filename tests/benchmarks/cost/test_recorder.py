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


def test_repeated_operand_is_read_once(grad_mode, dense_matrix: torch.Tensor) -> None:
    n = dense_matrix.shape[0]
    assert _count(grad_mode, lambda: dense_matrix @ dense_matrix) == OpCounts(
        flops=2 * n**3, bytes=2 * n * n * F64, launches=1, syncs=0
    )


def test_csr_spmv(grad_mode, tridiagonal_csr: torch.Tensor, vector: torch.Tensor) -> None:
    n, nnz = vector.numel(), tridiagonal_csr._nnz()
    matrix_bytes = nnz * F64 + nnz * I64 + (n + 1) * I64
    assert _count(grad_mode, lambda: tridiagonal_csr @ vector) == OpCounts(
        flops=2 * nnz, bytes=matrix_bytes + 2 * n * F64, launches=1, syncs=0
    )


def test_dot(grad_mode, vector: torch.Tensor, other_vector: torch.Tensor) -> None:
    n = vector.numel()
    assert _count(grad_mode, lambda: torch.dot(vector, other_vector)) == OpCounts(
        flops=2 * n, bytes=(2 * n + 1) * F64, launches=1, syncs=0
    )


def test_item_is_one_host_sync(grad_mode, scalar: torch.Tensor) -> None:
    assert _count(grad_mode, scalar.item) == OpCounts(flops=0, bytes=F64, launches=1, syncs=1)


def test_views_are_free(grad_mode, dense_matrix: torch.Tensor) -> None:
    assert _count(grad_mode, lambda: dense_matrix.T[1:]) == OpCounts(0, 0, 0, 0)


def test_totals_accumulate_over_ops(vector: torch.Tensor, other_vector: torch.Tensor) -> None:
    n = vector.numel()
    assert count_ops(lambda: torch.dot(vector, other_vector).item()) == OpCounts(
        flops=2 * n, bytes=(2 * n + 2) * F64, launches=2, syncs=1
    )
