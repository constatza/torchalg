"""Tests for ``torchalg.utils.weak_cache.weak_memo``."""

from __future__ import annotations

import gc
import weakref
from dataclasses import dataclass

import pytest
import torch

from torchalg.utils.weak_cache import TensorMemo, WeakMemo, fresh_memos, tensor_memo, weak_memo


class TestWeakMemo:
    def test_same_object_and_key_computes_once(self) -> None:
        calls: list[int] = []

        @weak_memo
        def scaled(matrix: torch.Tensor, factor: float) -> torch.Tensor:
            calls.append(1)
            return matrix * factor

        matrix = torch.ones(3)
        assert scaled(matrix, 2.0) is scaled(matrix, 2.0)
        assert len(calls) == 1

    def test_distinct_keys_and_distinct_objects_compute_separately(self) -> None:
        calls: list[int] = []

        @weak_memo
        def scaled(matrix: torch.Tensor, factor: float) -> torch.Tensor:
            calls.append(1)
            return matrix * factor

        first, second = torch.ones(3), torch.ones(3)  # equal values, distinct objects
        scaled(first, 1.0)
        scaled(first, 2.0)
        scaled(second, 1.0)
        assert len(calls) == 3

    def test_cache_does_not_keep_the_matrix_alive(self) -> None:
        @weak_memo
        def scaled(matrix: torch.Tensor, factor: float) -> torch.Tensor:
            return matrix * factor

        matrix = torch.ones(3)
        reference = weakref.ref(matrix)
        scaled(matrix, 2.0)
        del matrix
        gc.collect()
        assert reference() is None


class TestTensorMemo:
    """``tensor_memo``: one result per tensor object until it is edited in place."""

    def test_same_tensor_computes_once(self) -> None:
        calls: list[int] = []

        @tensor_memo
        def total(matrix: torch.Tensor) -> torch.Tensor:
            calls.append(1)
            return matrix.sum()

        matrix = torch.ones(3)
        assert total(matrix) is total(matrix)
        assert len(calls) == 1

    def test_in_place_edit_recomputes(self) -> None:
        @tensor_memo
        def total(matrix: torch.Tensor) -> torch.Tensor:
            return matrix.sum()

        matrix = torch.ones(3)
        before = total(matrix)
        matrix[0] = 5.0
        assert before == 3.0
        assert total(matrix) == 7.0

    def test_inference_tensor_bypasses_the_cache(self) -> None:
        calls: list[int] = []

        @tensor_memo
        def total(matrix: torch.Tensor) -> torch.Tensor:
            calls.append(1)
            return matrix.sum()

        with torch.inference_mode():
            matrix = torch.ones(3)
        total(matrix)
        total(matrix)
        assert len(calls) == 2


@dataclass(slots=True)
class CountedMemos:
    """Two memoized functions sharing one call log, and a subject they memoize on."""

    calls: list[str]
    first: WeakMemo[torch.Tensor]
    second: TensorMemo[torch.Tensor]
    subject: torch.Tensor


@pytest.fixture
def counted() -> CountedMemos:
    calls: list[str] = []

    @weak_memo
    def first(matrix: torch.Tensor) -> torch.Tensor:
        calls.append("first")
        return matrix * 2.0

    @tensor_memo
    def second(matrix: torch.Tensor) -> torch.Tensor:
        calls.append("second")
        return matrix.sum()

    return CountedMemos(calls, first, second, torch.ones(3))


class TestCacheClear:
    """``cache_clear`` and ``fresh_memos``: a setup can be made to pay its memoized work."""

    def test_cache_clear_recomputes_only_that_function(self, counted: CountedMemos) -> None:
        counted.first(counted.subject)
        counted.second(counted.subject)
        counted.first.cache_clear()
        counted.first(counted.subject)
        counted.second(counted.subject)
        assert counted.calls == ["first", "second", "first"]

    def test_tensor_memo_cache_clear_recomputes(self, counted: CountedMemos) -> None:
        counted.second(counted.subject)
        counted.second.cache_clear()
        counted.second(counted.subject)
        assert counted.calls == ["second", "second"]

    def test_fresh_memos_clears_on_entry_and_exit(self, counted: CountedMemos) -> None:
        counted.first(counted.subject)
        with fresh_memos():
            counted.first(counted.subject)
            counted.second(counted.subject)
            counted.first(counted.subject)
            counted.second(counted.subject)
        counted.second(counted.subject)
        assert counted.calls == ["first", "first", "second", "second"]

    def test_collected_memo_leaves_the_registry(self, counted: CountedMemos) -> None:
        reference = weakref.ref(counted.first)
        counted.first(counted.subject)
        del counted.first
        gc.collect()
        assert reference() is None
        with fresh_memos():
            counted.second(counted.subject)
        assert counted.calls == ["first", "second"]
