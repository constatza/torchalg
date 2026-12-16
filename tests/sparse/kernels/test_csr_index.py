"""Tests for ``torchalg.utils.csr_index``."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch

from torchalg.utils import native
from torchalg.utils.csr_index import compact_csr_indices
from torchalg.utils.weak_cache import fresh_memos


class TestCompactCsrIndices:
    def test_narrows_indices_and_shares_values(self, poisson_2d_csr: torch.Tensor) -> None:
        compact = compact_csr_indices(poisson_2d_csr)

        assert compact.crow_indices().dtype == torch.int32
        assert compact.col_indices().dtype == torch.int32
        assert compact.values().data_ptr() == poisson_2d_csr.values().data_ptr()

    def test_products_are_bit_identical(
        self, poisson_2d_csr: torch.Tensor, poisson_2d_dense: torch.Tensor
    ) -> None:
        vector = torch.linspace(-1.0, 2.0, poisson_2d_dense.shape[0], dtype=poisson_2d_dense.dtype)
        block = torch.stack([vector, vector.flip(0)], dim=1)
        compact = compact_csr_indices(poisson_2d_csr)

        assert torch.equal(compact @ vector, poisson_2d_csr @ vector)
        assert torch.equal(compact @ block, poisson_2d_csr @ block)

    def test_non_csr_and_already_compact_are_returned_unchanged(
        self, poisson_2d_csr: torch.Tensor, poisson_2d_dense: torch.Tensor
    ) -> None:
        compact = compact_csr_indices(poisson_2d_csr)

        assert compact_csr_indices(poisson_2d_dense) is poisson_2d_dense
        assert compact_csr_indices(compact) is compact


class TestNarrowOnce:
    @pytest.fixture
    def narrowings(self, monkeypatch: pytest.MonkeyPatch) -> list[None]:
        """One entry per CSR tensor built while narrowing."""
        calls: list[None] = []
        real = torch.sparse_csr_tensor

        def spy(*args, **kwargs):
            calls.append(None)
            return real(*args, **kwargs)

        monkeypatch.setattr(torch, "sparse_csr_tensor", spy)
        return calls

    def test_csr_operand_narrows_once_per_matrix(
        self, poisson_2d_csr: torch.Tensor, narrowings: list[None]
    ) -> None:
        with fresh_memos():
            first = native.csr_operand(poisson_2d_csr)
            second = native.csr_operand(poisson_2d_csr)
            third = compact_csr_indices(poisson_2d_csr)

        assert len(narrowings) == 1
        assert first is second is third

    def test_fresh_memos_clears_and_result_is_identical(
        self, poisson_2d_csr: torch.Tensor, narrowings: list[None]
    ) -> None:
        with fresh_memos():
            before = compact_csr_indices(poisson_2d_csr)
        after = compact_csr_indices(poisson_2d_csr)

        assert len(narrowings) == 2
        assert before is not after
        assert torch.equal(before.crow_indices(), after.crow_indices())
        assert torch.equal(before.col_indices(), after.col_indices())
        assert torch.equal(before.values(), after.values())

    def test_memo_entry_does_not_keep_the_matrix_alive(self, poisson_2d_csr: torch.Tensor) -> None:
        matrix = poisson_2d_csr.clone()
        reference = weakref.ref(matrix)
        compact_csr_indices(matrix)
        del matrix
        gc.collect()

        assert reference() is None
