"""Tests for ``torchalg.sparse.preconditioners.amg._presets``.

Sparse-CSR sibling of
``preconditioners.implementations.amg._presets`` - same shared wiring
(setup cycle, solve-time cycle factory, seeded draw, placeholder
coarsening), built from this package's own sparse-native
``GaussSeidelMemo``/``dense_pseudo_inverse_coarse_solver`` instead of the dense
versions.
"""

from __future__ import annotations

import pytest
import torch

from torchalg.sparse.preconditioners.amg._presets import PrebuiltCoarsening, seeded_draw


class TestSeededDraw:
    def test_same_seed_is_deterministic(self) -> None:
        draw_a = seeded_draw(0)
        draw_b = seeded_draw(0)
        torch.testing.assert_close(draw_a(5), draw_b(5))

    def test_different_seeds_differ(self) -> None:
        draw_a = seeded_draw(0)
        draw_b = seeded_draw(1)
        assert not torch.allclose(draw_a(5), draw_b(5))


class TestPrebuiltCoarsening:
    def test_build_transfer_always_raises(self) -> None:
        coarsening = PrebuiltCoarsening("test preset")
        matrix = torch.eye(3).to_sparse_csr()
        with pytest.raises(RuntimeError):
            coarsening.build_transfer(matrix)
