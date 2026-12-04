"""Tests for ``torchalg.sparse.preconditioners.amg._compatible_relaxation``.

Dense-as-oracle, this project's standing rule: every function is checked
against its dense sibling
(``preconditioners.implementations.amg._compatible_relaxation``) given the
same matrix (one dense, one its sparse CSR twin), the same coarse
mask/priority/seeded draw, and the sparse ``GaussSeidelMemo`` relaxation in
place of a dense symmetric Gauss-Seidel oracle built from ``solve_triangular``
(``tests/sparse/conftest.py``), so the comparison does not depend on the dense
smoother classes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pyamg
import pytest
import torch

from tests.support.reference_native import torch_independent_set
from torchalg.preconditioners.implementations.amg._compatible_relaxation import (
    _independent_set_of as dense_independent_set_of,
)
from torchalg.preconditioners.implementations.amg._compatible_relaxation import (
    compatible_relaxation_coarsening as dense_compatible_relaxation_coarsening,
)
from torchalg.preconditioners.implementations.amg._compatible_relaxation import (
    cr_rate as dense_cr_rate,
)
from torchalg.preconditioners.implementations.amg._compatible_relaxation import (
    hcr_operator as dense_hcr_operator,
)
from torchalg.sparse.kernels import triangular as triangular_kernel
from torchalg.sparse.preconditioners.amg._compatible_relaxation import (
    _independent_set_of,
    compatible_relaxation_coarsening,
    cr_rate,
    hcr_operator,
)
from torchalg.sparse.preconditioners.amg.smoothers import GaussSeidelMemo

if TYPE_CHECKING:
    from tests.sparse.conftest import DenseRelaxation


@pytest.fixture
def two_of_eight_coarse_mask() -> torch.Tensor:
    return torch.tensor([False, False, True, False, False, True, False, False])


@pytest.fixture
def ones_vector_8(torch_dtype: torch.dtype) -> torch.Tensor:
    return torch.ones(8, dtype=torch_dtype)


@pytest.fixture
def seeded_draw_factory(
    torch_dtype: torch.dtype,
) -> Callable[[int], Callable[[int], torch.Tensor]]:
    def _factory(seed: int) -> Callable[[int], torch.Tensor]:
        generator = torch.Generator().manual_seed(seed)

        def _draw(n: int) -> torch.Tensor:
            return torch.rand(n, generator=generator, dtype=torch_dtype)

        return _draw

    return _factory


@pytest.fixture
def five_true_candidates() -> torch.Tensor:
    return torch.ones(5, dtype=torch.bool)


@pytest.fixture
def descending_priority_5() -> torch.Tensor:
    return torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0])


@pytest.fixture
def skip_one_guidance_graph_5() -> torch.Tensor:
    """Boolean graph connecting 0<->2 and 1<->3 - disjoint from the matrix's own adjacent-index graph."""
    graph = torch.zeros(5, 5, dtype=torch.bool)
    graph[0, 2] = graph[2, 0] = True
    graph[1, 3] = graph[3, 1] = True
    return graph


@pytest.fixture
def path_graph_5() -> torch.Tensor:
    graph = torch.zeros(5, 5, dtype=torch.bool)
    for i in range(4):
        graph[i, i + 1] = graph[i + 1, i] = True
    return graph


@pytest.fixture
def end_heavy_measure_5() -> torch.Tensor:
    return torch.tensor([1.0, 0.5, 0.5, 0.5, 0.5], dtype=torch.float64)


@pytest.fixture
def path_graph_4() -> torch.Tensor:
    graph = torch.zeros(4, 4, dtype=torch.bool)
    for i in range(3):
        graph[i, i + 1] = graph[i + 1, i] = True
    return graph


@pytest.fixture
def last_of_four_coarse() -> torch.Tensor:
    return torch.tensor([False, False, False, True])


@pytest.fixture
def interior_heavy_measure_4() -> torch.Tensor:
    return torch.tensor([0.5, 0.5, 0.9, 0.0], dtype=torch.float64)


class TestHcrOperator:
    def test_matches_dense(
        self,
        dense_relaxation: DenseRelaxation,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        two_of_eight_coarse_mask: torch.Tensor,
        ones_vector_8: torch.Tensor,
    ) -> None:
        dense = poisson_1d_factory(8)
        sparse = dense.to_sparse_csr()

        expected = dense_hcr_operator(
            dense,
            two_of_eight_coarse_mask,
            dense_relaxation.prepare(dense),
            sweeps=3,
            start=ones_vector_8,
        )
        actual = hcr_operator(
            sparse,
            two_of_eight_coarse_mask,
            sparse_relaxation.prepare(sparse),
            sweeps=3,
            start=ones_vector_8,
        )
        torch.testing.assert_close(actual, expected)

    def test_zeros_coarse_entries(
        self,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        two_of_eight_coarse_mask: torch.Tensor,
        ones_vector_8: torch.Tensor,
        torch_dtype: torch.dtype,
    ) -> None:
        sparse = poisson_1d_factory(8).to_sparse_csr()
        result = hcr_operator(
            sparse,
            two_of_eight_coarse_mask,
            sparse_relaxation.prepare(sparse),
            sweeps=3,
            start=ones_vector_8,
        )
        assert torch.allclose(result[two_of_eight_coarse_mask], torch.zeros(2, dtype=torch_dtype))


class TestCrRate:
    def test_matches_dense(
        self,
        dense_relaxation: DenseRelaxation,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        dense = poisson_1d_factory(16)
        sparse = dense.to_sparse_csr()
        coarse_mask = torch.zeros(16, dtype=torch.bool)
        coarse_mask[::2] = True

        rho_expected, e_expected = dense_cr_rate(
            dense,
            coarse_mask,
            dense_relaxation.prepare(dense),
            sweeps=5,
            draw=seeded_draw_factory(0),
        )
        rho_actual, e_actual = cr_rate(
            sparse,
            coarse_mask,
            sparse_relaxation.prepare(sparse),
            sweeps=5,
            draw=seeded_draw_factory(0),
        )
        assert rho_actual == pytest.approx(rho_expected)
        torch.testing.assert_close(e_actual, e_expected)

    def test_bounded_in_zero_one(
        self,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        sparse = poisson_1d_factory(16).to_sparse_csr()
        coarse_mask = torch.zeros(16, dtype=torch.bool)
        coarse_mask[::2] = True

        rho, _ = cr_rate(
            sparse,
            coarse_mask,
            sparse_relaxation.prepare(sparse),
            sweeps=5,
            draw=seeded_draw_factory(0),
        )
        assert 0.0 <= rho < 1.0


@pytest.fixture(params=[0, 1, 2, 3])
def random_graph_case(
    request: pytest.FixtureRequest,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Seeded random ``(dense directional adjacency, candidates, measure, fine)`` on 60 nodes.

    The adjacency is deliberately not symmetric: ``_independent_set_of`` reads
    only row ``i``, so a directional graph exercises exactly that contract.
    """
    generator = torch.Generator().manual_seed(request.param)
    n = 60
    adjacency = torch.rand(n, n, generator=generator) < 0.08
    adjacency.fill_diagonal_(False)
    fine = torch.rand(n, generator=generator) < 0.9
    candidates = (torch.rand(n, generator=generator) < 0.8) & fine
    measure = torch.rand(n, generator=generator, dtype=torch.float64)
    return adjacency, candidates, measure, fine


class TestIndependentSetOf:
    def test_matches_dense_default_adjacency(
        self,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        five_true_candidates: torch.Tensor,
        descending_priority_5: torch.Tensor,
    ) -> None:
        dense = poisson_1d_factory(5)
        sparse = dense.to_sparse_csr()

        expected = dense_independent_set_of(
            five_true_candidates, dense, descending_priority_5, five_true_candidates
        )
        actual = _independent_set_of(
            five_true_candidates, sparse, descending_priority_5, five_true_candidates
        )
        assert actual.tolist() == expected.tolist()

    def test_matches_dense_with_guidance_graph(
        self,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        five_true_candidates: torch.Tensor,
        descending_priority_5: torch.Tensor,
        skip_one_guidance_graph_5: torch.Tensor,
    ) -> None:
        dense = poisson_1d_factory(5)
        sparse = dense.to_sparse_csr()
        sparse_guidance = skip_one_guidance_graph_5.to_sparse_csr()

        expected = dense_independent_set_of(
            five_true_candidates,
            dense,
            descending_priority_5,
            five_true_candidates,
            guidance_graph=skip_one_guidance_graph_5,
        )
        actual = _independent_set_of(
            five_true_candidates,
            sparse,
            descending_priority_5,
            five_true_candidates,
            guidance_graph=sparse_guidance,
        )
        assert actual.tolist() == expected.tolist()

    def test_matches_scan_reference_on_random_directional_graphs(
        self, random_graph_case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> None:
        adjacency, candidates, measure, fine = random_graph_case
        sparse_adjacency = adjacency.to_sparse_csr()
        matrix = sparse_adjacency.to(torch.float64)

        actual = _independent_set_of(
            candidates, matrix, measure, fine, guidance_graph=sparse_adjacency
        )
        dense = dense_independent_set_of(
            candidates, adjacency.to(torch.float64), measure, fine, guidance_graph=adjacency
        )

        expected = torch_independent_set(candidates, sparse_adjacency, measure, fine)
        assert torch.equal(actual, expected)
        assert torch.equal(dense, expected)

    def test_weights_fine_neighbours_over_the_measure(
        self,
        path_graph_5: torch.Tensor,
        five_true_candidates: torch.Tensor,
        end_heavy_measure_5: torch.Tensor,
    ) -> None:
        """[AD11] Sec. 4.2 / [BF10] step 3.1f: weight = fine neighbours + measure, not measure alone.

        Ordering by the measure alone picks the end node 0 first and yields ``{0, 2, 4}``; the
        neighbour count makes the interior nodes heavier and yields ``{1, 3}``.
        """
        sparse = path_graph_5.to_sparse_csr()

        actual = _independent_set_of(
            five_true_candidates, sparse, end_heavy_measure_5, five_true_candidates
        )
        dense = dense_independent_set_of(
            five_true_candidates, path_graph_5, end_heavy_measure_5, five_true_candidates
        )

        assert actual.tolist() == [False, True, False, True, False]
        assert torch.equal(dense, actual)

    def test_coarse_neighbours_do_not_count(
        self,
        path_graph_4: torch.Tensor,
        last_of_four_coarse: torch.Tensor,
        interior_heavy_measure_4: torch.Tensor,
    ) -> None:
        """[AD11] eq. 4.4 restricts the strength graph to ``F``: an edge to ``C`` adds no weight.

        Counting node 3 (already coarse) would make node 2 heaviest and yield ``{0, 2}``.
        """
        fine = ~last_of_four_coarse
        sparse = path_graph_4.to_sparse_csr()

        actual = _independent_set_of(fine, sparse, interior_heavy_measure_4, fine)
        dense = dense_independent_set_of(fine, path_graph_4, interior_heavy_measure_4, fine)

        assert actual.tolist() == [False, True, False, False]
        assert torch.equal(dense, actual)

    @pytest.mark.parametrize("shape", [(30, 30), (9, 9, 9)])
    def test_matches_pyamg_cr_helper(self, shape: tuple[int, ...]) -> None:
        """First CR stage (``C`` empty) on the matrix graph equals PyAMG's ``cr_helper``."""
        matrix = pyamg.gallery.poisson(shape, format="csr")
        n = matrix.shape[0]
        error = np.random.default_rng(0).random(n)
        measure = np.abs(error) / np.abs(error).max()
        threshold = 0.3
        splitting = np.zeros(n, dtype=np.intc)
        indices = np.concatenate([[n], np.arange(n)]).astype(np.intc)
        pyamg.amg_core.cr_helper(
            matrix.indptr,
            matrix.indices,
            np.ones(n),
            error.copy(),
            indices,
            splitting,
            np.zeros(n),
            threshold,
        )
        graph = torch.sparse_csr_tensor(
            torch.from_numpy(matrix.indptr.astype(np.int64)),
            torch.from_numpy(matrix.indices.astype(np.int64)),
            torch.ones(matrix.nnz, dtype=torch.bool),
            (n, n),
            check_invariants=False,
        )
        candidates = torch.from_numpy(measure > threshold)

        actual = _independent_set_of(
            candidates,
            graph.to(torch.float64),
            torch.from_numpy(measure),
            torch.ones(n, dtype=torch.bool),
            guidance_graph=graph,
        )

        assert torch.equal(actual, torch.from_numpy(splitting == 1))


class TestCompatibleRelaxationCoarsening:
    def test_matches_dense(
        self,
        dense_relaxation: DenseRelaxation,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        dense = poisson_1d_factory(16)
        sparse = dense.to_sparse_csr()

        expected = dense_compatible_relaxation_coarsening(
            dense, dense_relaxation, nu=5, delta=0.7, draw=seeded_draw_factory(1)
        )
        actual = compatible_relaxation_coarsening(
            sparse, sparse_relaxation, nu=5, delta=0.7, draw=seeded_draw_factory(1)
        )
        assert torch.equal(actual, expected)

    def test_matches_dense_on_symmetrically_scaled_matrix(
        self,
        dense_relaxation: DenseRelaxation,
        sparse_relaxation: GaussSeidelMemo,
        symmetrically_scaled_poisson_2d: torch.Tensor,
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        """``D A D`` keeps fine points ([BF10] eq. 3.3 rate) in both trees."""
        dense = symmetrically_scaled_poisson_2d

        expected = dense_compatible_relaxation_coarsening(
            dense, dense_relaxation, nu=5, delta=0.7, draw=seeded_draw_factory(1)
        )
        actual = compatible_relaxation_coarsening(
            dense.to_sparse_csr(), sparse_relaxation, nu=5, delta=0.7, draw=seeded_draw_factory(1)
        )

        assert torch.equal(actual, expected)
        assert 0 < actual.sum() < dense.shape[0]

    def test_restarts_every_stage_from_one_draw(
        self,
        dense_relaxation: DenseRelaxation,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        """[AD11] Algorithm 1 runs every CR pass "with constant u0": one draw per coarsening."""
        dense = poisson_1d_factory(16)
        draws: list[int] = []
        source = seeded_draw_factory(1)

        def counting(n: int) -> torch.Tensor:
            draws.append(n)
            return source(n)

        compatible_relaxation_coarsening(
            dense.to_sparse_csr(), sparse_relaxation, nu=5, delta=0.7, draw=counting
        )
        dense_compatible_relaxation_coarsening(
            dense, dense_relaxation, nu=5, delta=0.7, draw=counting
        )

        assert draws == [16, 16]

    def test_terminates_and_grows_c(
        self,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        sparse = poisson_1d_factory(16).to_sparse_csr()
        coarse_mask = compatible_relaxation_coarsening(
            sparse, sparse_relaxation, nu=5, delta=0.7, draw=seeded_draw_factory(1)
        )
        assert coarse_mask.dtype == torch.bool
        assert 0 < coarse_mask.sum() < 16

    def test_preserves_initial_coarse(
        self,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        two_of_eight_coarse_mask: torch.Tensor,
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        sparse = poisson_1d_factory(8).to_sparse_csr()
        coarse_mask = compatible_relaxation_coarsening(
            sparse,
            sparse_relaxation,
            nu=5,
            delta=0.7,
            initial_coarse=two_of_eight_coarse_mask,
            draw=seeded_draw_factory(2),
        )
        assert torch.all(coarse_mask[two_of_eight_coarse_mask])

    def test_raises_when_max_iterations_exhausted(
        self,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        sparse = poisson_1d_factory(16).to_sparse_csr()
        with pytest.raises(RuntimeError, match="did not converge"):
            compatible_relaxation_coarsening(
                sparse,
                sparse_relaxation,
                nu=5,
                delta=0.0,
                draw=seeded_draw_factory(1),
                max_iterations=1,
            )


class TestStageScopedGaussSeidelInCompatibleRelaxation:
    """CR sweeps are unmasked, so they run on the vendor solves and build no level schedule."""

    def test_no_schedule_built_across_the_whole_coarsening(
        self,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
        sparse_relaxation: GaussSeidelMemo,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        calls: list[int] = []
        original = triangular_kernel.level_schedule

        def counting(*args: Any, **kwargs: Any):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(triangular_kernel, "level_schedule", counting)
        sparse = poisson_1d_factory(16).to_sparse_csr()
        compatible_relaxation_coarsening(
            sparse, sparse_relaxation, nu=5, delta=0.7, draw=seeded_draw_factory(1)
        )
        assert calls == []
