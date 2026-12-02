"""Tests for ``torchalg.sparse.preconditioners.amg.bootstrap.BAMGCoarsening``.

Dense-as-oracle, this project's standing rule: the sparse sibling is
checked against the dense ``BAMGCoarsening`` given the same matrix (one
dense, one its sparse CSR twin), the same seeded test vectors, the same
seeded CR draw, and the sparse ``GaussSeidelMemo`` relaxation in place of a
dense ``solve_triangular`` Gauss-Seidel oracle (``tests/sparse/conftest.py``) - full "two classes, same result"
parity at the whole-algorithm level, matching
``tests/sparse/preconditioners/amg/test_coarsening.py``'s existing pattern
for ``AggregationCoarsening``.
"""

from __future__ import annotations

from collections.abc import Callable
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tests.support.dispatch_counter import DispatchCounter
from torchalg import pcg
from torchalg.preconditioners.implementations.amg.bootstrap import (
    BAMGCoarsening as DenseBAMGCoarsening,
)
from torchalg.sparse.kernels import depth_neighborhood as depth_neighborhood_module
from torchalg.sparse.kernels.algebraic_distance import sparse_algebraic_distance
from torchalg.sparse.preconditioners.amg.bootstrap import BAMGCoarsening
from torchalg.sparse.preconditioners.amg.smoothers import GaussSeidelMemo
from torchalg.utils.test_vector_weights import test_vector_weights as compute_test_vector_weights

if TYPE_CHECKING:
    from tests.sparse.conftest import DenseRelaxation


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


class TestBAMGCoarseningBuildTransfer:
    """``caliber`` is deliberately kept below the test-vector count ``k`` in every
    case below (``caliber=4 < k=6``) - see the sparse ``BAMGCoarsening`` module
    docstring's "Known numerical sensitivity" note: once ``caliber >= k``, the
    LS fit becomes exact (zero residual) after the first ``k`` points, so
    ``select_interpolatory_set``'s choice of any further point is decided by
    pure floating-point noise (residuals at the ~1e-30 level, confirmed by
    direct measurement) - dense and sparse (or even dense-vs-dense on
    different hardware) can legitimately pick a different, equally-valid
    point there, which is not a correctness bug but does break bit-level
    parity. Confirmed empirically: 8 random seeds with ``caliber=4 >= k=3``
    all diverged (by up to ~1.5 in ``A_coarse`` after the Galerkin product
    amplifies several per-row tie-flips); the same 8 seeds with
    ``caliber=3 < k=6`` all matched to ~1e-14."""

    def test_matches_dense_on_poisson_1d(
        self,
        dense_relaxation: DenseRelaxation,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_large_dense: torch.Tensor,
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        torch.manual_seed(0)
        n = poisson_1d_large_dense.shape[0]
        test_vectors = torch.randn(n, 6, dtype=poisson_1d_large_dense.dtype)
        sparse_matrix = poisson_1d_large_dense.to_sparse_csr()

        dense_coarsening = DenseBAMGCoarsening(
            test_vectors.clone(),
            dense_relaxation,
            nu=3,
            delta=0.7,
            caliber=4,
            draw=seeded_draw_factory(1),
        )
        sparse_coarsening = BAMGCoarsening(
            test_vectors.clone(),
            sparse_relaxation,
            nu=3,
            delta=0.7,
            caliber=4,
            draw=seeded_draw_factory(1),
        )

        dense_coarse, dense_transfer = dense_coarsening.build_transfer(poisson_1d_large_dense)
        sparse_coarse, sparse_transfer = sparse_coarsening.build_transfer(sparse_matrix)

        torch.testing.assert_close(sparse_coarse.to_dense(), dense_coarse)
        torch.testing.assert_close(
            sparse_coarsening.last_prolongation.to_dense(), dense_coarsening.last_prolongation
        )

        coarse_vector = torch.randn(dense_coarse.shape[0], dtype=poisson_1d_large_dense.dtype)
        torch.testing.assert_close(
            sparse_transfer.prolongate(coarse_vector), dense_transfer.prolongate(coarse_vector)
        )
        fine_vector = torch.randn(n, dtype=poisson_1d_large_dense.dtype)
        torch.testing.assert_close(
            sparse_transfer.restrict(fine_vector), dense_transfer.restrict(fine_vector)
        )

    def test_default_parameter_level_matches_dense_values(
        self,
        dense_relaxation: DenseRelaxation,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_large_dense: torch.Tensor,
        bamg_default_test_vectors: torch.Tensor,
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        """Default benchmark-level BAMG setup preserves dense coarse and P values."""
        dense_coarsening = DenseBAMGCoarsening(
            bamg_default_test_vectors.clone(),
            dense_relaxation,
            draw=seeded_draw_factory(0),
        )
        sparse_coarsening = BAMGCoarsening(
            bamg_default_test_vectors.clone(),
            sparse_relaxation,
            draw=seeded_draw_factory(0),
        )

        dense_coarse, _ = dense_coarsening.build_transfer(poisson_1d_large_dense)
        sparse_coarse, _ = sparse_coarsening.build_transfer(poisson_1d_large_dense.to_sparse_csr())

        torch.testing.assert_close(sparse_coarse.to_dense(), dense_coarse)
        torch.testing.assert_close(
            sparse_coarsening.last_prolongation.to_dense(), dense_coarsening.last_prolongation
        )

    def test_matches_dense_across_two_levels(
        self,
        dense_relaxation: DenseRelaxation,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_large_dense: torch.Tensor,
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        """Second ``build_transfer`` call (composite T_l != I) still matches dense."""
        torch.manual_seed(2)
        n = poisson_1d_large_dense.shape[0]
        test_vectors = torch.randn(n, 6, dtype=poisson_1d_large_dense.dtype)
        sparse_matrix = poisson_1d_large_dense.to_sparse_csr()

        dense_coarsening = DenseBAMGCoarsening(
            test_vectors.clone(),
            dense_relaxation,
            nu=3,
            delta=0.7,
            caliber=4,
            draw=seeded_draw_factory(3),
        )
        sparse_coarsening = BAMGCoarsening(
            test_vectors.clone(),
            sparse_relaxation,
            nu=3,
            delta=0.7,
            caliber=4,
            draw=seeded_draw_factory(3),
        )

        dense_level1, _ = dense_coarsening.build_transfer(poisson_1d_large_dense)
        sparse_level1, _ = sparse_coarsening.build_transfer(sparse_matrix)
        torch.testing.assert_close(sparse_level1.to_dense(), dense_level1)

        dense_level2, _ = dense_coarsening.build_transfer(dense_level1)
        sparse_level2, _ = sparse_coarsening.build_transfer(sparse_level1)
        torch.testing.assert_close(sparse_level2.to_dense(), dense_level2)

    def test_matches_dense_at_larger_scale(
        self,
        dense_relaxation: DenseRelaxation,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_xlarge_dense: torch.Tensor,
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        """A 300-dof system to exercise the vectorized padded-candidate gathering.

        ``poisson_1d_large_dense`` (64 dofs) is small enough that every
        fine row's coarse-neighbor candidate set tends to land at the same
        size; at 300 dofs, fine rows plausibly see several distinct
        candidate-set sizes (including the all-coarse-points fallback for
        rows whose LS-ring neighborhood has no coarse neighbor yet) - this
        is exactly the padding/masking edge case the vectorized gather in
        ``BAMGCoarsening._prolongation`` could get subtly wrong without
        tripping the smaller fixtures above.
        """
        torch.manual_seed(6)
        n = poisson_1d_xlarge_dense.shape[0]
        test_vectors = torch.randn(n, 6, dtype=poisson_1d_xlarge_dense.dtype)
        sparse_matrix = poisson_1d_xlarge_dense.to_sparse_csr()

        dense_coarsening = DenseBAMGCoarsening(
            test_vectors.clone(),
            dense_relaxation,
            nu=3,
            delta=0.7,
            caliber=4,
            draw=seeded_draw_factory(7),
        )
        sparse_coarsening = BAMGCoarsening(
            test_vectors.clone(),
            sparse_relaxation,
            nu=3,
            delta=0.7,
            caliber=4,
            draw=seeded_draw_factory(7),
        )

        dense_coarse, dense_transfer = dense_coarsening.build_transfer(poisson_1d_xlarge_dense)
        sparse_coarse, sparse_transfer = sparse_coarsening.build_transfer(sparse_matrix)

        torch.testing.assert_close(sparse_coarse.to_dense(), dense_coarse)
        torch.testing.assert_close(
            sparse_coarsening.last_prolongation.to_dense(), dense_coarsening.last_prolongation
        )

        coarse_vector = torch.randn(dense_coarse.shape[0], dtype=poisson_1d_xlarge_dense.dtype)
        torch.testing.assert_close(
            sparse_transfer.prolongate(coarse_vector), dense_transfer.prolongate(coarse_vector)
        )
        fine_vector = torch.randn(n, dtype=poisson_1d_xlarge_dense.dtype)
        torch.testing.assert_close(
            sparse_transfer.restrict(fine_vector), dense_transfer.restrict(fine_vector)
        )

    def test_test_vectors_for_and_set_test_vectors(
        self, poisson_1d_csr: torch.Tensor, sparse_relaxation: GaussSeidelMemo
    ) -> None:
        torch.manual_seed(4)
        n = poisson_1d_csr.shape[0]
        test_vectors = torch.randn(n, 2, dtype=poisson_1d_csr.values().dtype)
        coarsening = BAMGCoarsening(test_vectors, sparse_relaxation, draw=lambda m: torch.rand(m))
        assert torch.equal(coarsening.test_vectors_for(poisson_1d_csr), test_vectors)

        new_vectors = torch.randn(n, 2, dtype=poisson_1d_csr.values().dtype)
        coarsening.set_test_vectors(poisson_1d_csr, new_vectors)
        assert torch.equal(coarsening.test_vectors_for(poisson_1d_csr), new_vectors)

    def test_last_prolongation_raises_before_build_transfer(
        self, poisson_1d_csr: torch.Tensor, sparse_relaxation: GaussSeidelMemo
    ) -> None:
        n = poisson_1d_csr.shape[0]
        coarsening = BAMGCoarsening(
            torch.randn(n, 2, dtype=poisson_1d_csr.values().dtype),
            sparse_relaxation,
            draw=lambda m: torch.rand(m),
        )
        with pytest.raises(RuntimeError, match="build_transfer has not been called"):
            _ = coarsening.last_prolongation


class TestBootstrapAMGPreconditioner:
    """``BootstrapAMGPreconditioner``, dense-as-oracle end to end.

    ``caliber`` stays below the test-vector count ``k`` throughout - see
    ``BAMGCoarsening``'s "Known numerical sensitivity" module docstring note
    (``caliber >= k`` makes the greedy LS candidate choice a floating-point
    near-tie, breaking dense-vs-sparse bit-parity without being a
    correctness bug).
    """

    def test_matches_dense_hierarchy_and_apply(
        self,
        poisson_1d_large_dense: torch.Tensor,
    ) -> None:
        from torchalg.preconditioners.implementations.amg.bootstrap import (
            BootstrapAMGPreconditioner as DenseBootstrapAMGPreconditioner,
        )
        from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner

        sparse_matrix = poisson_1d_large_dense.to_sparse_csr()

        dense_precond = DenseBootstrapAMGPreconditioner(
            k_r=6,
            eta=2,
            n_bootstrap_cycles=1,
            nu=3,
            delta=0.7,
            caliber=3,
            max_levels=3,
            max_coarse=4,
            seed=5,
        )
        dense_precond.setup(poisson_1d_large_dense)
        sparse_precond = BootstrapAMGPreconditioner(
            k_r=6,
            eta=2,
            n_bootstrap_cycles=1,
            nu=3,
            delta=0.7,
            caliber=3,
            max_levels=3,
            max_coarse=4,
            seed=5,
        )
        sparse_precond.setup(sparse_matrix)

        assert len(sparse_precond.result.matrices) == len(dense_precond.result.matrices)
        for sparse_level, dense_level in zip(
            sparse_precond.result.matrices, dense_precond.result.matrices, strict=True
        ):
            torch.testing.assert_close(sparse_level.to_dense(), dense_level)
        for sparse_p, dense_p in zip(
            sparse_precond.result.prolongations, dense_precond.result.prolongations, strict=True
        ):
            torch.testing.assert_close(sparse_p.to_dense(), dense_p)

        torch.manual_seed(0)
        residual = torch.randn(poisson_1d_large_dense.shape[0], dtype=poisson_1d_large_dense.dtype)
        torch.testing.assert_close(
            sparse_precond.apply(residual), dense_precond.apply(residual), atol=1e-8, rtol=1e-6
        )

    def test_pcg_matches_dense(
        self,
        poisson_1d_large_dense: torch.Tensor,
        poisson_1d_large_rhs: torch.Tensor,
    ) -> None:
        """The full Bootstrap-AMG-preconditioned PCG solve matches its dense sibling."""
        from torchalg.preconditioners.implementations.amg.bootstrap import (
            BootstrapAMGPreconditioner as DenseBootstrapAMGPreconditioner,
        )
        from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner

        dense_preconditioner = DenseBootstrapAMGPreconditioner(
            k_r=6,
            eta=2,
            n_bootstrap_cycles=1,
            nu=3,
            delta=0.7,
            caliber=3,
            max_levels=3,
            max_coarse=4,
            seed=5,
        )
        dense_preconditioner.setup(poisson_1d_large_dense)
        sparse_preconditioner = BootstrapAMGPreconditioner(
            k_r=6,
            eta=2,
            n_bootstrap_cycles=1,
            nu=3,
            delta=0.7,
            caliber=3,
            max_levels=3,
            max_coarse=4,
            seed=5,
        )
        sparse_preconditioner.setup(poisson_1d_large_dense.to_sparse_csr())

        dense_solution, dense_info = pcg(
            poisson_1d_large_dense,
            poisson_1d_large_rhs,
            preconditioner=dense_preconditioner,
            rtol=1e-8,
            maxiter=100,
        )
        sparse_solution, sparse_info = pcg(
            poisson_1d_large_dense.to_sparse_csr(),
            poisson_1d_large_rhs,
            preconditioner=sparse_preconditioner,
            rtol=1e-8,
            maxiter=100,
        )

        assert dense_info.converged and sparse_info.converged
        torch.testing.assert_close(sparse_solution, dense_solution, rtol=1e-5, atol=1e-6)

    def test_symmetrically_scaled_matrix_matches_dense(
        self, symmetrically_scaled_poisson_2d: torch.Tensor
    ) -> None:
        """``D A D`` coarsens to the dense hierarchy, and PCG converges with it."""
        from torchalg.preconditioners.implementations.amg.bootstrap import (
            BootstrapAMGPreconditioner as DenseBootstrapAMGPreconditioner,
        )
        from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner

        sparse_matrix = symmetrically_scaled_poisson_2d.to_sparse_csr()
        dense_preconditioner = DenseBootstrapAMGPreconditioner(seed=5)
        dense_preconditioner.setup(symmetrically_scaled_poisson_2d)
        sparse_preconditioner = BootstrapAMGPreconditioner(seed=5)
        sparse_preconditioner.setup(sparse_matrix)
        rhs = torch.ones(sparse_matrix.shape[0], dtype=sparse_matrix.dtype)

        _, info = pcg(
            sparse_matrix, rhs, preconditioner=sparse_preconditioner, rtol=1e-8, maxiter=200
        )

        dense_sizes = [m.shape[0] for m in dense_preconditioner.result.matrices]
        sparse_sizes = [m.shape[0] for m in sparse_preconditioner.result.matrices]
        assert len(sparse_sizes) > 1
        assert sparse_sizes == dense_sizes
        assert info.converged

    def test_defaults_follow_status14(self) -> None:
        """Gauss-Seidel V(1,1) solve ([STATUS14] Table 6) after a V^1 setup (Sec. 4, m = 1)."""
        from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner
        from torchalg.sparse.preconditioners.amg.smoothers import GaussSeidelSmoother

        preconditioner = BootstrapAMGPreconditioner()

        assert isinstance(
            preconditioner._cycle._smoother,  # ty: ignore[unresolved-attribute]
            GaussSeidelSmoother,
        )
        assert preconditioner._new_bootstrap_setup().n_bootstrap_cycles == 1

    def test_raises_on_single_level(self, poisson_1d_csr: torch.Tensor) -> None:
        from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner

        preconditioner = BootstrapAMGPreconditioner(max_coarse=poisson_1d_csr.shape[0])
        with pytest.raises(ValueError, match="single level"):
            preconditioner.setup(poisson_1d_csr)


class TestBootstrapNeighborhoodReuse:
    """The finest matrix's LS-ring neighborhood depends on ``A`` alone, so one setup
    run (initial build plus every improvement build) evaluates it once on the torch
    candidate path (devices without a native ``LS_CANDIDATES_BY_DEVICE`` entry)."""

    def test_finest_ls_ring_neighborhood_built_once_per_setup(
        self,
        poisson_1d_large_csr: torch.Tensor,
        torch_ls_candidates: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import torchalg.sparse.preconditioners.amg.bootstrap as module

        real = module.sparse_depth_neighborhood
        calls: list[tuple[torch.Tensor, int]] = []

        def counting(matrix: torch.Tensor, depth: int) -> torch.Tensor:
            calls.append((matrix, depth))
            return real(matrix, depth)

        monkeypatch.setattr(module, "sparse_depth_neighborhood", counting)
        module.BootstrapAMGPreconditioner(
            k_r=6,
            eta=2,
            n_bootstrap_cycles=2,
            nu=3,
            delta=0.7,
            caliber=3,
            max_levels=3,
            max_coarse=4,
            seed=5,
        ).setup(poisson_1d_large_csr)

        finest_builds = [d for m, d in calls if m is poisson_1d_large_csr]
        assert finest_builds == [3]


@pytest.fixture
def torch_ls_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every device takes the torch LS-candidate path (filter of the memoized neighborhood)."""
    monkeypatch.setattr(depth_neighborhood_module, "LS_CANDIDATES_BY_DEVICE", MappingProxyType({}))


def test_native_ls_candidates_build_the_torch_path_prolongation(
    poisson_1d_large_csr: torch.Tensor,
    bamg_default_test_vectors: torch.Tensor,
    seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def prolongation() -> torch.Tensor:
        coarsening = BAMGCoarsening(
            bamg_default_test_vectors.clone(), GaussSeidelMemo(), draw=seeded_draw_factory(0)
        )
        coarsening.build_transfer(poisson_1d_large_csr)
        return coarsening.last_prolongation

    native = prolongation()
    monkeypatch.setattr(depth_neighborhood_module, "LS_CANDIDATES_BY_DEVICE", MappingProxyType({}))
    reference = prolongation()

    assert torch.equal(native.crow_indices(), reference.crow_indices())
    assert torch.equal(native.col_indices(), reference.col_indices())
    assert torch.equal(native.values(), reference.values())


_ZEROED_ROW_STRIDE = 5
"""Every fifth test-vector row is zero; a zero target row accepts no candidate, so those
fine rows take the empty-interpolatory-set fallback."""


@pytest.fixture
def zeroed_row_test_vectors(bamg_default_test_vectors: torch.Tensor) -> torch.Tensor:
    vectors = bamg_default_test_vectors.clone()
    vectors[::_ZEROED_ROW_STRIDE] = 0.0
    return vectors


@pytest.fixture
def strongest_candidate_problem(
    torch_dtype: torch.dtype, test_seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A distance matrix with an empty row and ties, and prefix-masked candidate rows.

    Returns:
        ``(distance_dense, padded_candidates, candidate_mask, targets)``.
    """
    generator = torch.Generator().manual_seed(test_seed)
    distance = torch.rand(8, 8, generator=generator, dtype=torch_dtype)
    distance[distance < 0.4] = 0.0
    distance[2] = 0.0  # no stored entry: the first candidate wins
    distance[5, 1] = distance[5, 6] = 2.0  # tie: the earlier slot wins
    padded = torch.tensor([[1, 3, 6, 0], [0, 4, 0, 0], [7, 2, 5, 0], [6, 1, 0, 0]])
    mask = torch.tensor(
        [[True, True, True, False], [True, True, False, False], [True, True, True, False]]
        + [[True, True, False, False]]
    )
    targets = torch.tensor([0, 3, 2, 5])
    return distance, padded, mask, targets


class TestEmptySelectionFallback:
    """Rows whose greedy selection accepts no candidate take the strongest one ([AD11] eq. 4.3)."""

    def test_batched_strongest_candidates_match_dense_rows(
        self,
        strongest_candidate_problem: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        distance, padded, mask, targets = strongest_candidate_problem
        expected = torch.cat(
            [
                DenseBAMGCoarsening._strongest_candidate(padded[row][mask[row]], distance[target])
                for row, target in enumerate(targets.tolist())
            ]
        )
        actual = BAMGCoarsening._strongest_candidates_sparse(
            padded, mask, targets, distance.to_sparse_csr()
        )
        torch.testing.assert_close(actual, expected)

    def test_prolongation_matches_dense(
        self,
        dense_relaxation: DenseRelaxation,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_large_dense: torch.Tensor,
        zeroed_row_test_vectors: torch.Tensor,
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        dense = DenseBAMGCoarsening(
            zeroed_row_test_vectors.clone(),
            dense_relaxation,
            use_lsr=False,
            draw=seeded_draw_factory(0),
        )
        sparse = BAMGCoarsening(
            zeroed_row_test_vectors.clone(),
            sparse_relaxation,
            use_lsr=False,
            draw=seeded_draw_factory(0),
        )
        dense.build_transfer(poisson_1d_large_dense)
        sparse.build_transfer(poisson_1d_large_dense.to_sparse_csr())
        torch.testing.assert_close(sparse.last_prolongation.to_dense(), dense.last_prolongation)

    def test_fallback_reads_the_host_independently_of_its_row_count(
        self,
        sparse_relaxation: GaussSeidelMemo,
        poisson_1d_large_csr: torch.Tensor,
        zeroed_row_test_vectors: torch.Tensor,
        seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    ) -> None:
        """The counted reads are the candidate-block width and the trust test of each of the
        two row fits (the fallback rows' ``nonzero`` is one more, uncounted): never one per
        fallback row."""
        coarsening = BAMGCoarsening(
            zeroed_row_test_vectors,
            sparse_relaxation,
            use_lsr=False,
            draw=seeded_draw_factory(0),
        )
        distance = sparse_algebraic_distance(zeroed_row_test_vectors, poisson_1d_large_csr)
        coarse_mask = coarsening._coarse_mask(poisson_1d_large_csr, distance)
        weights = compute_test_vector_weights(zeroed_row_test_vectors, poisson_1d_large_csr)
        counter = DispatchCounter()
        with torch.inference_mode(), counter:  # inference mode keeps `item` undecomposed
            coarsening._prolongation(
                poisson_1d_large_csr, zeroed_row_test_vectors, coarse_mask, distance, weights
            )
        assert counter.syncs == 3


def test_build_transfer_computes_test_vector_weights_once_per_level(
    sparse_relaxation: GaussSeidelMemo,
    poisson_1d_large_csr: torch.Tensor,
    bamg_default_test_vectors: torch.Tensor,
    seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The algebraic distance and the LS fit share one weight vector per level."""
    import torchalg.sparse.kernels.algebraic_distance as distance_module
    import torchalg.sparse.preconditioners.amg.bootstrap as bootstrap_module

    real = bootstrap_module.test_vector_weights
    calls: list[torch.Tensor] = []

    def counting(*args: torch.Tensor, **kwargs: torch.Tensor | None) -> torch.Tensor:
        calls.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(bootstrap_module, "test_vector_weights", counting)
    monkeypatch.setattr(distance_module, "test_vector_weights", counting)
    BAMGCoarsening(
        bamg_default_test_vectors, sparse_relaxation, draw=seeded_draw_factory(0)
    ).build_transfer(poisson_1d_large_csr)

    assert len(calls) == 1


class _LevelProductCounter(TorchDispatchMode):
    """Counts sparse-dense products whose dense operand is one given tensor's storage."""

    def __init__(self, vectors: torch.Tensor) -> None:
        super().__init__()
        self._pointer = vectors.data_ptr()
        self.count = 0

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func in (torch.ops.aten.mm.default, torch.ops.aten.matmul.default):
            left, right = args[0], args[1]
            if left.layout == torch.sparse_csr and right.layout == torch.strided:
                self.count += right.data_ptr() == self._pointer
        return func(*args, **(kwargs or {}))


def test_build_transfer_computes_the_level_product_once(
    sparse_relaxation: GaussSeidelMemo,
    poisson_1d_large_csr: torch.Tensor,
    bamg_default_test_vectors: torch.Tensor,
    seeded_draw_factory: Callable[[int], Callable[[int], torch.Tensor]],
) -> None:
    """The weights, the distance's LSR correction and the LS fit share one ``A @ V``."""
    coarsening = BAMGCoarsening(
        bamg_default_test_vectors, sparse_relaxation, draw=seeded_draw_factory(0)
    )
    counter = _LevelProductCounter(bamg_default_test_vectors)
    with torch.inference_mode(), counter:
        coarsening.build_transfer(poisson_1d_large_csr)

    assert counter.count == 1
