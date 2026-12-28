"""``torchalg.sparse.preconditioners.amg.coarsening.AggregationCoarsening`` tests.

Cross-checks the standalone sparse ``AggregationCoarsening`` against the
dense sibling (``torchalg.preconditioners.implementations.amg.coarsening
.AggregationCoarsening``) on the same matrix - same algorithm, two classes
now instead of one class's two branches; the sparse tree never imports the dense tree (enforced by
``tach.toml``). Replaces the deleted
``tests/solver/preconditioners/implementations/amg/test_sparse_coarsening.py``.
"""

from __future__ import annotations

from typing import TypedDict

import pytest
import torch

from torchalg.multigrid.depth import LevelCount
from torchalg.preconditioners.implementations.amg.coarsening import (
    AggregationCoarsening as DenseAggregationCoarsening,
)
from torchalg.preconditioners.implementations.amg.coarsening import (
    TargetDimensionCoarsening as DenseTargetDimensionCoarsening,
)
from torchalg.sparse.preconditioners.amg.coarsening import (
    AggregationCoarsening,
    TargetDimensionCoarsening,
)
from torchalg.utils.tentative import NearNullSpace, ScalarTentative

_THETA = 0.25
_OMEGA = 0.67
"""Fixed prolongation damping, so both trees smooth with the same factor."""
_LEVELS = 3


class _TargetDimensionSearchKwargs(TypedDict):
    """Keyword parameters shared by dense and sparse theta-search tests."""

    theta_min: float
    theta_max: float
    step: float
    omega: float


def _target_dimension_search_kwargs() -> _TargetDimensionSearchKwargs:
    """Return the validated adaptive-theta parameters shared by both siblings."""
    return {"theta_min": 0.01, "theta_max": 0.5, "step": 0.01, "omega": 0.67}


class TestAggregationCoarseningSparseMatchesDense:
    """Sparse ``AggregationCoarsening`` agrees with the dense sibling."""

    def test_coarse_matrix_and_prolongation_match_dense_sibling(
        self, poisson_1d_dense: torch.Tensor
    ) -> None:
        """Coarse operator and prolongation of the same coarse vector agree with dense."""
        expected_coarse, dense_transfer = DenseAggregationCoarsening(theta=_THETA).build_transfer(
            poisson_1d_dense
        )
        actual_coarse, sparse_transfer = AggregationCoarsening(theta=_THETA).build_transfer(
            poisson_1d_dense.to_sparse_csr()
        )
        assert actual_coarse.layout == torch.sparse_csr
        torch.testing.assert_close(actual_coarse.to_dense(), expected_coarse)
        coarse_vector = torch.arange(expected_coarse.shape[0], dtype=poisson_1d_dense.dtype) + 1.0
        torch.testing.assert_close(
            sparse_transfer.prolongate(coarse_vector), dense_transfer.prolongate(coarse_vector)
        )


class TestTargetDimensionCoarseningSparseMatchesDense:
    """Sparse `TargetDimensionCoarsening` agrees with the dense sibling.

    ``_target_dimension_search_kwargs`` reuses the ``theta_min=0.01, theta_max=0.5,
    step=0.01, omega=0.67`` parameters already validated by
    `tests/solver/preconditioners/implementations/test_amg.py
    ::TestTargetDimensionCoarsening` against `poisson_1d`, rather than
    inventing new, unvalidated ones.
    """

    def test_coarse_matrix_prolongation_and_dimension_match_dense_sibling(
        self, poisson_1d_dense: torch.Tensor
    ) -> None:
        """Coarse operator, prolongation and realized dimension agree with the dense sibling."""
        dense_coarsening = DenseTargetDimensionCoarsening(
            target_coarse_dim=5, **_target_dimension_search_kwargs()
        )
        sparse_coarsening = TargetDimensionCoarsening(
            target_coarse_dim=5, **_target_dimension_search_kwargs()
        )
        sparse_matrix = poisson_1d_dense.to_sparse_csr()
        expected_coarse, dense_transfer = dense_coarsening.build_transfer(poisson_1d_dense)
        actual_coarse, sparse_transfer = sparse_coarsening.build_transfer(sparse_matrix)

        assert actual_coarse.layout == torch.sparse_csr
        torch.testing.assert_close(actual_coarse.to_dense(), expected_coarse)
        coarse_vector = torch.arange(expected_coarse.shape[0], dtype=poisson_1d_dense.dtype) + 1.0
        torch.testing.assert_close(
            sparse_transfer.prolongate(coarse_vector), dense_transfer.prolongate(coarse_vector)
        )
        assert sparse_coarsening.realized_coarse_dim(
            sparse_matrix
        ) == dense_coarsening.realized_coarse_dim(poisson_1d_dense)


class TestCandidateHierarchySparseMatchesDense:
    """Candidate improvement and multi-candidate hierarchies agree across the two trees."""

    @pytest.mark.parametrize("dofs_per_node", [1, 2])
    def test_hierarchy_matches_dense_sibling(
        self,
        poisson_1d_large_dense: torch.Tensor,
        poisson_1d_large_candidates: torch.Tensor,
        dofs_per_node: int,
    ) -> None:
        """Every level matrix and prolongator equals the dense sibling's, three levels deep."""
        candidates = poisson_1d_large_candidates if dofs_per_node > 1 else None
        dense = DenseAggregationCoarsening(
            theta=_THETA, omega=_OMEGA, candidates=candidates, dofs_per_node=dofs_per_node
        ).build_hierarchy(poisson_1d_large_dense, LevelCount(_LEVELS))
        sparse = AggregationCoarsening(
            theta=_THETA, omega=_OMEGA, candidates=candidates, dofs_per_node=dofs_per_node
        ).build_hierarchy(poisson_1d_large_dense.to_sparse_csr(), LevelCount(_LEVELS))
        assert len(sparse.levels) == len(dense.levels) == _LEVELS
        for ours, expected in zip(sparse.levels, dense.levels, strict=True):
            torch.testing.assert_close(ours.matrix.to_dense(), expected.matrix)
        for ours, expected, coarse in zip(sparse.fine, dense.fine, dense.levels[1:], strict=True):
            basis = torch.eye(coarse.matrix.shape[0], dtype=poisson_1d_large_dense.dtype)
            torch.testing.assert_close(
                ours.transfer.prolongate(basis), expected.transfer.prolongate(basis)
            )

    def test_scalar_tentative_hierarchy_matches_dense_sibling(
        self, poisson_1d_large_dense: torch.Tensor, tentative: ScalarTentative
    ) -> None:
        """Each scalar tentative basis builds the dense sibling's levels, three deep."""
        dense = DenseAggregationCoarsening(
            theta=_THETA, omega=_OMEGA, tentative=tentative
        ).build_hierarchy(poisson_1d_large_dense, LevelCount(_LEVELS))
        sparse = AggregationCoarsening(
            theta=_THETA, omega=_OMEGA, tentative=tentative
        ).build_hierarchy(poisson_1d_large_dense.to_sparse_csr(), LevelCount(_LEVELS))
        for ours, expected in zip(sparse.levels, dense.levels, strict=True):
            torch.testing.assert_close(ours.matrix.to_dense(), expected.matrix)

    def test_no_strong_connection_raises_like_dense_sibling(
        self, isolated_diagonal: torch.Tensor, tentative: ScalarTentative
    ) -> None:
        """Every node isolated has no coarse space in either basis or tree."""
        with pytest.raises(ValueError):
            DenseAggregationCoarsening(tentative=tentative).build_transfer(isolated_diagonal)
        with pytest.raises(ValueError):
            AggregationCoarsening(tentative=tentative).build_transfer(
                isolated_diagonal.to_sparse_csr()
            )

    def test_hierarchy_threads_coarse_candidates(
        self, poisson_1d_large_csr: torch.Tensor, poisson_1d_large_candidates: torch.Tensor
    ) -> None:
        """The second coarse level is built from the first level's coarse candidates."""
        coarsening = AggregationCoarsening(
            theta=_THETA,
            omega=_OMEGA,
            candidates=poisson_1d_large_candidates,
            dofs_per_node=2,
            improve_candidates=0,
        )
        first, _, coarse_candidates = coarsening.build_level(
            poisson_1d_large_csr, NearNullSpace(poisson_1d_large_candidates, 2)
        )
        second, _, _ = coarsening.build_level(first, coarse_candidates)
        hierarchy = coarsening.build_hierarchy(poisson_1d_large_csr, LevelCount(_LEVELS))
        torch.testing.assert_close(hierarchy.coarsest.matrix.to_dense(), second.to_dense())
