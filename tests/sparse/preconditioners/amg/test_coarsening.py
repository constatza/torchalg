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

from torchalg.preconditioners.implementations.amg.coarsening import (
    AggregationCoarsening as DenseAggregationCoarsening,
)
from torchalg.preconditioners.implementations.amg.coarsening import (
    TargetDimensionCoarsening as DenseTargetDimensionCoarsening,
)
from torchalg.preconditioners.implementations.amg.transfer import DenseTransferOperator
from torchalg.sparse.preconditioners.amg.coarsening import (
    AggregationCoarsening,
    TargetDimensionCoarsening,
)
from torchalg.sparse.preconditioners.amg.transfer import SparseTransferOperator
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

    def test_returns_sparse_transfer_operator(self, poisson_1d_dense: torch.Tensor) -> None:
        """Building from sparse CSR ``A`` yields a ``SparseTransferOperator``."""
        _, transfer = AggregationCoarsening(theta=_THETA).build_transfer(
            poisson_1d_dense.to_sparse_csr()
        )
        assert isinstance(transfer, SparseTransferOperator)

    def test_dense_sibling_still_returns_dense_transfer_operator(
        self, poisson_1d_dense: torch.Tensor
    ) -> None:
        """The dense sibling class is unaffected by the sparse class existing."""
        _, transfer = DenseAggregationCoarsening(theta=_THETA).build_transfer(poisson_1d_dense)
        assert isinstance(transfer, DenseTransferOperator)

    def test_coarse_matrix_matches_dense_sibling(self, poisson_1d_dense: torch.Tensor) -> None:
        """The coarse operator is the same (within tolerance) whether built dense or sparse."""
        expected_coarse, _ = DenseAggregationCoarsening(theta=_THETA).build_transfer(
            poisson_1d_dense
        )
        actual_coarse, _ = AggregationCoarsening(theta=_THETA).build_transfer(
            poisson_1d_dense.to_sparse_csr()
        )
        assert actual_coarse.layout == torch.sparse_csr
        torch.testing.assert_close(actual_coarse.to_dense(), expected_coarse)

    def test_prolongate_matches_dense_sibling(self, poisson_1d_dense: torch.Tensor) -> None:
        """Prolongating the same coarse vector gives the same fine-grid vector either way."""
        coarse_matrix, dense_transfer = DenseAggregationCoarsening(theta=_THETA).build_transfer(
            poisson_1d_dense
        )
        _, sparse_transfer = AggregationCoarsening(theta=_THETA).build_transfer(
            poisson_1d_dense.to_sparse_csr()
        )
        n_coarse = coarse_matrix.shape[0]
        coarse_vector = torch.arange(n_coarse, dtype=poisson_1d_dense.dtype) + 1.0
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

    def test_returns_sparse_transfer_operator(self, poisson_1d_dense: torch.Tensor) -> None:
        """Building from sparse CSR ``A`` yields a ``SparseTransferOperator``."""
        coarsening = TargetDimensionCoarsening(
            target_coarse_dim=5, **_target_dimension_search_kwargs()
        )
        _, transfer = coarsening.build_transfer(poisson_1d_dense.to_sparse_csr())
        assert isinstance(transfer, SparseTransferOperator)

    def test_dense_sibling_still_returns_dense_transfer_operator(
        self, poisson_1d_dense: torch.Tensor
    ) -> None:
        """The dense sibling class is unaffected by the sparse class existing."""
        coarsening = DenseTargetDimensionCoarsening(
            target_coarse_dim=5, **_target_dimension_search_kwargs()
        )
        _, transfer = coarsening.build_transfer(poisson_1d_dense)
        assert isinstance(transfer, DenseTransferOperator)

    def test_realized_coarse_dim_matches_dense_sibling(
        self, poisson_1d_dense: torch.Tensor
    ) -> None:
        """Both siblings land on the same realized coarse dimension for the same target."""
        dense_coarsening = DenseTargetDimensionCoarsening(
            target_coarse_dim=5, **_target_dimension_search_kwargs()
        )
        sparse_coarsening = TargetDimensionCoarsening(
            target_coarse_dim=5, **_target_dimension_search_kwargs()
        )
        dense_coarsening.build_transfer(poisson_1d_dense)
        sparse_coarsening.build_transfer(poisson_1d_dense.to_sparse_csr())
        assert sparse_coarsening.realized_coarse_dim(
            poisson_1d_dense.to_sparse_csr()
        ) == dense_coarsening.realized_coarse_dim(poisson_1d_dense)

    def test_coarse_matrix_matches_dense_sibling(self, poisson_1d_dense: torch.Tensor) -> None:
        """The coarse operator is the same (within tolerance) whether built dense or sparse."""
        expected_coarse, _ = DenseTargetDimensionCoarsening(
            target_coarse_dim=5, **_target_dimension_search_kwargs()
        ).build_transfer(poisson_1d_dense)
        actual_coarse, _ = TargetDimensionCoarsening(
            target_coarse_dim=5, **_target_dimension_search_kwargs()
        ).build_transfer(poisson_1d_dense.to_sparse_csr())
        assert actual_coarse.layout == torch.sparse_csr
        torch.testing.assert_close(actual_coarse.to_dense(), expected_coarse)

    def test_prolongate_matches_dense_sibling(self, poisson_1d_dense: torch.Tensor) -> None:
        """Prolongating the same coarse vector gives the same fine-grid vector either way."""
        coarse_matrix, dense_transfer = DenseTargetDimensionCoarsening(
            target_coarse_dim=5, **_target_dimension_search_kwargs()
        ).build_transfer(poisson_1d_dense)
        _, sparse_transfer = TargetDimensionCoarsening(
            target_coarse_dim=5, **_target_dimension_search_kwargs()
        ).build_transfer(poisson_1d_dense.to_sparse_csr())
        n_coarse = coarse_matrix.shape[0]
        coarse_vector = torch.arange(n_coarse, dtype=poisson_1d_dense.dtype) + 1.0
        torch.testing.assert_close(
            sparse_transfer.prolongate(coarse_vector), dense_transfer.prolongate(coarse_vector)
        )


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
        ).build_hierarchy(poisson_1d_large_dense, _LEVELS)
        sparse = AggregationCoarsening(
            theta=_THETA, omega=_OMEGA, candidates=candidates, dofs_per_node=dofs_per_node
        ).build_hierarchy(poisson_1d_large_dense.to_sparse_csr(), _LEVELS)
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
        ).build_hierarchy(poisson_1d_large_dense, _LEVELS)
        sparse = AggregationCoarsening(
            theta=_THETA, omega=_OMEGA, tentative=tentative
        ).build_hierarchy(poisson_1d_large_dense.to_sparse_csr(), _LEVELS)
        for ours, expected in zip(sparse.levels, dense.levels, strict=True):
            torch.testing.assert_close(ours.matrix.to_dense(), expected.matrix)

    def test_no_strong_connection_raises_like_dense_sibling(
        self, isolated_diagonal: torch.Tensor, tentative: ScalarTentative
    ) -> None:
        """Every node isolated has no coarse space in either basis or tree."""
        with pytest.raises(ValueError, match="no strong connections"):
            DenseAggregationCoarsening(tentative=tentative).build_transfer(isolated_diagonal)
        with pytest.raises(ValueError, match="no strong connections"):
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
        hierarchy = coarsening.build_hierarchy(poisson_1d_large_csr, _LEVELS)
        torch.testing.assert_close(hierarchy.coarsest.matrix.to_dense(), second.to_dense())
