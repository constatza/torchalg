"""Tests for ``torchalg.sparse.kernels.algebraic_distance.sparse_algebraic_distance``.

Dense-as-oracle, this project's standing rule: checked against
``preconditioners.implementations.amg._algebraic_distance.algebraic_distance``
on shared fixtures, including a deliberately non-symmetric matrix - ``r_ij
!= r_ji`` in general (the dense function's own documented directionality),
so a symmetric-only fixture would hide a row/column transpose bug.
"""

from __future__ import annotations

import pytest
import torch

from torchalg.preconditioners.implementations.amg._algebraic_distance import (
    algebraic_distance as dense_algebraic_distance,
)
from torchalg.sparse.kernels.algebraic_distance import sparse_algebraic_distance


@pytest.fixture
def asymmetric_matrix(torch_dtype: torch.dtype) -> torch.Tensor:
    """5x5 non-symmetric matrix, positive diagonal, with one bidirectional edge (0,1)/(1,0)."""
    dense = torch.tensor(
        [
            [4.0, 1.0, 0.0, 0.0, 0.0],
            [2.0, 5.0, 2.0, 0.0, 0.0],
            [1.0, 0.0, 6.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 4.0, 3.0],
            [2.0, 0.0, 0.0, 0.0, 5.0],
        ],
        dtype=torch_dtype,
    )
    assert not torch.equal(dense, dense.T)
    return dense


class TestSparseAlgebraicDistance:
    def test_matches_dense_on_asymmetric_matrix(self, asymmetric_matrix: torch.Tensor) -> None:
        torch.manual_seed(0)
        n = asymmetric_matrix.shape[0]
        test_vectors = torch.randn(n, 3, dtype=asymmetric_matrix.dtype)

        expected = dense_algebraic_distance(test_vectors, asymmetric_matrix, depth=1)
        actual = sparse_algebraic_distance(test_vectors, asymmetric_matrix.to_sparse_csr(), depth=1)
        torch.testing.assert_close(actual.to_dense(), expected)

    @pytest.mark.parametrize(
        ("fixture_name", "depth"),
        [("poisson_1d_dense", 1), ("poisson_1d_dense", 2), ("poisson_2d_dense", 1)],
    )
    def test_matches_dense_on_poisson(
        self, request: pytest.FixtureRequest, fixture_name: str, depth: int
    ) -> None:
        dense_matrix: torch.Tensor = request.getfixturevalue(fixture_name)
        torch.manual_seed(2)
        n = dense_matrix.shape[0]
        test_vectors = torch.randn(n, 3, dtype=dense_matrix.dtype)

        expected = dense_algebraic_distance(test_vectors, dense_matrix, depth=depth)
        actual = sparse_algebraic_distance(test_vectors, dense_matrix.to_sparse_csr(), depth=depth)
        torch.testing.assert_close(actual.to_dense(), expected)

    def test_rejects_non_csr_input(self, poisson_1d_dense: torch.Tensor) -> None:
        test_vectors = torch.randn(poisson_1d_dense.shape[0], 2, dtype=poisson_1d_dense.dtype)
        with pytest.raises(ValueError):
            sparse_algebraic_distance(test_vectors, poisson_1d_dense, depth=1)


def test_given_product_is_bitwise_equal_to_computing_it(
    poisson_2d_csr: torch.Tensor, poisson_2d_test_vectors: torch.Tensor
) -> None:
    """A caller's ``A @ V`` replaces the kernel's own: same op, same inputs, same bits."""
    product = poisson_2d_csr @ poisson_2d_test_vectors
    expected = sparse_algebraic_distance(poisson_2d_test_vectors, poisson_2d_csr, depth=2)
    actual = sparse_algebraic_distance(
        poisson_2d_test_vectors, poisson_2d_csr, depth=2, product=product
    )
    assert torch.equal(actual.values(), expected.values())
