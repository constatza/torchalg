"""Tests for IC(0)'s sparsity mask (the non-filling guarantee).

Checks ``ic0_sparsity_mask`` directly rather than running a full
``IC0Preconditioner``/``dense_ic0`` factorization: the mask is what decides
IC(0)'s sparsity pattern (``lower_triangle & (matrix.abs() > 0)``),
computed before any elimination happens. Testing it directly is O(n^2) with
no loop, and is independent of numerical convergence or breakdown - a
question about pattern shouldn't require running (and surviving) the O(n^3)
elimination to answer.

Verifies that:
- IC(0)'s sparsity mask preserves the original sparsity pattern exactly.
- Normalized matrices maintain the same sparsity properties.
"""

from __future__ import annotations

import pytest
import torch

from torchalg.preconditioners.implementations._masked_factorization import ic0_sparsity_mask


def _nnz(matrix: torch.Tensor) -> int:
    """Count non-zero (or true) entries in a dense tensor."""
    return int(
        (matrix != 0).sum().item()
        if matrix.dtype == torch.bool
        else (matrix.abs() > 0).sum().item()
    )


def _equilibrate_matrix(matrix: torch.Tensor) -> torch.Tensor:
    """Apply diagonal equilibration (row and column scaling) to make matrix unit diagonal."""
    diag_sqrt = matrix.diagonal().sqrt()
    scaling = 1.0 / diag_sqrt
    scaled = matrix * scaling.unsqueeze(1) * scaling.unsqueeze(0)
    return scaled


@pytest.fixture
def sparse_mixed_spd_matrix(torch_dtype: torch.dtype) -> torch.Tensor:
    """8x8 SPD matrix with mixed magnitude values (including negatives and ~machine epsilon).

    Contains entries spanning multiple orders of magnitude (1e1 down to
    1e-14 range) with both positive and negative values, plus structural
    zeros; every non-zero entry, however small, is pattern.

    Returns:
        torch.Tensor: 8x8 SPD matrix, sparse (~25% density).
    """
    n = 8
    diag_values = torch.tensor([20.0, 18.0, 16.0, 14.0, 12.0, 10.0, 8.0, 6.0], dtype=torch_dtype)
    matrix = torch.diag(diag_values)

    # Off-diagonals: mix of large (O(1)), medium (O(1e-2)), tiny (O(1e-8)), and machine-epsilon (O(1e-14))
    # Large negative values (O(1))
    for i in range(n - 1):
        matrix[i + 1, i] = matrix[i, i + 1] = -(2.0 + 0.5 * i)

    # Medium values (O(1e-2)): positive
    matrix[0, 2] = matrix[2, 0] = 0.05
    matrix[1, 3] = matrix[3, 1] = 0.03
    matrix[4, 6] = matrix[6, 4] = 0.02
    matrix[5, 7] = matrix[7, 5] = 0.01

    # Small values (O(1e-8)): negative
    matrix[0, 4] = matrix[4, 0] = -1e-8
    matrix[2, 6] = matrix[6, 2] = -5e-9
    matrix[1, 5] = matrix[5, 1] = -2e-8

    # Machine-epsilon scale (O(1e-14)): mix of positive and negative
    matrix[3, 5] = matrix[5, 3] = 1.5e-14
    matrix[0, 7] = matrix[7, 0] = -2.5e-14
    matrix[2, 4] = matrix[4, 2] = 8e-15

    # Symmetrize to ensure SPD (matrix + matrix.T) / 2
    matrix = (matrix + matrix.T) / 2
    # Boost diagonal to ensure positive definiteness
    matrix.diagonal().add_(1.0)

    return matrix


@pytest.fixture
def normalized_sparse_mixed_spd_matrix(sparse_mixed_spd_matrix: torch.Tensor) -> torch.Tensor:
    """``sparse_mixed_spd_matrix`` after diagonal equilibration to unit diagonal."""
    return _equilibrate_matrix(sparse_mixed_spd_matrix)


class TestIC0SparsityMask:
    """Tests for IC(0)'s sparsity mask across normalizations."""

    @pytest.mark.parametrize(
        "matrix_fixture",
        ["sparse_mixed_spd_matrix", "normalized_sparse_mixed_spd_matrix"],
    )
    def test_mask_preserves_sparsity(
        self, request: pytest.FixtureRequest, matrix_fixture: str
    ) -> None:
        """Verify the mask has exactly the same sparsity pattern as the lower triangle.

        The mask condition ``|A_ij| > 0`` keeps every structurally non-zero
        entry - no numerical dropping - for both the raw and the equilibrated
        matrix.
        """
        matrix: torch.Tensor = request.getfixturevalue(matrix_fixture)
        mask = ic0_sparsity_mask(matrix)

        nnz_lower = _nnz(torch.tril(matrix))
        nnz_mask = _nnz(mask)

        assert nnz_mask == nnz_lower, (
            f"IC(0) mask must match input's sparsity pattern: "
            f"nnz(A_lower)={nnz_lower}, nnz(mask)={nnz_mask}"
        )
