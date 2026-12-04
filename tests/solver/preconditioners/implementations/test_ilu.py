"""Tests for the dense ILU(0) preconditioner.

Tests the dense masked incomplete LU factorization preconditioner to
ensure:
- Its factorization equals an independent numpy ILU(0) reference on a
  2D Poisson matrix, where fill outside the pattern is dropped.
- Accepts dense matrices and produces finite, correctly shaped output.
- Preserves the working dtype.
- On a diagonal matrix, exactly matches Jacobi (ILU(0) is exact for
  diagonal/tridiagonal matrices - no fill-in is ever needed).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.linalg import solve_triangular

from tests.support.ilu0_reference import ilu0_reference
from tests.support.stencils import kron_sum, laplacian_1d
from torchalg.preconditioners.implementations import ILUPreconditioner


def test_ilu_improves_convergence(
    tridiagonal_system_known_solution_torch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    integration_tolerances: tuple[float, float],
) -> None:
    """Verify ILU(0) reduces CG iterations vs no preconditioning.

    Theory:
        ILU(0) approximates ``A^{-1}`` better than identity, so it should
        require no more iterations: ``iterations_ilu <= iterations_identity``.
    """
    from torchalg import flexible_cg
    from torchalg.preconditioners.implementations import Identity

    a, b, _ = tridiagonal_system_known_solution_torch
    rtol, atol = integration_tolerances

    _, result_identity = flexible_cg(
        a, b, preconditioner=Identity(), rtol=rtol, atol=atol, maxiter=200
    )
    ilu_precond = ILUPreconditioner()
    ilu_precond.setup(a)
    _, result_ilu = flexible_cg(a, b, preconditioner=ilu_precond, rtol=rtol, atol=atol, maxiter=200)

    assert result_identity.converged
    assert result_ilu.converged
    assert result_ilu.iterations <= result_identity.iterations


@pytest.fixture
def poisson_2d_12x12() -> torch.Tensor:
    """5-point Poisson on a 12x12 grid: elimination creates fill outside the pattern."""
    side = laplacian_1d(12)
    return kron_sum(side, side)


def test_ilu_matches_numpy_ilu0_reference_with_dropped_fill(poisson_2d_12x12: torch.Tensor) -> None:
    """Verify ``(LU)^{-1}`` equals the numpy ILU(0) reference when fill is dropped.

    Theory:
        On a 2D grid the exact LU fills in outside A's pattern, so ILU(0)
        (Saad, Alg. 10.4) has ``LU != A``. The numpy IKJ reference restricted
        to the pattern fixes ``L`` and ``U`` uniquely; applying the
        preconditioner to the identity must give ``U^{-1} L^{-1}``.
    """
    a = poisson_2d_12x12
    n = a.shape[0]
    lower, upper = ilu0_reference(a.numpy())
    assert not np.allclose(lower @ upper, a.numpy())  # fill really was dropped

    precond = ILUPreconditioner()
    precond.setup(a)
    ours = precond.apply(torch.eye(n, dtype=a.dtype)).numpy()
    expected = solve_triangular(upper, solve_triangular(lower, np.eye(n), lower=True), lower=False)

    np.testing.assert_allclose(ours, expected, rtol=1e-12, atol=1e-12)


def test_ilu_on_diagonal_matrix_matches_jacobi(
    diagonal_system_known_solution_torch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Verify ILU(0) on a diagonal matrix gives the same result as Jacobi.

    Theory:
        For diagonal matrices, ILU factorization is exact: ``L = I``,
        ``U = D``. Applying ``(LU)^{-1}`` is therefore identical to Jacobi's
        ``D^{-1}``.
    """
    a, b, _ = diagonal_system_known_solution_torch
    precond = ILUPreconditioner()
    precond.setup(a)
    z = precond.apply(b)
    expected = b / torch.diagonal(a)

    torch.testing.assert_close(z, expected, rtol=1e-12, atol=1e-14)


def test_ilu_preconditioner_from_matrix(
    dense_spd_matrix: torch.Tensor,
    dense_spd_matrix_residual: torch.Tensor,
) -> None:
    """Verify ILU preconditioner computes a usable factorization from a matrix."""
    precond = ILUPreconditioner()
    precond.setup(dense_spd_matrix)
    z = precond.apply(dense_spd_matrix_residual)

    assert torch.isfinite(z).all()
    assert z.shape == dense_spd_matrix_residual.shape

    # ILU should approximate A^{-1}, so A @ z ≈ r.
    result = dense_spd_matrix @ z
    torch.testing.assert_close(result, dense_spd_matrix_residual, rtol=1e-2, atol=1e-2)


def test_ilu_preconditioner_with_tridiagonal(
    tridiagonal_spd_small_torch: torch.Tensor,
    rhs_ones_small_torch: torch.Tensor,
) -> None:
    """Verify ILU with a larger (10x10) tridiagonal matrix produces finite output."""
    precond = ILUPreconditioner()
    precond.setup(tridiagonal_spd_small_torch)
    z = precond.apply(rhs_ones_small_torch)

    assert torch.isfinite(z).all()
    assert z.shape == rhs_ones_small_torch.shape


def test_ilu_preconditioner_accepts_dense_matrix(dense_spd_matrix: torch.Tensor) -> None:
    """Test ILUPreconditioner with dense matrix input produces correctly shaped output."""
    precond = ILUPreconditioner()
    precond.setup(dense_spd_matrix)
    residual = torch.ones(5, dtype=dense_spd_matrix.dtype)
    result = precond.apply(residual)

    assert result.shape == (5,)
    assert result.dtype == torch.float64


def test_ilu_preserves_dtype(
    dense_spd_matrix: torch.Tensor,
    dense_spd_matrix_residual: torch.Tensor,
    torch_dtype: torch.dtype,
) -> None:
    """Test that ILUPreconditioner preserves the working dtype."""
    precond = ILUPreconditioner()
    precond.setup(dense_spd_matrix)
    result = precond.apply(dense_spd_matrix_residual)

    assert result.dtype == torch_dtype
