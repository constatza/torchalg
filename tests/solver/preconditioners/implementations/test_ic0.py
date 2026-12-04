"""Tests for the dense zero-fill Incomplete Cholesky (IC(0)) preconditioner.

Tests the dense masked IC(0) factorization preconditioner to ensure:
- Raises ``ValueError`` at construction on breakdown (non-SPD or
  near-singular input hitting a non-positive pivot), instead of silently
  propagating ``nan``/``inf`` through ``apply()``.
- Reduces CG iterations relative to no preconditioning.
"""

from __future__ import annotations

import pytest
import torch

from torchalg.preconditioners.implementations import IC0Preconditioner


def test_ic0_raises_on_non_spd_matrix(non_spd_matrix_2x2_torch: torch.Tensor) -> None:
    """Verify IC(0) raises ValueError setting up from a non-SPD matrix.

    Note:
        IC(0) is designed for symmetric positive definite matrices. This
        matrix's elimination hits a negative pivot (no real square root
        exists), which is a genuine breakdown - it must raise clearly
        instead of producing a factor full of ``nan``.
    """
    with pytest.raises(ValueError):
        IC0Preconditioner().setup(non_spd_matrix_2x2_torch)


def test_ic0_improves_convergence(
    tridiagonal_system_known_solution_torch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    integration_tolerances: tuple[float, float],
) -> None:
    """Verify IC(0) reduces CG iterations vs no preconditioning.

    Theory:
        IC(0) approximates ``A^{-1}`` better than identity for SPD
        matrices, so it should require fewer iterations:
        ``iterations_ic0 < iterations_identity``.
    """
    from torchalg import flexible_cg
    from torchalg.preconditioners.implementations import Identity

    a, b, _ = tridiagonal_system_known_solution_torch
    rtol, atol = integration_tolerances

    _, result_identity = flexible_cg(
        a, b, preconditioner=Identity(), rtol=rtol, atol=atol, maxiter=200
    )
    ic0_precond = IC0Preconditioner()
    ic0_precond.setup(a)
    _, result_ic0 = flexible_cg(a, b, preconditioner=ic0_precond, rtol=rtol, atol=atol, maxiter=200)

    assert result_identity.converged
    assert result_ic0.converged
    assert result_ic0.iterations < result_identity.iterations
