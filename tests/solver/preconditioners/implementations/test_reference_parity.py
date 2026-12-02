"""Dense-tree parity against SciPy and PyAMG for the pairs no other module checks.

The adaptive-SA kernels, Gauss-Seidel, the spectral-radius estimate, node
strength, candidate fitting and the V/W cycles are compared with PyAMG in
``test_adaptive_sa_port.py`` and ``test_pyamg_oracle.py``; CG against SciPy in
``tests/benchmarks/exactness``. This module adds the classical SA strength
graph, a complete ``AggregationCoarsening`` level and the condition-number
diagnostics, on a 2D anisotropic Laplacian and a seeded random sparse SPD
matrix.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg
import torch

from tests.conftest import BLOCK_NODE_DOFS
from tests.support.pyamg_reference import (
    pyamg_sa_two_level,
    pyamg_strong_pairs,
    sa_level_in_basis,
)
from torchalg.analysis.spectral import condition_number, preconditioned_condition_number
from torchalg.preconditioners.implementations.amg import AggregationCoarsening
from torchalg.preconditioners.implementations.amg._aggregation import strength_of_connection
from torchalg.utils.tentative import NearNullSpace, ScalarTentative

SA_PROLONGATION_OMEGA = 4.0 / 3.0
"""PyAMG's nominal Jacobi prolongation damping, divided by ``rho(D^-1 A)``."""

LEVEL_ATOL = 1e-12
CONDITION_RTOL = 1e-9


@pytest.mark.parametrize("theta", [0.0, 0.1, 0.25])
def test_strength_of_connection_matches_pyamg_symmetric_strength(
    reference_matrix: torch.Tensor, theta: float
) -> None:
    ours = strength_of_connection(reference_matrix, theta)
    assert np.array_equal(ours.numpy(), pyamg_strong_pairs(reference_matrix, theta))


@pytest.mark.parametrize("theta", [0.0, 0.25])
def test_aggregation_level_matches_pyamg_smoothed_aggregation(
    reference_matrix: torch.Tensor,
    reference_constant_candidate: torch.Tensor,
    theta: float,
    tentative: ScalarTentative,
) -> None:
    """Strength, standard aggregation, Jacobi-smoothed P and Galerkin ``A_c`` equal PyAMG's.

    PyAMG's damping ``(4/3) / rho`` uses a randomly started Arnoldi estimate, so
    the effective damping is recovered from its ``P`` and passed explicitly.
    """
    reference, omega = pyamg_sa_two_level(
        reference_matrix, reference_constant_candidate, theta, SA_PROLONGATION_OMEGA, 1, 1
    )
    expected_prolongation, expected_coarse = sa_level_in_basis(reference, tentative)
    coarse, transfer = AggregationCoarsening(
        theta=theta, omega=omega, improve_candidates=0, tentative=tentative
    ).build_transfer(reference_matrix)
    prolongation = transfer.prolongate(torch.eye(coarse.shape[0], dtype=coarse.dtype))
    np.testing.assert_allclose(prolongation.numpy(), expected_prolongation, atol=LEVEL_ATOL)
    np.testing.assert_allclose(coarse.numpy(), expected_coarse, atol=LEVEL_ATOL)


@pytest.mark.parametrize("theta", [0.0, 0.25])
def test_improved_candidate_level_matches_pyamg_default(
    reference_matrix: torch.Tensor,
    reference_constant_candidate: torch.Tensor,
    theta: float,
    tentative: ScalarTentative,
) -> None:
    """The default fine level relaxes the constant as PyAMG's ``improve_candidates``."""
    reference, omega = pyamg_sa_two_level(
        reference_matrix,
        reference_constant_candidate,
        theta,
        SA_PROLONGATION_OMEGA,
        1,
        1,
        improve_candidates=True,
    )
    expected_prolongation, expected_coarse = sa_level_in_basis(reference, tentative)
    coarse, transfer = AggregationCoarsening(
        theta=theta, omega=omega, tentative=tentative
    ).build_transfer(reference_matrix)
    prolongation = transfer.prolongate(torch.eye(coarse.shape[0], dtype=coarse.dtype))
    np.testing.assert_allclose(prolongation.numpy(), expected_prolongation, atol=LEVEL_ATOL)
    np.testing.assert_allclose(coarse.numpy(), expected_coarse, atol=LEVEL_ATOL)


@pytest.mark.parametrize("theta", [0.0, 0.25])
def test_block_candidate_level_matches_pyamg(
    block_reference_matrix: torch.Tensor, block_reference_candidates: torch.Tensor, theta: float
) -> None:
    """Node strength over 3-dof blocks, ``fit_candidates``, ``P``, ``A_c`` and coarse ``B``."""
    reference, omega = pyamg_sa_two_level(
        block_reference_matrix,
        block_reference_candidates,
        theta,
        SA_PROLONGATION_OMEGA,
        1,
        1,
        blocksize=BLOCK_NODE_DOFS,
    )
    coarsening = AggregationCoarsening(theta=theta, omega=omega, improve_candidates=0)
    coarse, transfer, coarse_candidates = coarsening.build_level(
        block_reference_matrix, NearNullSpace(block_reference_candidates, BLOCK_NODE_DOFS)
    )
    prolongation = transfer.prolongate(torch.eye(coarse.shape[0], dtype=coarse.dtype))
    np.testing.assert_allclose(
        prolongation.numpy(), reference.levels[0].P.toarray(), atol=LEVEL_ATOL
    )
    np.testing.assert_allclose(coarse.numpy(), reference.levels[1].A.toarray(), atol=LEVEL_ATOL)
    np.testing.assert_allclose(
        coarse_candidates.vectors.numpy(), reference.levels[1].B, atol=LEVEL_ATOL
    )
    assert coarse_candidates.dofs_per_node == BLOCK_NODE_DOFS


def test_condition_number_matches_numpy(reference_matrix: torch.Tensor) -> None:
    expected = np.linalg.cond(reference_matrix.numpy(), 2)
    assert condition_number(reference_matrix) == pytest.approx(expected, rel=CONDITION_RTOL)


def test_jacobi_preconditioned_condition_number_matches_scipy_generalized_eigh(
    reference_matrix: torch.Tensor,
) -> None:
    """``kappa(D^-1 A)`` equals the eigenvalue ratio of the pencil ``A v = lambda D v``."""
    diagonal = torch.diagonal(reference_matrix)
    eigenvalues = scipy.linalg.eigh(
        reference_matrix.numpy(), np.diag(diagonal.numpy()), eigvals_only=True
    )
    ours = preconditioned_condition_number(reference_matrix, lambda vector: vector / diagonal)
    assert ours == pytest.approx(eigenvalues.max() / eigenvalues.min(), rel=CONDITION_RTOL)
