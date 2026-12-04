"""Benchmark: PCG vs scipy CG vs FCG(inf), step-by-step residual-norm exactness.

Complements ``test_pcg_scipy_equivalence.py`` (final solution/iteration-count
only) and ``test_fcg_pcg_equivalence.py`` (allows small FCG/PCG iteration
slack) with a single, stricter check: for a fixed, unpreconditioned SPD
system, ``pcg``, ``flexible_cg(m_max=-1)``, and the scipy CG oracle all
produce the *same iteration count* and the *same residual norm at every
iteration*, not just at the end. This is the direct numerical consequence of
Notay (2000): PCG and FCG(inf) are identical in exact arithmetic for a fixed
preconditioner, and both implement the same Hestenes-Stiefel two-term
recurrence scipy's ``cg`` does.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.linalg import solve_triangular

from tests.benchmarks.exactness.conftest import MATRIX_TYPES, generate_spd_system
from tests.support.ilu0_reference import ilu0_reference
from tests.support.scipy_reference.preconditioners import CallablePreconditioner
from tests.support.scipy_reference.preconditioners.implementations.identity import (
    Identity as SciPyIdentity,
)
from tests.support.scipy_reference.scipy_wrapper import SciPyCGSolver
from torchalg import flexible_cg, pcg
from torchalg.monitoring import TraceMode
from torchalg.preconditioners.base import Preconditioner
from torchalg.preconditioners.implementations import ILUPreconditioner, JacobiPreconditioner

HISTORY_RTOL = 1e-10
HISTORY_ATOL = 1e-12
PRECONDITIONED_HISTORY_RTOL = 1e-8
POISSON_SIDE = 12
PRECONDITIONED_SOLVE_RTOL = 1e-8


@pytest.mark.benchmark
@pytest.mark.parametrize("matrix_type", MATRIX_TYPES)
def test_pcg_fcg_scipy_residual_histories_match_step_by_step(
    matrix_type: str,
    convergence_tolerances: tuple[float, float],
) -> None:
    """PCG, FCG(inf), and scipy CG log the identical residual norm at every iteration."""
    matrix_np, rhs_np, _, _ = generate_spd_system(size=100, matrix_type=matrix_type)
    matrix = torch.from_numpy(matrix_np).clone()
    rhs = torch.from_numpy(rhs_np).clone()
    rtol, atol = convergence_tolerances

    _, result_scipy = SciPyCGSolver(preconditioner=SciPyIdentity()).solve(
        matrix_np,
        rhs_np,
        rtol=rtol,
        atol=atol,
        maxiter=1000,
        trace_mode=TraceMode.MINIMAL.value,
    )
    _, result_pcg = pcg(
        matrix,
        rhs,
        rtol=rtol,
        atol=atol,
        maxiter=1000,
        trace_mode=TraceMode.MINIMAL,
    )
    _, result_fcg = flexible_cg(
        matrix,
        rhs,
        m_max=-1,
        rtol=rtol,
        atol=atol,
        maxiter=1000,
        trace_mode=TraceMode.MINIMAL,
    )

    assert result_scipy.converged is True
    assert result_pcg.converged is True
    assert result_fcg.converged is True
    assert result_pcg.iterations == result_scipy.iterations
    assert result_fcg.iterations == result_scipy.iterations

    history_scipy = np.asarray(result_scipy.residual_history_abs)
    history_pcg = np.asarray(result_pcg.residual_history_abs)
    history_fcg = np.asarray(result_fcg.residual_history_abs)

    assert history_scipy.shape == history_pcg.shape == history_fcg.shape

    np.testing.assert_allclose(
        history_pcg,
        history_scipy,
        rtol=HISTORY_RTOL,
        atol=HISTORY_ATOL,
        err_msg="PCG residual history diverges from scipy CG at some iteration",
    )
    np.testing.assert_allclose(
        history_fcg,
        history_scipy,
        rtol=HISTORY_RTOL,
        atol=HISTORY_ATOL,
        err_msg="FCG(inf) residual history diverges from scipy CG at some iteration",
    )


@pytest.fixture
def poisson_2d_system() -> tuple[np.ndarray, np.ndarray]:
    """2D 5-point Poisson and a smooth right-hand side.

    2D, not 1D: on a tridiagonal matrix ILU(0) is the exact LU and PCG stops after one step.
    """
    side = 2.0 * np.eye(POISSON_SIDE) - np.eye(POISSON_SIDE, k=1) - np.eye(POISSON_SIDE, k=-1)
    identity = np.eye(POISSON_SIDE)
    matrix = np.kron(side, identity) + np.kron(identity, side)
    return matrix, np.linspace(1.0, 2.0, POISSON_SIDE**2)


@pytest.fixture(params=["jacobi", "ilu0"])
def preconditioner_pair(
    request: pytest.FixtureRequest, poisson_2d_system: tuple[np.ndarray, np.ndarray]
) -> tuple[Preconditioner, CallablePreconditioner]:
    """The torchalg preconditioner and its independent numpy/scipy counterpart."""
    matrix, _ = poisson_2d_system
    if request.param == "jacobi":
        diagonal = np.diag(matrix)
        return (
            JacobiPreconditioner().setup(torch.from_numpy(matrix).clone()),
            CallablePreconditioner(lambda residual: residual / diagonal),
        )
    lower, upper = ilu0_reference(matrix)
    return (
        ILUPreconditioner().setup(torch.from_numpy(matrix).clone()),
        CallablePreconditioner(
            lambda residual: solve_triangular(
                upper, solve_triangular(lower, residual, lower=True), lower=False
            )
        ),
    )


@pytest.mark.benchmark
def test_preconditioned_pcg_residual_history_matches_scipy_cg(
    poisson_2d_system: tuple[np.ndarray, np.ndarray],
    preconditioner_pair: tuple[Preconditioner, CallablePreconditioner],
) -> None:
    """Dense PCG with Jacobi / ILU(0) logs scipy ``cg(M=...)``'s residual history."""
    matrix_np, rhs_np = poisson_2d_system
    ours_precond, scipy_precond = preconditioner_pair

    _, expected = SciPyCGSolver(preconditioner=scipy_precond).solve(
        matrix_np, rhs_np, rtol=PRECONDITIONED_SOLVE_RTOL, atol=0.0, maxiter=1000
    )
    _, ours = pcg(
        torch.from_numpy(matrix_np).clone(),
        torch.from_numpy(rhs_np).clone(),
        preconditioner=ours_precond,
        rtol=PRECONDITIONED_SOLVE_RTOL,
        atol=0.0,
        maxiter=1000,
        trace_mode=TraceMode.MINIMAL,
    )

    assert ours.converged and expected.converged
    assert ours.iterations == expected.iterations
    np.testing.assert_allclose(
        np.asarray(ours.residual_history_abs),
        np.asarray(expected.residual_history_abs),
        rtol=PRECONDITIONED_HISTORY_RTOL,
        atol=HISTORY_ATOL,
    )
