"""Deflated PCG (Tang et al. 2009 DEF1) and its cost-matched comparison with pod2g.

The spectra check reproduces journal TANG2010:0002: on the 1-D Laplacian plus a random
diagonal (``n = 60``, random ``Z`` with ``k = 5``, Jacobi damping ``1 / rho`` exactly),
pod2g ``V(nu, nu)`` has the spectrum of BNN with ``2 nu``-sweep Jacobi (Tang et al. 2010,
Thm 6.1), and deflation with that smoother has ``kappa_DEF <= kappa_MG`` (Cor 6.2).
"""

from __future__ import annotations

import pytest
import torch

from tests.pod.conftest import LOW_MODE_COUNT, TINY_SCALE, LowModeProblem, TangProblem
from torchalg import LoopPolicy
from torchalg.base import DEFAULT_ATOL
from torchalg.deflation import Deflation
from torchalg.factories import deflated_pcg, pcg
from torchalg.monitoring import TraceMode
from torchalg.multigrid.amg import AMGPreconditioner
from torchalg.multigrid.relaxation import RelaxationPreconditioner
from torchalg.preconditioners.implementations.amg.cycle import VCycle
from torchalg.preconditioners.implementations.amg.smoothers import JacobiSmoother
from torchalg.preconditioners.implementations.pod import PODCoarseningStrategy
from torchalg.sparse.preconditioners.amg.smoothers import JacobiSmoother as SparseJacobiSmoother
from torchalg.utils.pod_basis import FixedRank, RouteFloor, TrialRoute, span_of
from torchalg.utils.span_selection import Euclidean, select_ritz
from torchalg.utils.spans import CoarseBasis, Snapshots

SOLVE_RTOL = 1e-10
DEFLATED_COMPONENT_BOUND = 1e-12
"""Bound on ``||Z^T r|| / (||Z|| ||b||)``: rounding level, two decades under ``SOLVE_RTOL``."""
POSITIVE_EIGENVALUE = 1e-9
"""Eigenvalues above this count for the effective condition number (deflation maps the
``k`` deflated modes to zero)."""
TANG_KAPPA = {1: (9.562, 9.560), 2: (5.069, 5.069)}
"""``nu -> (kappa_MG, kappa_DEF(M_{2 nu}))`` from TANG2010:0002, three decimals."""
TANG_KAPPA_DECIMALS = 1e-3
TINY_MAXITER = 2
"""Iteration cap too small for the Tang system to reach ``SOLVE_RTOL``."""
SOLUTION_RTOL = 1e-7
"""Forward error bound of ``x`` against the dense solve: ``cond(A)`` is ~1e3 here."""
HISTORY_ATOL = 1e-8
"""Agreement of the last tracked relative residual with the one recomputed from ``x``."""


def _jacobi_for(
    matrix: torch.Tensor, omega: float | None = None
) -> JacobiSmoother | SparseJacobiSmoother:
    return (
        SparseJacobiSmoother(omega) if matrix.layout == torch.sparse_csr else JacobiSmoother(omega)
    )


def _effective_condition(operator: torch.Tensor) -> float:
    eigenvalues = torch.linalg.eigvals(operator).real
    positive = eigenvalues[eigenvalues > POSITIVE_EIGENVALUE]
    return float(positive.max() / positive.min())


def _sorted_spectrum(operator: torch.Tensor) -> torch.Tensor:
    return torch.linalg.eigvals(operator).real.sort().values


class TestDeflation:
    def test_projector_identities(
        self, tang_problem: TangProblem, tang_matrix_any_layout: torch.Tensor
    ) -> None:
        """``P A Z = 0``, ``P^T Z = 0`` and ``Q A Z = Z`` for either layout."""
        deflation = Deflation.build(tang_matrix_any_layout, tang_problem.basis)
        operator_basis = tang_problem.matrix @ tang_problem.basis
        zeros = torch.zeros_like(tang_problem.basis)
        torch.testing.assert_close(deflation.project(operator_basis), zeros)
        torch.testing.assert_close(deflation.project_transpose(tang_problem.basis), zeros)
        torch.testing.assert_close(deflation.coarse_correction(operator_basis), tang_problem.basis)

    def test_rejects_mismatched_basis(self, tang_problem: TangProblem) -> None:
        """The basis must be an ``(n, k)`` block of the matrix size."""
        with pytest.raises(ValueError):
            Deflation.build(tang_problem.matrix, tang_problem.basis[:-1])

    @pytest.mark.parametrize(
        "basis_fixture", ["tang_empty_basis", "tang_vector_basis", "tang_cube_basis"]
    )
    def test_rejects_empty_or_non_matrix_basis(
        self, request: pytest.FixtureRequest, tang_problem: TangProblem, basis_fixture: str
    ) -> None:
        """A basis needs two dimensions and at least one column."""
        basis = request.getfixturevalue(basis_fixture)
        with pytest.raises(ValueError):
            Deflation.build(tang_problem.matrix, basis)

    def test_rank_deficient_basis_raises_linalg_error(
        self, tang_problem: TangProblem, tang_duplicate_basis: torch.Tensor
    ) -> None:
        """A duplicated column makes ``E`` singular: the Cholesky factor fails."""
        with pytest.raises(torch.linalg.LinAlgError):
            Deflation.build(tang_problem.matrix, tang_duplicate_basis)

    def test_nonsymmetric_matrix_is_rejected(
        self, tang_nonsymmetric_matrix: torch.Tensor, tang_problem: TangProblem
    ) -> None:
        """``E`` must be symmetric; Cholesky reads only its lower triangle, so check it first."""
        with pytest.raises(ValueError):
            Deflation.build(tang_nonsymmetric_matrix, tang_problem.basis)

    def test_tiny_nonsymmetric_matrix_is_rejected(
        self, tang_tiny_nonsymmetric_matrix: torch.Tensor, tang_problem: TangProblem
    ) -> None:
        """Scaling ``A`` by 1e-12 must not hide its asymmetry behind an absolute tolerance."""
        with pytest.raises(ValueError):
            Deflation.build(tang_tiny_nonsymmetric_matrix, tang_problem.basis)

    def test_tiny_symmetric_matrix_is_accepted(
        self, tang_problem: TangProblem, tang_tiny_matrix: torch.Tensor
    ) -> None:
        """A symmetric matrix scaled by 1e-12 is accepted, with the factor scaled by 1e-6."""
        reference = Deflation.build(tang_problem.matrix, tang_problem.basis)
        scaled = Deflation.build(tang_tiny_matrix, tang_problem.basis)
        torch.testing.assert_close(
            scaled.coarse_factor, TINY_SCALE**0.5 * reference.coarse_factor, rtol=1e-8, atol=0.0
        )

    def test_lowest_modes_of_a_symmetric_matrix_are_accepted(
        self, low_mode_problem: LowModeProblem
    ) -> None:
        """Rounding of ``Z^T A Z`` scales with ``||A||``, not with its small entries."""
        deflation = Deflation.build(low_mode_problem.matrix, low_mode_problem.basis)
        assert deflation.coarse_factor.shape == (LOW_MODE_COUNT, LOW_MODE_COUNT)

    def test_ritz_basis_of_the_lowest_modes_is_accepted(
        self, low_mode_problem: LowModeProblem
    ) -> None:
        """The Ritz projection ``Q^T A Q`` of the lowest modes passes the same symmetry test."""
        span = span_of(
            Snapshots(low_mode_problem.basis.mT.contiguous()), TrialRoute.SVD, RouteFloor()
        )
        basis = select_ritz(
            span, low_mode_problem.matrix, FixedRank(LOW_MODE_COUNT), Euclidean()
        ).basis
        assert basis.shape == low_mode_problem.basis.shape

    def test_non_spd_matrix_raises_linalg_error(
        self, tang_problem: TangProblem, tang_negative_matrix: torch.Tensor
    ) -> None:
        """``E`` of a negative definite matrix is not positive definite."""
        with pytest.raises(torch.linalg.LinAlgError):
            Deflation.build(tang_negative_matrix, tang_problem.basis)

    @pytest.mark.parametrize("operation", ["project", "project_transpose", "coarse_correction"])
    def test_vector_matches_single_column(
        self, tang_problem: TangProblem, tang_rhs: torch.Tensor, operation: str
    ) -> None:
        """A 1-D input gives the ``(n, 1)`` result squeezed back to ``(n,)``."""
        deflation = Deflation.build(tang_problem.matrix, tang_problem.basis)
        apply = getattr(deflation, operation)
        single = apply(tang_rhs)
        assert single.shape == tang_rhs.shape
        torch.testing.assert_close(single, apply(tang_rhs.unsqueeze(-1)).squeeze(-1))


class TestRelaxationPreconditioner:
    def test_applies_sweeps_from_zero(
        self, tang_problem: TangProblem, tang_rhs: torch.Tensor
    ) -> None:
        """``apply`` is ``s`` smoother sweeps from the zero iterate."""
        smoother = JacobiSmoother()
        expected = smoother.prepare(tang_problem.matrix).smooth_from_zero(tang_rhs, 3)
        actual = (
            RelaxationPreconditioner(smoother, sweeps=3).setup(tang_problem.matrix).apply(tang_rhs)
        )
        torch.testing.assert_close(actual, expected)

    def test_sparse_smoother_matches_dense(
        self, tang_problem: TangProblem, tang_rhs: torch.Tensor
    ) -> None:
        """The same class over the sparse Jacobi smoother gives the dense result."""
        dense = RelaxationPreconditioner(JacobiSmoother(), sweeps=2).setup(tang_problem.matrix)
        sparse = RelaxationPreconditioner(SparseJacobiSmoother(), sweeps=2).setup(
            tang_problem.matrix.to_sparse_csr()
        )
        torch.testing.assert_close(sparse.apply(tang_rhs), dense.apply(tang_rhs))

    def test_sweeps_must_be_positive(self) -> None:
        """Zero sweeps is the zero operator, not a preconditioner."""
        with pytest.raises(ValueError):
            RelaxationPreconditioner(JacobiSmoother(), sweeps=0)


class TestDeflatedPCG:
    @pytest.mark.parametrize("sweeps", [1, 4])
    def test_solves_with_zero_deflated_residual(
        self,
        tang_problem: TangProblem,
        tang_matrix_any_layout: torch.Tensor,
        tang_rhs: torch.Tensor,
        sweeps: int,
    ) -> None:
        """DPCG-1 and DPCG-2nu converge, and the residual has no component along ``Z``."""
        matrix = tang_matrix_any_layout
        deflation = Deflation.build(matrix, tang_problem.basis)
        preconditioner = RelaxationPreconditioner(_jacobi_for(matrix), sweeps).setup(matrix)
        # A relaxation preconditioner has no native form; CSR cases run the torch loop.
        x, result = deflated_pcg(
            matrix,
            tang_rhs,
            deflation=deflation,
            preconditioner=preconditioner,
            rtol=SOLVE_RTOL,
            loop=LoopPolicy.TORCH,
        )
        residual = tang_rhs - tang_problem.matrix @ x
        assert result.converged
        assert float(residual.norm() / tang_rhs.norm()) <= SOLVE_RTOL
        # A residual of 1e-10 along a random Z would leave ||Z^T r|| near 3e-11 ||Z|| ||b||;
        # deflation removes that component up to rounding.
        deflated_component = (tang_problem.basis.T @ residual).norm()
        scale = torch.linalg.matrix_norm(tang_problem.basis, ord=2) * tang_rhs.norm()
        assert float(deflated_component / scale) <= DEFLATED_COMPONENT_BOUND

    def test_reports_the_callers_tolerances(
        self, tang_problem: TangProblem, tang_rhs: torch.Tensor
    ) -> None:
        """The result carries the caller's ``rtol``/``atol`` and residuals relative to ``||b||``."""
        deflation = Deflation.build(tang_problem.matrix, tang_problem.basis)
        x, result = deflated_pcg(
            tang_problem.matrix, tang_rhs, deflation=deflation, rtol=SOLVE_RTOL
        )
        true_residual = float((tang_rhs - tang_problem.matrix @ x).norm() / tang_rhs.norm())
        assert result.tol == SOLVE_RTOL
        assert result.atol == DEFAULT_ATOL
        assert result.rhs_norm == pytest.approx(float(tang_rhs.norm()))
        assert result.residual == pytest.approx(true_residual, rel=1e-6)
        assert result.residual <= SOLVE_RTOL

    def test_sparse_matches_dense(self, tang_problem: TangProblem, tang_rhs: torch.Tensor) -> None:
        """The CSR solve with the sparse smoother follows the dense solve."""
        solutions = []
        iterations = []
        for matrix in (tang_problem.matrix, tang_problem.matrix.to_sparse_csr()):
            deflation = Deflation.build(matrix, tang_problem.basis)
            preconditioner = RelaxationPreconditioner(_jacobi_for(matrix), 1).setup(matrix)
            x, result = deflated_pcg(
                matrix,
                tang_rhs,
                deflation=deflation,
                preconditioner=preconditioner,
                rtol=SOLVE_RTOL,
                # A relaxation preconditioner has no native form.
                loop=LoopPolicy.TORCH,
            )
            solutions.append(x)
            iterations.append(result.iterations)
        torch.testing.assert_close(solutions[1], solutions[0])
        assert iterations[1] == iterations[0]

    def test_deflation_cuts_iterations(
        self, tang_problem: TangProblem, tang_rhs: torch.Tensor, tang_smallest_modes: torch.Tensor
    ) -> None:
        """Against the full-rank basis ``Z = I`` the solve is the coarse solve alone.

        A nontrivial basis of the smallest eigenvectors also needs fewer iterations than plain
        PCG on the same system, so deflation does more than the full-rank identity case.
        """
        identity = torch.eye(tang_problem.matrix.shape[0], dtype=tang_problem.matrix.dtype)
        x, result = deflated_pcg(
            tang_problem.matrix,
            tang_rhs,
            deflation=Deflation.build(tang_problem.matrix, identity),
            rtol=SOLVE_RTOL,
        )
        assert result.iterations == 0
        torch.testing.assert_close(x, torch.linalg.solve(tang_problem.matrix, tang_rhs))

        _, plain = pcg(tang_problem.matrix, tang_rhs, rtol=SOLVE_RTOL)
        _, deflated = deflated_pcg(
            tang_problem.matrix,
            tang_rhs,
            deflation=Deflation.build(tang_problem.matrix, tang_smallest_modes),
            rtol=SOLVE_RTOL,
        )
        assert plain.converged
        assert deflated.converged
        assert deflated.iterations < plain.iterations

    def test_initial_guess_is_the_deflated_iterate(
        self, tang_problem: TangProblem, tang_rhs: torch.Tensor, tang_initial_guess: torch.Tensor
    ) -> None:
        """``x0`` is ``x_hat``: with no iterations the result is ``Q b + P^T x0``."""
        deflation = Deflation.build(tang_problem.matrix, tang_problem.basis)
        x, _ = deflated_pcg(
            tang_problem.matrix,
            tang_rhs,
            tang_initial_guess,
            deflation=deflation,
            maxiter=0,
        )
        expected = deflation.coarse_correction(tang_rhs) + deflation.project_transpose(
            tang_initial_guess
        )
        torch.testing.assert_close(x, expected)

    def test_initial_guess_converges_to_dense_solution(
        self, tang_problem: TangProblem, tang_rhs: torch.Tensor, tang_initial_guess: torch.Tensor
    ) -> None:
        """A non-zero ``x0`` still reaches the dense solution of ``A x = b``."""
        deflation = Deflation.build(tang_problem.matrix, tang_problem.basis)
        x, result = deflated_pcg(
            tang_problem.matrix,
            tang_rhs,
            tang_initial_guess,
            deflation=deflation,
            rtol=SOLVE_RTOL,
        )
        assert result.converged
        torch.testing.assert_close(
            x,
            torch.linalg.solve(tang_problem.matrix, tang_rhs),
            rtol=SOLUTION_RTOL,
            atol=0.0,
        )

    def test_zero_rhs_gives_zero_and_converges(
        self, tang_problem: TangProblem, tang_zero_rhs: torch.Tensor
    ) -> None:
        """``b = 0`` is solved by ``x = 0`` at once, with no iterations."""
        deflation = Deflation.build(tang_problem.matrix, tang_problem.basis)
        x, result = deflated_pcg(tang_problem.matrix, tang_zero_rhs, deflation=deflation)
        assert result.converged
        assert result.iterations == 0
        assert result.residual == 0.0
        torch.testing.assert_close(x, tang_zero_rhs)

    def test_insufficient_maxiter_returns_unconverged(
        self, tang_problem: TangProblem, tang_rhs: torch.Tensor
    ) -> None:
        """Hitting ``maxiter`` returns the iterate with ``converged=False``, not an error."""
        deflation = Deflation.build(tang_problem.matrix, tang_problem.basis)
        x, result = deflated_pcg(
            tang_problem.matrix,
            tang_rhs,
            deflation=deflation,
            rtol=SOLVE_RTOL,
            maxiter=TINY_MAXITER,
        )
        assert not result.converged
        assert result.iterations == TINY_MAXITER
        assert result.residual > SOLVE_RTOL
        assert x.shape == tang_rhs.shape

    def test_final_history_entry_is_the_true_residual(
        self, tang_problem: TangProblem, tang_rhs: torch.Tensor
    ) -> None:
        """The last tracked relative residual equals ``||b - A x|| / ||b||`` of the returned ``x``."""
        deflation = Deflation.build(tang_problem.matrix, tang_problem.basis)
        x, result = deflated_pcg(
            tang_problem.matrix,
            tang_rhs,
            deflation=deflation,
            rtol=SOLVE_RTOL,
            trace_mode=TraceMode.MINIMAL,
        )
        assert result.residual_history_rel is not None
        true_residual = float((tang_rhs - tang_problem.matrix @ x).norm() / tang_rhs.norm())
        assert result.residual_history_rel[-1] == pytest.approx(true_residual, abs=HISTORY_ATOL)


class TestTangSpectra:
    @pytest.mark.parametrize("nu", [1, 2])
    def test_pod2g_matches_bnn_and_deflation_is_no_worse(
        self, tang_problem: TangProblem, nu: int
    ) -> None:
        """pod2g ``V(nu, nu)`` = BNN(``M_{2 nu}``) spectrum; ``kappa_DEF(M_{2 nu})`` <= it."""
        matrix = tang_problem.matrix
        damping = 1.0 / tang_problem.rho
        orthonormal_basis, _ = torch.linalg.qr(tang_problem.basis)
        pod2g = AMGPreconditioner(
            coarsening=PODCoarseningStrategy(CoarseBasis(orthonormal_basis.contiguous())),
            cycle=VCycle(JacobiSmoother(damping), n_pre=nu, n_post=nu),
        ).setup(matrix)
        smoother = RelaxationPreconditioner(JacobiSmoother(damping), 2 * nu).setup(matrix)
        deflation = Deflation.build(matrix, tang_problem.basis)

        multigrid = pod2g.apply(matrix)
        deflated = smoother.apply(deflation.project(matrix))
        balancing = deflation.project_transpose(deflated) + deflation.coarse_correction(matrix)

        torch.testing.assert_close(_sorted_spectrum(multigrid), _sorted_spectrum(balancing))
        kappa_multigrid = _effective_condition(multigrid)
        kappa_deflated = _effective_condition(deflated)
        expected_multigrid, expected_deflated = TANG_KAPPA[nu]
        assert kappa_multigrid == pytest.approx(expected_multigrid, abs=TANG_KAPPA_DECIMALS)
        assert kappa_deflated == pytest.approx(expected_deflated, abs=TANG_KAPPA_DECIMALS)
        assert kappa_deflated <= kappa_multigrid
