"""Prepared coarsest-level solvers: factorize once per hierarchy, apply per cycle.

A multigrid cycle solves the coarsest level on every application. Re-factorizing the
(constant) coarse matrix there costs O(n_c^3) per application (an SVD for ``pinv``, an LU
for ``solve``) and, on GPU, a host synchronization. A ``CoarseSolverFactory`` instead
turns the coarse matrix into a ``CoarseSolve`` once, at hierarchy preparation, and the
cycle only applies it.

The prepared solve is stored on the ``PreparedCoarsestLevel`` (never on a cycle object:
the setup cycles are shared module-level instances used for many matrices).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from torchalg.preconditioners.base import PreconditionerNotReadyError
from torchalg.utils.validation import is_symmetric_within_rounding


@dataclass(frozen=True, slots=True)
class LUCoarseSolve:
    """Pivoted LU factors of the coarsest matrix; solves by triangular substitution.

    A frozen dataclass (not a closure) so ``utils.device.moved_to`` can move the factors
    with the rest of a prepared hierarchy.

    Cost:
        Symbols: ``c`` the coarsest dimension, ``k`` columns, ``V = 8`` bytes per ``float64``.

        Setup, once per hierarchy (``lu_coarse_solver``):
            ``W = 2c^3 / 3``, ``Q = 2Vc^2`` (the matrix is read and the factors written once), ``D =
            c`` (the elimination steps are a dependent chain), ``L = 2``, ``S = 1`` (the singularity
            read).

            Complexity: O(c^3) time, O(c^2) memory (the factors).

            Roofline: W/Q = c / 24 flops per byte, so the factorization is compute-bound from
            ``c`` of a few hundred, the one kernel in a setup that is.

            Work-depth: W/D = 2c^2 / 3, ample parallelism inside each elimination step.
        Apply, per call with ``k`` columns:
            ``W = 2c^2 k`` (two triangular substitutions), ``Q = V(c^2 + 2ck)``, ``D = 2c`` (forward
            then backward substitution, each a recurrence), ``L = 1`` and ``S = 0``.

            Complexity: O(c^2 k) time, O(c k) workspace.

            Roofline: W/Q is about 0.25 flop per byte for ``k = 1`` (memory-bound) and grows
            with ``k``.

            Work-depth: W/D = c k / 1 is low, so the dense coarse solve, not the sparse levels,
            limits the depth of a cycle when ``c`` is a few hundred.
    """

    lu: torch.Tensor
    pivots: torch.Tensor

    def __call__(self, rhs: torch.Tensor) -> torch.Tensor:
        """Solve for a vector or a matrix right-hand side."""
        columns = rhs.unsqueeze(-1) if rhs.ndim == 1 else rhs
        solution = torch.linalg.lu_solve(self.lu, self.pivots, columns)
        return solution.squeeze(-1) if rhs.ndim == 1 else solution


@dataclass(frozen=True, slots=True)
class PseudoInverseCoarseSolve:
    """Cached inverse (pseudo-inverse when singular) of the coarsest matrix; solves by one product.

    Cost:
        Symbols: ``c`` the coarsest dimension, ``k`` columns, ``V = 8`` bytes per ``float64``.

        Setup, once per hierarchy (``pseudo_inverse_coarse_solver``):
            ``W = 24 c^3`` through ``pinv`` (the SVD path, the one small coarsest levels take; a
            standard SVD coefficient, not a counted value), ``Q = O(V c^2)`` (about ``2 V c^2``
            for the SVD), ``D = O(c)``, ``L = O(1)`` (a small constant) and ``S = 2``.

            Breakdown: on the SPD path (Cholesky and its inverse) the work is ``c^3`` flops.

            Complexity: O(c^3) time, O(c^2) memory (the inverse).

            Roofline: W/Q is about ``12 c / V = 1.5 c`` flops per byte for the SVD, so setup
            is compute-bound beyond tiny ``c``.

            Work-depth: W/D is large inside the dense kernels, but the factorization
            recurrence bounds the depth at ``O(c)``.
        Apply, per call with ``k`` columns:
            ``W = 2c^2 k`` (one GEMV or GEMM), ``Q = V(c^2 + 2ck)``, ``D = ceil(log2 c) + 1`` (a row
            reduction; no recurrence, unlike the LU solve), ``L = 1`` and ``S = 0``.

            Complexity: O(c^2 k) time, O(c k) workspace.

            Roofline: W/Q is about 0.25 flop per byte for ``k = 1`` (memory-bound).

            Work-depth: W/D is large, so this apply parallelizes well and is the shallower of
            the two coarse solves.
    """

    inverse: torch.Tensor

    def __call__(self, rhs: torch.Tensor) -> torch.Tensor:
        """Apply the cached inverse, the minimum-norm least-squares one when singular."""
        return self.inverse @ rhs


type CoarseSolve = Callable[[torch.Tensor], torch.Tensor]
"""Maps a coarsest-level right-hand side to the solution. The built-in factories return
frozen dataclasses (``LUCoarseSolve``, ``PseudoInverseCoarseSolve``), which move with the
hierarchy; a custom solve must be a dataclass of tensors or expose ``moved_to``."""

type CoarseSolverFactory = Callable[[torch.Tensor], CoarseSolve]
"""Builds a ``CoarseSolve`` from a coarsest-level matrix (the one-off expensive step)."""


class HierarchyNotPreparedError(PreconditionerNotReadyError):
    """Raised when a cycle is applied to a hierarchy that ``prepare`` has not produced.

    A ``PreconditionerNotReadyError``, so one ``except`` clause covers "used before it
    was prepared or set up" for preconditioners and bare cycles alike.

    Call ``cycle.prepare(hierarchy)`` once after building a hierarchy; this error makes a
    forgotten preparation fail fast instead of silently re-factorizing on every cycle.
    """


def lu_coarse_solver(matrix: torch.Tensor) -> CoarseSolve:
    """Factor ``matrix`` with a pivoted LU once; solve by triangular substitution.

    Equivalent to ``torch.linalg.solve(matrix, rhs)`` (including failing on a singular
    matrix, now at preparation time instead of on the first cycle).

    Cost:
        Symbols: ``c`` the coarsest dimension, ``k`` columns, ``V = 8`` bytes per ``float64``.

        Setup, once per hierarchy:
            ``W = 2c^3 / 3``, ``Q = 2Vc^2`` (the matrix is read and the factors written once), ``D =
            c`` (the elimination steps are a dependent chain), ``L = 2``, ``S = 1`` (the singularity
            read).

            Complexity: O(c^3) time, O(c^2) memory (the factors).

            Roofline: W/Q = c / 24 flops per byte, so the factorization is compute-bound from
            ``c`` of a few hundred, the one kernel in a setup that is.

            Work-depth: W/D = 2c^2 / 3, ample parallelism inside each elimination step.
        Apply, per call with ``k`` columns (``LUCoarseSolve``):
            ``W = 2c^2 k`` (two triangular substitutions), ``Q = V(c^2 + 2ck)``, ``D = 2c`` (forward
            then backward substitution, each a recurrence), ``L = 1`` and ``S = 0``.

            Complexity: O(c^2 k) time, O(c k) workspace.

            Roofline: W/Q is about 0.25 flop per byte for ``k = 1`` (memory-bound).

            Work-depth: W/D = c k / 1 is low, so the dense coarse solve limits the depth of a
            cycle when ``c`` is a few hundred.

    Args:
        matrix (torch.Tensor): Dense nonsingular coarsest-level matrix.

    Returns:
        CoarseSolve: Solves ``matrix @ x = rhs`` for a vector or a matrix right-hand side.

    Raises:
        torch.linalg.LinAlgError: If ``matrix`` is singular.
    """
    lu, pivots, info = torch.linalg.lu_factor_ex(matrix)
    if bool(info.item()):
        raise torch.linalg.LinAlgError(
            "Coarsest-level matrix is singular; use a pinv coarse solver."
        )
    return LUCoarseSolve(lu=lu, pivots=pivots)


# Below this width the SVD costs under 2 ms, and the Cholesky inverse shifted a one-application
# result by 1.9e-11 on a 17 x 17 block (condition number about 860), so small blocks stay on pinv.
CHOLESKY_MIN_DIMENSION = 128
"""Smallest coarsest dimension that takes the Cholesky route.

Below it the SVD costs at most a couple of milliseconds once per hierarchy, so ``pinv`` is
kept and the prepared solve stays bit-identical to the historical ``pinv``; at and above it
the SVD is ``>= 5x`` the Cholesky and grows to ``26x`` at ``c = 1024``."""

_PINV_TRUNCATION_MARGIN = 0.1
"""Fraction of ``pinv``'s truncation threshold the proven condition bound must stay below.

``pinv``'s default ``rtol = c eps`` zeroes singular values at or below ``c eps sigma_max``,
so it truncates nothing exactly when ``kappa_2 < 1 / (c eps)``. The bound is evaluated on
the computed inverse, whose relative error is ``O(c eps kappa)``, and the SVD's own
singular values carry ``O(eps sigma_max)`` error, so near the threshold neither side's
verdict is reliable. A factor of ten leaves the computed bound within a few percent of
the exact one and keeps the decision clear of the region where ``pinv`` itself flips."""


def _spd_inverse(matrix: torch.Tensor) -> torch.Tensor | None:
    """Inverse of a large symmetric positive definite ``matrix`` that ``pinv`` would not truncate.

    The Cholesky inverse ``X`` replaces ``pinv`` only when the two are equal to rounding:
    ``matrix`` is symmetric, its Cholesky succeeds and ``||A||_F ||X||_F``, an upper bound
    on ``kappa_2 = ||A||_2 ||A^-1||_2``, is below ``_PINV_TRUNCATION_MARGIN / (c eps)``.
    Then ``pinv``'s default ``rtol`` truncates no singular value, so it too is the plain
    inverse, and the Cholesky inverse measured at least as accurate at every ``kappa``. A
    singular or near-singular matrix (whose Cholesky can finish on a rounding-level
    pivot), or an overflowing bound, fails the test and keeps ``pinv``.

    Cost:
        ``c`` the coarsest dimension, ``V = 8`` bytes per ``float64``: Cholesky
        ``c^3 / 3`` plus the triangular inverse and product ``2 c^3 / 3``, so ``W = c^3``
        against about ``24 c^3`` for the SVD in ``pinv``; the symmetry test and the two
        Frobenius norms add ``O(c^2)``. ``Q = O(V c^2)`` (a constant number of passes over
        the matrix), ``D = O(c)`` (the factorization is a recurrence over the columns),
        ``L`` a small constant, ``S = 2`` (the symmetry test, then the rest decide the
        branch). A symmetric rejected matrix pays the Cholesky and its inverse on top of the
        ``pinv``; below ``CHOLESKY_MIN_DIMENSION`` the call costs nothing.

        Complexity: O(c^3) time, O(c^2) memory.

        Roofline: W/Q is about ``c / 16`` flops per byte for ``Q = 2 V c^2`` (compute-bound
        beyond tiny ``c``).

        Work-depth: W/D = c^2, parallel inside the dense kernels; the factorization
        recurrence bounds the depth at ``O(c)``.

    Args:
        matrix (torch.Tensor): Dense square coarsest-level matrix.

    Returns:
        torch.Tensor | None: ``matrix^-1`` when it is symmetric, positive definite, at
        least ``CHOLESKY_MIN_DIMENSION`` wide and provably below ``pinv``'s truncation;
        ``None`` when ``pinv`` must decide.
    """
    size = matrix.shape[0]
    if size < CHOLESKY_MIN_DIMENSION:
        return None
    eps = torch.finfo(matrix.dtype).eps
    if not is_symmetric_within_rounding(matrix):
        return None
    factor, info = torch.linalg.cholesky_ex(matrix)
    # A failed factor can hold a zero pivot, on which ``cholesky_inverse`` raises; the
    # identity stands in (rejected by ``info`` below) so the branch still costs one sync.
    succeeded = info == 0
    factor = torch.where(
        succeeded, factor, torch.eye(size, dtype=factor.dtype, device=factor.device)
    )
    inverse = torch.cholesky_inverse(factor)
    condition_bound = torch.linalg.matrix_norm(matrix) * torch.linalg.matrix_norm(inverse)
    # False for ``inf`` and ``nan`` too, so an overflowing or failed inverse is rejected.
    below_truncation = condition_bound < _PINV_TRUNCATION_MARGIN / (size * eps)
    if not bool(succeeded & below_truncation):
        return None
    return inverse


def pseudo_inverse_coarse_solver(matrix: torch.Tensor) -> CoarseSolve:
    """Invert ``matrix`` once (Cholesky if SPD, else ``pinv``); solve by a matrix-vector product.

    PyAMG's default coarse solver (``'pinv'``). Valid for singular coarse matrices, which
    arise when dropped candidates leave zero rows/columns, and returns the minimum-norm
    least-squares solution there. A symmetric positive definite matrix of dimension
    ``>= CHOLESKY_MIN_DIMENSION`` whose condition bound proves ``pinv`` would truncate no
    singular value (``_spd_inverse``), the usual Galerkin coarse operator, is inverted
    through its Cholesky factor instead, which agrees with ``pinv`` to rounding at a
    fraction of the SVD cost; every other matrix (small, nonsymmetric, singular,
    indefinite, near-singular) keeps the plain (not Hermitian) ``pinv``, bit-identical to
    the previous per-call ``pinv(matrix) @ rhs``.

    Cost:
        Symbols: ``c`` the coarsest dimension, ``V = 8`` bytes per ``float64``.

        Setup, once per hierarchy:
            ``W = 24 c^3`` through ``pinv`` (the SVD path, the one small coarsest levels take; a
            standard SVD coefficient, not a counted value), ``Q = O(V c^2)`` (about ``2 V c^2``
            for the SVD), ``D = O(c)``, ``L = O(1)`` (a small constant) and ``S = 2`` (the symmetry
            test, then the SPD and condition test; none below ``CHOLESKY_MIN_DIMENSION``).

            Breakdown: on the SPD path (Cholesky and its inverse) the work is ``c^3`` flops; a
            matrix that fails the test pays the ``c^3`` Cholesky attempt on top of the ``pinv``.

            Complexity: O(c^3) time, O(c^2) memory.

            Roofline: W/Q is about ``12 c / V = 1.5 c`` flops per byte for the SVD, so setup
            is compute-bound beyond tiny ``c``; the SVD is the largest single flop term of an
            adaptive smoothed-aggregation setup.

            Work-depth: W/D is large inside the dense kernels, but the factorization
            recurrence bounds the depth at ``O(c)``.
        Apply, per call with ``k`` columns:
            One ``c x c`` product on both paths (``PseudoInverseCoarseSolve``): ``W = 2 c^2 k``, ``Q
            = V (c^2 + 2 c k)``, ``D = ceil(log2 c) + 1``, ``L = 1``, ``S = 0``.

            Complexity: O(c^2 k) time, O(c k) workspace.

            Roofline: W/Q is about 0.25 flop per byte at ``k = 1`` (memory-bound).

            Work-depth: W/D is large (a parallel row reduction).

    Args:
        matrix (torch.Tensor): Dense coarsest-level matrix, possibly singular.

    Returns:
        CoarseSolve: Applies the cached inverse.
    """
    inverse = _spd_inverse(matrix)
    return PseudoInverseCoarseSolve(
        inverse=inverse if inverse is not None else torch.linalg.pinv(matrix)
    )
