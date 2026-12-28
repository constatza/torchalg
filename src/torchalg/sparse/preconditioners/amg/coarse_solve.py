"""Coarsest-level direct solve factories for sparse AMG hierarchies.

``torchalg.multigrid``'s cycles (``VCycle``/``WCycle``) are format-agnostic
everywhere except the coarsest-level solve, which they obtain from an injectable
``CoarseSolverFactory`` (see ``torchalg.multigrid.coarse_solve``). The factories here are
the one deliberate, intentional sparse-aware branch in this whole sparse AMG tree: the
coarsest level is small by construction (a ``CoarseSizeLimit`` bounds its rows, a
``LevelCount`` its coarsening steps), so densifying just that one matrix - once, when the hierarchy is prepared, not on
every cycle - for the dense factorization is the correct, narrow adapter, not a violation
of the sparse/dense separation (the sparse tree never imports the dense tree,
enforced by ``tach.toml``). PyTorch has no
sparse-CSR direct-solve path.
"""

from __future__ import annotations

import torch

from torchalg.multigrid.coarse_solve import (
    CoarseSolve,
    lu_coarse_solver,
    pseudo_inverse_coarse_solver,
)


def _densified(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.to_dense() if matrix.is_sparse_csr else matrix


def dense_lu_coarse_solver(matrix: torch.Tensor) -> CoarseSolve:
    """Densify ``matrix`` if sparse, then factor it with a pivoted LU once.

    Cost:
        Setup, ``c`` the order of ``matrix``, ``V = 8`` bytes:
            ``W = 2c^3 / 3``, ``Q = 3Vc^2`` (the densify writes ``Vc^2`` with no flops, then the LU
            moves ``2Vc^2``), ``D = c``, ``L = 2`` and ``S = 1`` (the singularity read).

            Complexity: O(c^3) time, O(c^2) memory (the dense LU factor).

            Roofline: W/Q = c / (3V), compute-bound for ``c`` beyond a few tens.

            Work-depth: W/D = 2c^2 / 3, level-limited: the elimination is a ``c``-step
            chain, each step parallel.
        Apply, per call with ``k`` columns, of the returned ``CoarseSolve``:
            ``W = 2c^2 k`` (two triangular substitutions), ``Q = V(c^2 + 2ck)``, ``D = 2c``, ``L =
            1`` and ``S = 0``.

            Complexity: O(c^2 k) time, O(c k) memory (workspace).

            Roofline: W/Q = 2c^2 k / (V(c^2 + 2ck)), about 0.25 flops per byte at
            ``k = 1`` (memory-bound).

            Work-depth: W/D = c k, sequential in the ``2c`` substitution steps.

    Args:
        matrix (torch.Tensor): Coarsest-level matrix, sparse CSR or dense.

    Returns:
        CoarseSolve: Solves ``matrix @ x = rhs``.
    """
    return lu_coarse_solver(_densified(matrix))


def dense_pseudo_inverse_coarse_solver(matrix: torch.Tensor) -> CoarseSolve:
    """Densify ``matrix`` if sparse, then compute its pseudo-inverse once.

    Used by setup-time stages (adaptive-SA candidate construction, Bootstrap AMG test-vector
    improvement) and the prebuilt presets whose coarse matrix can become singular when
    dropped candidates leave a zero row/column - an LU solve would raise there, which is
    exactly why PyAMG's own default coarse solver is ``'pinv'``.

    Cost:
        Setup, ``c`` the order of ``matrix``, ``V = 8`` bytes:
            ``W = 24c^3`` (textbook coefficient), ``Q = 2Vc^2``, ``D = c``, ``L = O(1)`` and ``S =
            1`` (the branch read): densify, then the inverse. Any block not taken by the Cholesky
            branch takes an SVD pseudo-inverse.

            Breakdown: A symmetric positive definite block of order ``c >= 128`` accepted under
            ``||A||_F ||X||_F < 0.1 / (c eps)`` takes a Cholesky inverse instead, ``W = c^3``, with
            the same ``D``.

            Complexity: O(c^3) time, O(c^2) memory (the stored inverse).

            Roofline: W/Q = c / (2V) Cholesky, about ``12c / V`` SVD, compute-bound
            for ``c`` beyond a few tens.

            Work-depth: W/D = c^2 Cholesky, level-limited (a ``c``-step chain).
        Apply, per call with ``k`` columns:
            a dense matrix product, ``W = 2c^2 k``, ``Q = V(c^2 + 2ck)``, ``D = ceil(log2 c) + 1``,
            ``L = 1`` and ``S = 0``.

            Complexity: O(c^2 k) time, O(c k) memory (workspace).

            Roofline: W/Q = 2c^2 k / (V(c^2 + 2ck)), about 0.25 flops per byte at
            ``k = 1`` (memory-bound).

            Work-depth: W/D = 2c^2 k / (ceil(log2 c) + 1), parallel.

    Args:
        matrix (torch.Tensor): Coarsest-level matrix, sparse CSR or dense.

    Returns:
        CoarseSolve: Applies the cached minimum-norm least-squares inverse.
    """
    return pseudo_inverse_coarse_solver(_densified(matrix))
