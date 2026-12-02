"""Rounding bound for two floating-point implementations of one algorithm (test-only).

Two implementations of the same algorithm on the same input differ only in the order
they sum: SpGEMM accumulation order (MKL, faer and SciPy each order a row's partial
products differently), BLAS blocking, and the inner products of an Arnoldi or QR step.
A reordered sum of ``n`` terms moves its result by at most about ``n * eps`` relative to
the magnitude of the terms, and a setup that relaxes or solves with a matrix amplifies
such a perturbation by up to that matrix's condition number ``cond``. Hence the bound

    max |ours - ref| <= c * n * eps * cond * max |ref|

with ``c`` the number of chained passes that each add one such perturbation (candidate
relaxation sweeps, the QR of ``fit_candidates``, the prolongator smoothing and the two
Galerkin products per level). A bare absolute tolerance hides which of these drives the
residue, and a problem with a larger ``n`` or a worse ``cond`` would need a new number.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

EPS = float(np.finfo(np.float64).eps)

ROUNDING_FACTOR = 100.0
"""``c``: chained rounding passes of an AMG setup, with margin.

The adaptive SA setup on the four realistic parity problems (Poisson 2D 40^2 and 3D 12^3,
rotated anisotropy and a coefficient jump, 1 and 3 candidates, sparse and dense trees)
peaks at 30 with the finest level's ``cond`` and the fine ``n``."""


def condition_number(matrix: ArrayLike) -> float:
    """2-norm condition number of a symmetric positive semi-definite matrix on its support.

    Rows and columns that are entirely zero carry no value to round (``fit_candidates``
    zeroes the coarse dofs of a locally dependent candidate block), so they are dropped
    before taking ``lambda_max / lambda_min``; a zero matrix has nothing to amplify and
    gets 1.

    Args:
        matrix (ArrayLike): Dense symmetric positive semi-definite matrix.

    Returns:
        float: ``lambda_max / lambda_min`` over the nonzero rows and columns.
    """
    dense = np.asarray(matrix)
    support = np.abs(dense).sum(axis=1) > 0
    if not support.any():
        return 1.0
    eigenvalues = np.linalg.eigvalsh(dense[np.ix_(support, support)])
    return float(eigenvalues[-1] / eigenvalues[0])


def hierarchy_conditions(matrices: list[np.ndarray]) -> list[float]:
    """Per-level ``cond`` for the rounding bound: the largest condition number down to that level.

    A coarse operator inherits the rounding of every finer level it was built from (the
    candidates are relaxed on the fine matrix, and each ``A_l`` is a product through
    ``P_0 ... P_{l-1}``), so level ``l`` is charged the worst ``cond`` of levels ``0..l``.

    Args:
        matrices (list[np.ndarray]): Dense reference level matrices, finest first.

    Returns:
        list[float]: Running maximum of ``condition_number`` over the levels.
    """
    return list(np.maximum.accumulate([condition_number(matrix) for matrix in matrices]))


def assert_within_rounding(
    ours: ArrayLike,
    ref: ArrayLike,
    *,
    n: int,
    cond: float,
    c: float = ROUNDING_FACTOR,
    err_msg: str = "",
) -> None:
    """Assert ``max |ours - ref| <= c * n * eps * cond * max |ref|``.

    Args:
        ours (ArrayLike): torchalg's result.
        ref (ArrayLike): The reference implementation's result, same shape.
        n (int): Problem size (the length of the longest reordered sum).
        cond (float): Condition number amplifying the rounding (``hierarchy_conditions``).
        c (float): Chained rounding passes (``ROUNDING_FACTOR``).
        err_msg (str): Prefix for the failure message.

    Raises:
        AssertionError: If the shapes differ or the difference exceeds the bound.
    """
    ours_array, ref_array = np.asarray(ours), np.asarray(ref)
    assert ours_array.shape == ref_array.shape, (
        f"{err_msg}: shape {ours_array.shape} != {ref_array.shape}"
    )
    bound = c * n * EPS * cond * float(np.abs(ref_array).max(initial=0.0))
    error = float(np.abs(ours_array - ref_array).max(initial=0.0))
    assert error <= bound, (
        f"{err_msg}: max |ours - ref| = {error:.3e} exceeds c*n*eps*cond*max|ref| = {bound:.3e} "
        f"(c={c}, n={n}, cond={cond:.3e})"
    )
