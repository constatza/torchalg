"""Plain-numpy ILU(0) reference, independent of ``torchalg`` and scipy's ``spilu``."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def ilu0_reference(matrix: NDArray) -> tuple[NDArray, NDArray]:
    """Return ``(L, U)`` of the IKJ ILU(0) of ``matrix`` (Saad, Alg. 10.4).

    ``L`` is unit lower triangular. Updates touch only entries in the sparsity
    pattern of ``matrix``, so fill outside it is dropped.
    """
    n = matrix.shape[0]
    pattern = matrix != 0
    factors = matrix.astype(np.float64, copy=True)
    for i in range(1, n):
        for k in range(i):
            if not pattern[i, k]:
                continue
            factors[i, k] /= factors[k, k]
            for j in range(k + 1, n):
                if pattern[i, j]:
                    factors[i, j] -= factors[i, k] * factors[k, j]
    return np.tril(factors, -1) + np.eye(n), np.triu(factors)
