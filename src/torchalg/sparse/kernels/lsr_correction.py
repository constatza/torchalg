"""Residual-based "adaptive relaxation" test-vector correction, sparse-CSR sibling.

Sparse-CSR counterpart of
``preconditioners.implementations.amg._least_squares.lsr_correction`` (dense;
kept unmodified for comparison). ``matrix[target_rows] @ test_vectors`` -
sparse-CSR row-fancy-indexing, not reliably supported - is rewritten as
``(matrix @ test_vectors)[target_rows]``: selecting rows of a matrix
product commutes with selecting rows of the left operand, so this is exact,
not an approximation, and avoids sparse row-slicing entirely (``matrix @
test_vectors`` is a plain sparse-dense matmul, fully supported). This is
also already the pattern
``preconditioners.implementations.amg.bootstrap._fit_vectors`` uses at its
own call site today (``(A @ test_vectors)[fine_points]``), not a novel
rewrite.

References:
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2015). Bootstrap
      algebraic multigrid: status report, open problems, and outlook. Numer.
      Math. Theor. Meth. Appl. 8(1), 112-135. arXiv:1406.1819. Cited as
      [STATUS14]: eq. 3.2 (the residual-correction/"adaptive relaxation"
      step, LSR).
"""

from __future__ import annotations

import torch

from torchalg.utils.numerics import ZERO_PIVOT_TOL

from .diagonal import sparse_diagonal


def sparse_lsr_correction(
    test_vectors: torch.Tensor,
    matrix: torch.Tensor,
    target_rows: torch.Tensor,
    product: torch.Tensor | None = None,
) -> torch.Tensor:
    """Residual-based "adaptive relaxation" correction ([STATUS14] eq. 3.2), sparse CSR.

    ``v_i^(kappa) <- v_i^(kappa) - (A v^(kappa))_i / a_ii``, applied only at
    ``target_rows``. Pure function: returns a new tensor, never mutates
    ``test_vectors``.

    Cost:
        ``W = 2 t k``, ``Q = V (2 n k + 3 t k + 2 t)``, ``D = 6``, ``L = 11``, ``S = 0``, for ``t``
        target rows and ``k`` test vectors. The terms are the clone of ``V`` (``2 n k``), the two
        row gathers and the scatter of ``t`` rows, and the diagonal of the targets.

        Breakdown: Added by the callees: ``sparse_diagonal`` (all ``n`` entries) and, when
        ``product`` is not passed, the SpMV ``W = 2 z k``, ``D = ceil(log2 m) + 1``.

        Complexity: ``O(n k + t k)`` time, ``O(n k)`` memory (the corrected copy).

        Roofline: ``W/Q`` is about ``2 t / (V (2 n + 3 t))``, 0.05 flop per byte at
        ``t = n`` (memory-bound).

        Work-depth: ``W/D = t k / 3`` (parallel: rows are independent).

    Args:
        test_vectors (torch.Tensor): Test vectors ``V``, shape ``(n, k)``.
        matrix (torch.Tensor): Sparse CSR matrix ``A``, shape ``(n, n)``.
        target_rows (torch.Tensor): Long tensor of row indices to correct,
            shape ``(t,)``.
        product (torch.Tensor | None): ``matrix @ test_vectors``, shape ``(n, k)``,
            when the caller already holds it; ``None`` computes it here.

    Returns:
        torch.Tensor: New test vectors, shape ``(n, k)``, equal to
        ``test_vectors`` except at ``target_rows``.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR.
    """
    diagonal = sparse_diagonal(matrix)[target_rows]
    diagonal_safe = torch.where(
        diagonal.abs() > ZERO_PIVOT_TOL, diagonal, torch.ones_like(diagonal)
    )
    if product is None:
        product = matrix @ test_vectors
    residual_at_targets = product[target_rows]
    corrected = test_vectors.clone()
    corrected[target_rows] = test_vectors[
        target_rows
    ] - residual_at_targets / diagonal_safe.unsqueeze(1)
    return corrected
