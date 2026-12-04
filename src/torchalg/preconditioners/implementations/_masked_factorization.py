"""Dense masked incomplete-factorization kernels (ILU(0), IC(0)).

Pure functions with no preconditioner-class state: given a dense system
matrix, each returns a dense factor (or combined ``L``/``U`` factor) tensor
that only fills in entries where ``A`` was already non-zero — the "0" in
ILU(0)/IC(0) — mirroring the reference's `scipy.sparse.linalg.spilu`-backed
ILU and numba-JIT IC(0) kernels without any sparse or JIT machinery.

Isolated here, separate from the ``Preconditioner`` classes that call them
(``ilu.py``, ``ic0.py``), per the project's helpers-isolated-in-their-own-file
convention: the classes stay declarative orchestration; the elimination
loops (inherently branchy - "only touch entries in the original sparsity
pattern") live here.

References:
    - Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed.,
      Algorithm 10.4 (ILU(0), IKJ variant, no pivoting - natural ordering).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import torch

from torchalg.execution import dispatch
from torchalg.utils import native

type DenseFactorization = Callable[[torch.Tensor], torch.Tensor]
"""Factors a dense ``(n, n)`` matrix into one dense factor tensor."""


def _indices_per_row(pattern: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Split a boolean ``(n, n)`` pattern into per-row column-index tensors.

    One ``nonzero`` and one host transfer of the ``n`` row counts for the whole
    pattern, so the elimination loops below index with ready-made views and
    never synchronize per pivot.
    """
    counts = pattern.sum(dim=1).tolist()
    columns = pattern.nonzero()[:, 1]
    return torch.split(columns, counts)


def _torch_ilu0(matrix: torch.Tensor) -> torch.Tensor:
    """Compute a dense ILU(0) factorization: combined ``L``/``U`` factors.

    Standard Doolittle-style Gaussian elimination without pivoting (natural
    ordering), restricted to ``matrix``'s original non-zero pattern: any
    entry that would fill in outside that pattern is simply never written,
    which is exactly the "incomplete" in ILU(0) (Saad Algorithm 10.4, IKJ
    variant).

    The result packs both factors into a single ``(n, n)`` tensor: the
    strictly-lower part is ``L`` (with an implicit unit diagonal), and the
    upper part (including the diagonal) is ``U``.

    Evaluated right-looking (KJI order, the form ``dense_ic0`` uses): at
    pivot ``k`` the stored entries of column ``k`` below the diagonal are
    scaled by the pivot, then one masked rank-1 update
    ``F[i, j] -= L[i, k] * U[k, j]`` is applied to the block spanned by those
    rows and by the stored entries of row ``k`` right of the diagonal. Every
    entry receives the same updates, in the same order and with the same
    operands, as the scalar IKJ triple loop, so results are bit-identical;
    only the structurally zero ``i, j`` pairs are never visited, which makes
    the cost ``O(sum_k nnz(L[:, k]) * nnz(U[k, :]))`` instead of
    ``O(n^3)`` Python-level scalar steps. (Entries outside the pattern are
    exactly zero, so skipping them only differs from the scalar loop on
    breakdown inputs where a zero pivot already produced ``inf``/``nan``.)

    Cost:
        See ``dense_ilu0`` (this is its executed torch path). ``r_k`` and ``c_k`` are the
        stored entries of column ``k`` below and of row ``k`` right of the diagonal:
        ``W = 2n^2 + sum_k (r_k + 2 r_k c_k)`` (the two pattern splits' row counts, each a
        reduction over all ``n^2`` entries; then per pivot the column scale, outer product
        and subtraction), ``Q = 8Vn^2 + 6V sum_k r_k c_k`` (the ``n^2`` clone and pattern
        scans, then the gathers, outer product, mask and scatter per pivot),
        ``D = 8n`` (the ``n - 1`` pivots are a dependent chain of about eight kernels
        each), ``L = 11n`` (one host-driven step per pivot) and ``S = 4`` (the row counts
        and the ``nonzero`` of each of the two pattern splits; there is no pivot check).

        Complexity: O(n^2 + sum_k r_k c_k) time, O(n^2) memory.

        Roofline: W/Q is below 0.1 flop per byte for a sparse pattern (memory-bound).

        Work-depth: W/D = W / 8n, launch-bound: ``L`` and ``D`` grow with ``n``, not with
        the pattern.

    Args:
        matrix (torch.Tensor): Dense system matrix ``A``, shape ``(n, n)``.

    Returns:
        torch.Tensor: Combined ``L``/``U`` factor tensor, shape ``(n, n)``.
    """
    n = matrix.shape[0]
    mask = matrix != 0
    factors = matrix.clone()
    rows_below = _indices_per_row(mask.tril(-1).T)
    columns_right = _indices_per_row(mask.triu(1))
    for k in range(n - 1):
        rows, columns = rows_below[k], columns_right[k]
        if rows.numel() == 0:
            continue
        lower_column = factors[rows, k] / factors[k, k]
        factors[rows, k] = lower_column
        if columns.numel() == 0:
            continue
        block = (rows.unsqueeze(1), columns.unsqueeze(0))
        update = torch.outer(lower_column, factors[k, columns])
        update.masked_fill_(~mask[block], 0)
        factors[block] -= update
    return factors


def ic0_sparsity_mask(matrix: torch.Tensor) -> torch.Tensor:
    """Compute IC(0)'s target sparsity pattern without factorizing.

    This is the structural half of ``dense_ic0``, split out because it
    answers "which entries does IC(0) keep?" on its own:
    the pattern is fixed by ``matrix`` alone (an ``&`` of
    two boolean tensors), before any elimination, square root, or pivot
    check runs. Checking it directly is ``O(n^2)`` with no loop and no
    breakdown risk, versus ``dense_ic0``'s ``O(n^3)`` elimination that can
    raise ``ValueError`` on an indefinite pivot - a question about pattern
    shouldn't have to survive numerics to get answered.

    Cost:
        ``V = 8`` bytes per ``float64``: ``W = n^2`` (the absolute value of every entry),
        ``Q = Vn^2 + n^2`` (read ``A`` once, write the mask), ``D = 3`` (absolute value,
        comparison, ``&``), ``L = 6`` and ``S = 0``.

        Breakdown: executed, the three ``n x n`` kernels are unfused, so the traffic is
        ``Q = 3Vn^2 + 5n^2`` (the ``n x n`` triangle mask and the ``|A|`` temporary are
        written and read back); the two ``arange`` launches are ``O(n)``.

        Complexity: O(n^2) time, O(n^2) memory (the mask).

        Roofline: W/Q = 1/(V + 1) = 0.11 flop per byte (memory-bound); the scan is the
        term that dominates the dense setup of a sparse pattern.

        Work-depth: W/D = n^2 / 3, fully parallel.

    Args:
        matrix (torch.Tensor): Symmetric positive-definite system matrix
            ``A``, shape ``(n, n)``.

    Returns:
        torch.Tensor: Boolean mask, shape ``(n, n)``, true where the IC(0)
            factor is allowed to be non-zero (lower triangle, ``|A_ij| >
            0``; NaN is not pattern).
    """
    n = matrix.shape[0]
    row_index = torch.arange(n, device=matrix.device).unsqueeze(1)
    col_index = torch.arange(n, device=matrix.device).unsqueeze(0)
    lower_triangle = row_index >= col_index
    return lower_triangle & (matrix.abs() > 0)


def _torch_ic0(matrix: torch.Tensor) -> torch.Tensor:
    """Compute a dense zero-fill incomplete Cholesky (IC(0)) factor ``L``.

    For a symmetric positive-definite ``matrix``, computes a lower
    triangular ``L`` such that ``L @ L.T`` approximates ``matrix``, where
    ``L`` keeps the same sparsity pattern as the lower triangle of
    ``matrix`` (zero entries are never filled in).

    Right-looking Cholesky-Crout: at each step ``k``, the stored entries
    of column ``k`` below the diagonal are scaled by the (square-rooted)
    pivot, then the rank-1 update ``L[i, j] -= L[i, k] * L[j, k]`` is applied
    as one masked outer product on the block spanned by those rows. Entries
    outside the original sparsity pattern are exactly zero from the initial
    mask and are never visited, so the cost per pivot is
    ``O(nnz(L[:, k])^2)`` instead of the trailing block's ``O((n-k)^2)``;
    the per-row index lists come from a single ``nonzero`` up front. The
    remaining ``(i, j)``-in-pattern condition is applied by masking the
    block (in place with ``masked_fill_``, on the outer product's own
    buffer) before subtracting. Same elimination order and operands as a
    scalar IKJ loop, so results are bit-identical.

    The positive-pivot check runs once after the loop (see
    ``_raise_on_breakdown``) rather than synchronizing with the device at
    every pivot.

    Cost:
        See ``dense_ic0`` (this is its executed torch path). ``b_k`` is the number of
        pattern entries of column ``k`` below the diagonal:
        ``W = 2n^2 + sum_k (2 b_k^2 + b_k + 1)`` (the pattern scan's absolute value and row
        count over all ``n^2`` entries; then per pivot the outer product and subtraction over
        the whole ``b_k x b_k`` block, of which the mask keeps the lower half, the column
        scale and the square root), ``Q = 10Vn^2 + 6V sum_k b_k^2`` (the ``n^2`` pattern
        scan, then a gather, the outer product, the mask, the block gather and the block
        scatter per pivot), ``D = 8n`` (the pivots are a dependent chain of about eight
        kernels each), ``L = 13n`` (one host-driven step per pivot, three for a pivot with
        no stored rows below) and ``S = 3`` (the row counts and the ``nonzero`` of the
        pattern split, and the single positive-pivot read after the loop).

        Complexity: O(n^2 + sum_k b_k^2) time, O(n^2) memory.

        Roofline: W/Q is below 0.1 flop per byte for a sparse pattern (memory-bound).

        Work-depth: W/D = W / 8n, launch-bound: ``L`` and ``D`` grow with ``n``, not with
        the pattern.

    Args:
        matrix (torch.Tensor): Symmetric positive-definite system matrix
            ``A``, shape ``(n, n)``.

    Returns:
        torch.Tensor: Lower triangular incomplete Cholesky factor ``L``,
            shape ``(n, n)``.
    """
    n = matrix.shape[0]
    sparsity_mask = ic0_sparsity_mask(matrix)
    rows_below = _indices_per_row(sparsity_mask.tril(-1).T)

    factor = torch.where(sparsity_mask, torch.tril(matrix), torch.zeros_like(matrix))
    pivots = torch.empty(n, dtype=matrix.dtype, device=matrix.device)

    for k in range(n):
        pivot = factor[k, k]
        pivots[k] = pivot
        diagonal = torch.sqrt(pivot)
        factor[k, k] = diagonal
        rows = rows_below[k]
        if rows.numel() == 0:
            continue

        column = factor[rows, k] / diagonal
        factor[rows, k] = column

        block = (rows.unsqueeze(1), rows.unsqueeze(0))
        update = torch.outer(column, column)
        update.masked_fill_(~sparsity_mask[block], 0)
        factor[block] -= update

    _raise_on_breakdown(pivots)
    return factor


def _raise_on_breakdown(pivots: torch.Tensor) -> None:
    """Raise ``ValueError`` at the first non-positive IC(0) pivot, in one host read.

    A non-positive pivot makes ``sqrt`` return ``nan`` (or ``0``) and the
    elimination simply carries on with garbage, so the check can wait for the
    end of the loop instead of synchronizing with the device at every pivot.
    The first offending index and its value are unaffected: every pivot before
    it was computed from valid data. A ``nan`` pivot (``nan`` input) is not
    flagged, matching the earlier per-pivot test ``pivot <= 0``.
    """
    non_positive = pivots <= 0
    if not bool(non_positive.any()):
        return
    k = int(non_positive.nonzero()[0])
    raise native.ic0_breakdown_error(k, pivots[k].item())


@native.unless_eligible(_torch_ic0)
def _native_ic0(matrix: torch.Tensor) -> torch.Tensor:
    """Rust IC(0) for float64, else the torch path.

    Cost:
        ``b_k`` the pattern entries of column ``k`` below the diagonal, ``V = 8`` bytes per
        ``float64``: ``W = sum_k b_k^2`` (``sum_k b_k^2 / 2`` multiply-subtracts over the
        lower pattern, one per masked entry per pivot, the same work as ``_torch_ic0``
        without its per-pivot dispatches), ``Q = 2Vn^2`` (read ``A``, write the dense
        ``L``), ``D = n`` (pivots in order on one thread: the extension runs no rayon, so the
        whole ``W`` is the depth), ``L = 1`` extension call and ``S = 0``. The inner loop
        also tests pattern membership for all ``sum_k b_k^2 / 2`` pairs, an integer cost.

        Complexity: O(n^2 + sum_k b_k^2) time, O(n^2) memory.

        Roofline: W/Q = sum_k b_k^2 / (2V n^2), far below 0.1 flop per byte for a sparse
        pattern (memory-bound).

        Work-depth: W/D = W / n, sequential: one core.

    Args:
        matrix (torch.Tensor): Symmetric positive-definite CPU matrix, shape ``(n, n)``.

    Returns:
        torch.Tensor: Lower triangular factor ``L``, shape ``(n, n)``.

    Raises:
        ValueError: On a non-positive pivot (IC(0) breakdown).
    """
    with native.ic0_breakdown():
        return native.dense_ic0_factor(matrix)


@native.unless_eligible(_torch_ilu0)
def _native_ilu0(matrix: torch.Tensor) -> torch.Tensor:
    """Rust ILU(0) for float64, else the torch path.

    Cost:
        ``r_k`` and ``c_k`` the stored entries of column ``k`` below and of row ``k`` right
        of the diagonal, ``V = 8`` bytes per ``float64``: ``W = 2 sum_k r_k c_k + sum_k r_k``
        (one multiply-subtract per masked entry per pivot plus the column scale, the same
        work as ``_torch_ilu0`` without its per-pivot dispatches), ``Q = 2Vn^2`` (read
        ``A``, write the packed factor), ``D = n`` (pivots in order on one thread: the
        extension runs no rayon, so the whole ``W`` is the depth), ``L = 1`` extension call
        and ``S = 0``.

        Complexity: O(n^2 + sum_k r_k c_k) time, O(n^2) memory.

        Roofline: W/Q = (2 sum_k r_k c_k + sum_k r_k) / (2V n^2), far below 0.1 flop per
        byte for a sparse pattern (memory-bound).

        Work-depth: W/D = W / n, sequential: one core.

    Args:
        matrix (torch.Tensor): Dense CPU system matrix, shape ``(n, n)``.

    Returns:
        torch.Tensor: Combined ``L``/``U`` factor, shape ``(n, n)``.
    """
    return native.dense_ilu0_factor(matrix)


DENSE_IC0_BY_DEVICE: Mapping[str, DenseFactorization] = MappingProxyType({"cpu": _native_ic0})
"""Device type to dense IC(0); unlisted devices run the torch path."""

DENSE_ILU0_BY_DEVICE: Mapping[str, DenseFactorization] = MappingProxyType({"cpu": _native_ilu0})
"""Device type to dense ILU(0); unlisted devices run the torch path."""


def dense_ic0(matrix: torch.Tensor) -> torch.Tensor:
    """Compute a dense zero-fill incomplete Cholesky (IC(0)) factor ``L``.

    CPU float64 matrices run the Rust kernel; every other case runs the
    torch elimination (``_torch_ic0``), which is also the oracle the native result matches.

    Cost:
        ``c_ij`` the common earlier columns of rows ``i`` and ``j``, ``d_i`` the
        strictly-lower entries of row ``i``, ``lv_f`` the levels of the factorization's
        dependency DAG (rows of one level are independent; Anderson and Saad 1989), the
        sparse twin's symbols, ``V = 8`` bytes per ``float64``:
        ``W = sum_{(i,j)} (2 c_ij + 1) + sum_i (2 d_i + 2)``, ``Q = 2Vn^2`` (read the dense
        ``A``, write the dense ``L``: the format, not the pattern, sets the traffic),
        ``D = lv_f``, ``L = 1`` and ``S = 1`` (the breakdown flag) for a fused kernel.

        Breakdown: executed, float64 on the CPU runs ``_native_ic0`` (depth ``n``, one launch,
        no host sync, single-threaded); otherwise ``_torch_ic0`` (depth ``8n``, ``13n``
        launches, 3 host syncs, plus an ``n^2`` pattern scan in work and bytes).

        Complexity: O(n^2 + sum_i d_i^2) time, O(n^2) memory.

        Roofline: W/Q = (2 c + 3) z_L / (2V n^2) flop per byte, ``c`` the mean ``c_ij``, far
        below 0.1 for a sparse pattern (memory-bound: the ``n^2`` traffic dominates).

        Work-depth: W/D = W / lv_f, level-limited; the executed paths run ``D = n`` or
        ``8n``.

    Args:
        matrix (torch.Tensor): Symmetric positive-definite system matrix ``A``, shape
            ``(n, n)``.

    Returns:
        torch.Tensor: Lower triangular incomplete Cholesky factor ``L``, shape ``(n, n)``.

    Raises:
        ValueError: On a non-positive pivot (IC(0) breakdown).
    """
    return dispatch(DENSE_IC0_BY_DEVICE, matrix.device, _torch_ic0)(matrix)


def dense_ilu0(matrix: torch.Tensor) -> torch.Tensor:
    """Compute a dense ILU(0) factorization: combined ``L``/``U`` factors.

    CPU float64 matrices run the Rust kernel; every other case runs the
    torch elimination (``_torch_ilu0``), which is also the oracle the native result matches.

    Cost:
        ``z = nnz(A)``, ``lv_f`` the levels of the forward dependency DAG (rows of one level
        are independent; Anderson and Saad 1989), ``V = 8`` bytes per ``float64``:
        ``W = 2 sum_{(i,j)} |{k < min(i, j) : (i,k), (k,j) in pattern}| + nnz(L)``,
        ``Q = 2Vn^2`` (read the dense ``A``, write the packed factor: the format, not the
        pattern, sets the traffic), ``D = lv_f``, ``L = 1`` and ``S = 0`` for a fused kernel.

        Breakdown: executed, float64 on the CPU runs ``_native_ilu0`` (depth ``n``, one
        launch, single-threaded); otherwise ``_torch_ilu0`` (depth ``8n``, ``11n`` launches,
        4 host syncs, plus an ``n^2`` pattern scan in work and bytes).

        Complexity: O(n^2 + sum_k r_k c_k) time, O(n^2) memory, with ``r_k`` and ``c_k``
        the stored entries of column ``k`` below and of row ``k`` right of the diagonal.

        Roofline: W/Q = W / (2V n^2), far below 0.1 flop per byte for a sparse pattern
        (memory-bound: the ``n^2`` traffic dominates).

        Work-depth: W/D = W / lv_f, level-limited; the executed paths run ``D = n`` or
        ``8n``.

    Args:
        matrix (torch.Tensor): Dense system matrix ``A``, shape ``(n, n)``.

    Returns:
        torch.Tensor: Combined ``L``/``U`` factor tensor, shape ``(n, n)``.
    """
    return dispatch(DENSE_ILU0_BY_DEVICE, matrix.device, _torch_ilu0)(matrix)
