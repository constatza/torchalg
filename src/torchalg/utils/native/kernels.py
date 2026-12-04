"""Kernel wrappers over ``torchalg._rust``: factorizations, strength, smoothing, Krylov.

Includes ``unless_eligible``, the decorator every device registry's ``"cpu"`` kernel carries.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Concatenate, Literal, Protocol, assert_never

import torch
from numpy.typing import NDArray

from torchalg import _rust
from torchalg.utils.native._arrays import _csr, _indices, _view
from torchalg.utils.native.predicates import eligible

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

IC0Breakdown = _rust.IC0Breakdown
"""Raised by ``ic0_factor`` with ``args == (row, pivot)``; a ``ValueError``."""

TriangularSolver = _rust.TriangularSolver
"""A validated, immutable native copy of one CSR triangle; ``deepcopy`` shares it."""

GaussSeidel = _rust.GaussSeidel
"""A validated, immutable native copy of a CSR matrix for symmetric Gauss-Seidel."""


class SweepOrder(StrEnum):
    """The row order of a symmetric Gauss-Seidel iteration.

    The values are the strings the extension takes, so a member passes to it as is.

    Attributes:
        NATURAL: Ascending then descending row order.
        MULTICOLOR: By greedy colour class (``greedy_coloring``), each class's rows
            updated in parallel.
    """

    NATURAL = "natural"
    MULTICOLOR = "multicolor"


type NeighborOrder = Literal["sorted", "stored"]
"""The order standard aggregation's pass 2 walks a node's neighbours in, taking the first
already-aggregated one: ascending column order, required and validated (``"sorted"``), or
each row's columns as stored (``"stored"``)."""


@dataclass(frozen=True, slots=True)
class CsrArrays:
    """CSR row pointer, int64 column indices and values of one native output matrix."""

    crow: torch.Tensor
    col: torch.Tensor
    values: torch.Tensor


@dataclass(frozen=True, slots=True)
class Ic0Arrays:
    """Native IC(0): the lower factor, its transpose's structure and the value permutation."""

    lower: CsrArrays
    upper_crow: torch.Tensor
    upper_col: torch.Tensor
    transpose_perm: torch.Tensor


@dataclass(frozen=True, slots=True)
class Ilu0Arrays:
    """Native ILU(0): combined factor values in storage order and both solve triangles."""

    values: torch.Tensor
    lower: CsrArrays
    upper: CsrArrays


class _Decorator[**P, R](Protocol):
    def __call__[S](
        self, kernel: Callable[Concatenate[torch.Tensor, P], S], /
    ) -> Callable[Concatenate[torch.Tensor, P], R | S]: ...


def unless_eligible[**P, R](
    torch_kernel: Callable[Concatenate[torch.Tensor, P], R],
) -> _Decorator[P, R]:
    """Decorate a device registry's ``"cpu"`` kernel to run ``torch_kernel`` on other operands.

    The kernel runs when its first argument is ``eligible`` (a sparse operand by its
    ``values()``); otherwise ``torch_kernel`` gets the same arguments, so
    float32 operands keep the torch path.

    Args:
        torch_kernel: The torch implementation with the kernel's parameters.

    Returns:
        A decorator that wraps the native kernel.
    """

    def decorate[S](
        kernel: Callable[Concatenate[torch.Tensor, P], S],
    ) -> Callable[Concatenate[torch.Tensor, P], R | S]:
        @functools.wraps(kernel)
        def dispatch(operand: torch.Tensor, /, *args: P.args, **kwargs: P.kwargs) -> R | S:
            values = operand.values() if operand.layout == torch.sparse_csr else operand
            if eligible(values):
                return kernel(operand, *args, **kwargs)
            return torch_kernel(operand, *args, **kwargs)

        return dispatch

    return decorate


def ic0_breakdown_error(row: int, pivot: float) -> ValueError:
    """The IC(0) breakdown error, one message for the torch and native paths.

    Args:
        row: The pivot row that broke down.
        pivot: Its non-positive pivot.

    Returns:
        ValueError: The error to raise.
    """
    return ValueError(
        f"IC(0) breakdown at pivot {row}: diagonal value {pivot} is "
        "non-positive, so no real factor L exists for this matrix "
        "(Saad, Iterative Methods for Sparse Linear Systems, 2nd ed., "
        "Sec. 10.3) - not every SPD matrix admits an IC(0) factorization."
    )


@contextmanager
def ic0_breakdown() -> Iterator[None]:
    """Raise ``ic0_breakdown_error`` in place of the extension's ``IC0Breakdown``.

    Yields:
        None: The block that calls a native IC(0) factorization.

    Raises:
        ValueError: On a non-positive pivot, with the torch path's message.
    """
    try:
        yield
    except IC0Breakdown as breakdown:
        row, pivot = breakdown.args
        raise ic0_breakdown_error(row, pivot) from None


def level_schedule(
    dep_row: torch.Tensor,
    dep_col: torch.Tensor,
    n: int,
    direction: Literal["forward", "backward"],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows by ascending dependency level (stable) and the number of rows per level.

    Cost:
        ``W = 0``, ``I = O(n + d)``, ``Q = 2 d w + 8 (n + lv)``, ``D = n``, ``L = 1``,
        ``S = 0``, for ``d`` strict dependencies, ``lv`` levels and index width ``w``. The
        extension walks the rows once in order, each row's level reading the levels of earlier
        rows (``level(i) = 1 + max level(j)``), then sorts the rows stably by level; nothing in
        it is parallel.

        Complexity: ``O(n + d)`` time, ``O(n)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(n + d)``); not a flop roofline.

        Work-depth: ``I/D = (n + d) / n``, about 1 (a sequential recurrence).

    Args:
        dep_row: Row of each strict dependency, non-decreasing, on the CPU.
        dep_col: Column of each strict dependency; ``dep_row`` is cast to its index dtype.
        n: Matrix dimension.
        direction: ``"forward"`` for ``col < row`` edges, ``"backward"`` for ``col > row``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: int64 ``row_order`` and ``level_sizes``.
    """
    rows = dep_row.to(dep_col.dtype)  # row ids are < n, so they fit any column index dtype
    order, sizes = _rust.level_schedule(_view(rows), _view(dep_col), n, direction)
    return torch.from_numpy(order), torch.from_numpy(sizes)


def depth_neighborhood(
    crow: torch.Tensor, col: torch.Tensor, n: int, depth: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Off-diagonal pattern of the boolean matrix power ``A ** depth`` as CSR indices.

    Cost:
        ``W = 0``, ``I = Σ_rows Σ_{t<d} Σ_{frontier} deg + z_d log2 z_d``,
        ``Q = (n + z) w + 8 n + 8 z_d``, ``D = I_row`` (the integer work of the costliest row),
        ``L = 1``, ``S = 0``, for ``z = nnz``, ``z_d`` the stored size of the reach and depth
        ``d``. Each row expands a deduplicated frontier ``d`` times and sorts its reach; rows
        are independent and run in blocks of 64 on ``torch.get_num_threads()`` threads.

        Complexity: ``O(Σ frontier degrees + z_d log z_d)`` time, ``O(n + z_d)`` memory.

        Roofline: integer-bound (``W = 0``, ``I`` above); not a flop roofline.

        Work-depth: ``I/D = I / I_row`` (parallel across rows; one row is sequential).

    Args:
        crow: CSR row pointer of ``A``, on the CPU.
        col: CSR column indices of ``A`` (strictly ascending per row), same dtype as ``crow``.
        n: Matrix dimension.
        depth: Walk length ``d``; values below 1 act as 1.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: int64 ``crow`` and ``col``, columns ascending.
            Rows run on ``torch.get_num_threads()`` threads; the output is the same on any
            count.
    """
    out_crow, out_col = _rust.depth_neighborhood(
        *_indices(crow, col), n, max(depth, 1), torch.get_num_threads()
    )
    return torch.from_numpy(out_crow), torch.from_numpy(out_col)


def ls_candidates(
    crow: torch.Tensor, col: torch.Tensor, coarse_mask: torch.Tensor, depth: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each fine row's coarse columns of the depth-``depth`` reach, as sorted pairs.

    Cost:
        ``W = 0``, ``I = Σ_{fine rows} Σ_{t<d} Σ_{frontier} deg + z_c log2 z_c``,
        ``Q = (n + z) w + n + 16 z_c``, ``D = I_row``, ``L = 1``, ``S = 0``, for ``z_c``
        returned ``(fine row, coarse column)`` pairs and depth ``d``. Only the fine rows expand,
        in blocks of 64 on ``torch.get_num_threads()`` threads; the coarse rows' reach is never
        stored.

        Complexity: ``O(Σ frontier degrees + z_c log z_c)`` time, ``O(n + z_c)`` memory.

        Roofline: integer-bound (``W = 0``, ``I`` above); not a flop roofline.

        Work-depth: ``I/D = I / I_row`` (parallel across fine rows).

    Args:
        crow: CSR row pointer of ``A``, on the CPU.
        col: CSR column indices of ``A`` (strictly ascending per row), same dtype as ``crow``.
        coarse_mask: Boolean ``(n,)`` coarse mask, on the CPU.
        depth: Walk length ``d``; values below 1 act as 1.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: int64 ``(local_row, col)`` sorted by row then
            column, ``local_row`` the rank of the fine row among the fine rows. Rows run on
            ``torch.get_num_threads()`` threads; the output is the same on any count.
    """
    local_row, out_col = _rust.ls_candidates(
        *_indices(crow, col), _view(coarse_mask), max(depth, 1), torch.get_num_threads()
    )
    return torch.from_numpy(local_row), torch.from_numpy(out_col)


def ic0_factor(crow: torch.Tensor, col: torch.Tensor, values: torch.Tensor, n: int) -> Ic0Arrays:
    """IC(0) factor of the lower triangle of a CSR matrix, with the transpose's structure.

    Cost:
        ``W = Σ_{(i,j)} (2 c_ij + 1) + Σ_i (2 d_i + 2)`` over the lower pattern, with ``c_ij``
        the common columns of rows ``i`` and ``j`` before ``j`` and ``d_i`` the entries of row
        ``i`` before its diagonal, ``Q = z (V + w) + z_L (V + 24) + 16 (n + 1) + (n + 1) w``,
        ``D = W``, ``L = 1``, ``S = 0``, for ``z_L`` lower entries. One sequential pass analyses
        and factors; the transpose structure and its permutation come out of the same call.

        Complexity: ``O(z m)`` time with ``m`` the longest row, ``O(z)`` memory.

        Roofline: ``W/Q`` is below 0.1 flop per byte (memory-bound).

        Work-depth: ``W/D = 1`` (sequential; the level-scheduled torch factorization has
        ``D = lv`` instead).

    Args:
        crow: CSR row pointer, on the CPU.
        col: CSR column indices (strictly ascending per row), same dtype as ``crow``.
        values: float64 stored values.
        n: Matrix dimension.

    Returns:
        Ic0Arrays: The lower factor and its transpose's structure; indices are int64.

    Raises:
        IC0Breakdown: On a non-positive pivot; ``args`` are ``(row, pivot)``.
    """
    lc, lk, lv, uc, uk, perm = map(
        torch.from_numpy, _rust.ic0_factor(*_indices(crow, col), _view(values), n)
    )
    return Ic0Arrays(CsrArrays(lc, lk, lv), uc, uk, perm)


def standard_aggregation(
    crow: torch.Tensor, col: torch.Tensor, n: int, order: NeighborOrder = "sorted"
) -> torch.Tensor:
    """Greedy three-pass aggregate index per node of a strength graph.

    Cost:
        ``W = 0``, ``I = O(n + z)``, ``Q = (n + 1) w + z w + 8 n``, ``D = n``, ``L = 1``,
        ``S = 0``, for ``z`` stored entries of the strength graph. Three sequential passes
        (seed, attach, number); the second reads each unassigned node's neighbours in storage
        order, so the result depends on that order.

        Complexity: ``O(n + z)`` time, ``O(n)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(n + z)``); not a flop roofline.

        Work-depth: ``I/D = (n + z) / n`` (a sequential greedy chain).

    Args:
        crow: CSR row pointer of the strength graph, on the CPU.
        col: CSR column indices, same dtype as ``crow``; strictly ascending per row under
            ``order="sorted"``.
        n: Number of nodes.
        order: The order pass 2 walks each row's neighbours in.

    Returns:
        torch.Tensor: int64 aggregate index per node, ``-1`` for an isolated node.

    Raises:
        ValueError: A row's columns do not ascend under ``order="sorted"``.
    """
    return torch.from_numpy(_rust.standard_aggregation(*_indices(crow, col), n, order))


def dense_ic0_factor(matrix: torch.Tensor) -> torch.Tensor:
    """Dense lower IC(0) factor of a square float64 CPU matrix.

    Cost:
        ``W = Σ_k r_k (r_k + 1)``, at most ``n^3 / 3`` for a full lower pattern,
        ``Q = 2 V n^2``, ``D = W``, ``L = 1``, ``S = 0``, with ``r_k`` the stored entries below
        pivot ``k``: a square root and ``r_k`` scalings per pivot, then one multiply-subtract
        per stored lower pair among them. The factor is a dense ``n x n`` buffer.

        Complexity: ``O(n^3)`` time, ``O(n^2)`` memory.

        Roofline: ``W/Q`` is at most ``n / 48`` flops per byte (compute-bound for a full pattern
        at large ``n``, though one thread).

        Work-depth: ``W/D = 1`` (sequential right-looking loop).

    Args:
        matrix: Dense system matrix ``A``, shape ``(n, n)``.

    Returns:
        torch.Tensor: Lower triangular factor ``L``, shape ``(n, n)``.

    Raises:
        IC0Breakdown: On a non-positive pivot; ``args`` are ``(row, pivot)``.
    """
    return torch.from_numpy(_rust.dense_ic0_factor(_view(matrix)))


def dense_ilu0_factor(matrix: torch.Tensor) -> torch.Tensor:
    """Dense packed ILU(0) factor of a square float64 CPU matrix.

    Cost:
        ``W = Σ_k (r_k + 2 r_k c_k)``, at most ``2 n^3 / 3`` for a full pattern,
        ``Q = 3 V n^2``, ``D = W``, ``L = 1``, ``S = 0``, with ``r_k`` the stored entries below
        pivot ``k`` and ``c_k`` those right of the diagonal in row ``k``: scalings, then one
        multiply-subtract per stored pair. The factor starts as a copy of ``A``.

        Complexity: ``O(n^3)`` time, ``O(n^2)`` memory.

        Roofline: ``W/Q`` is at most ``n / 36`` flops per byte (compute-bound for a full pattern
        at large ``n``, though one thread).

        Work-depth: ``W/D = 1`` (sequential right-looking loop).

    Args:
        matrix: Dense system matrix ``A``, shape ``(n, n)``.

    Returns:
        torch.Tensor: ``L`` (unit diagonal implied) below and ``U`` on and above the diagonal.
    """
    return torch.from_numpy(_rust.dense_ilu0_factor(_view(matrix)))


def bootcmatch_matching(
    crow: torch.Tensor, col: torch.Tensor, values: torch.Tensor, fine_only: torch.Tensor
) -> torch.Tensor:
    """Round-based locally-dominant-edge matching of a CSR weight matrix.

    Cost:
        ``W = 0``, ``I = O(z)``, ``Q = (n + 1) w + z (V + w) + 9 n``, ``D = n``, ``L = 1``,
        ``S = 0``. The extension runs the torch loop's rounds sequentially on a worklist that
        recomputes a vertex only after its target was deactivated, so ``I`` is ``O(z)`` for
        typical graphs and larger only when targets churn (unverified).

        Complexity: ``O(z)`` time, ``O(n + z)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(z)``); not a flop roofline.

        Work-depth: ``I/D = z / n`` (sequential).

    Args:
        crow: CSR row pointer, on the CPU.
        col: CSR column indices, same dtype as ``crow``.
        values: float64 edge weights.
        fine_only: Bool ``(n,)``; ``True`` vertices are never matched.

    Returns:
        torch.Tensor: int64 ``(n,)``; ``match_of[v]`` is ``v``'s partner or ``-1``.
    """
    return torch.from_numpy(
        _rust.bootcmatch_matching(*_indices(crow, col), _view(values), _view(fine_only))
    )


def ilu0_factor(crow: torch.Tensor, col: torch.Tensor, values: torch.Tensor, n: int) -> Ilu0Arrays:
    """ILU(0) of a CSR matrix on its full stored pattern, with both solve triangles.

    Cost:
        ``W = Σ_{(i,k), k<i} (1 + 2 c_ik)`` over the stored strictly-lower entries, with
        ``c_ik`` the stored columns ``j > k`` that rows ``i`` and ``k`` share,
        ``Q = z (2 V + w) + (z + n)(V + 8) + 17 (n + 1) w``, ``D = W``, ``L = 1``, ``S = 0``.
        One sequential pass analyses and factors; the unit-lower and upper triangles come out of
        the same call.

        Complexity: ``O(z m)`` time with ``m`` the longest row, ``O(z)`` memory.

        Roofline: ``W/Q`` is below 0.1 flop per byte (memory-bound).

        Work-depth: ``W/D = 1`` (sequential).

    Args:
        crow: CSR row pointer, on the CPU.
        col: CSR column indices (strictly ascending per row), same dtype as ``crow``.
        values: float64 stored values.
        n: Matrix dimension.

    Returns:
        Ilu0Arrays: The combined factor's values in storage order, then the unit-lower
            (explicit unit diagonal) and upper triangles; indices are int64.

    Raises:
        ValueError: If a row stores no diagonal entry.
    """
    values, lc, lk, lv, uc, uk, uv = map(
        torch.from_numpy, _rust.ilu0_factor(*_indices(crow, col), _view(values), n)
    )
    return Ilu0Arrays(values, CsrArrays(lc, lk, lv), CsrArrays(uc, uk, uv))


def csr_diagonal(
    crow: torch.Tensor, col: torch.Tensor, values: torch.Tensor, n_rows: int, n_cols: int
) -> torch.Tensor:
    """Diagonal of a CSR matrix; a row with no stored diagonal entry reads ``0.0``.

    Cost:
        ``W = n``, ``Q = (n + 1) w + z w + 2 V n``, ``D = z``, ``L = 1``, ``S = 0``: one
        sequential pass adds each stored diagonal entry onto zero (at most ``n`` adds, reading
        values only there).

        Complexity: ``O(z)`` time, ``O(n)`` memory.

        Roofline: ``W/Q`` is about ``1 / (6w + 2V)``, 0.025 flop per byte at ``z = 5 n`` and
        ``w = 4`` (memory-bound).

        Work-depth: ``W/D = n / z`` (sequential).

    Args:
        crow: CSR row pointer, on the CPU.
        col: CSR column indices, same dtype as ``crow``.
        values: float64 stored values.
        n_rows: Number of rows.
        n_cols: Number of columns.

    Returns:
        torch.Tensor: float64 ``(n_rows,)`` diagonal.
    """
    return torch.from_numpy(_rust.csr_diagonal(*_indices(crow, col), _view(values), n_rows, n_cols))


def independent_set(
    measure: torch.Tensor,
    eligible: torch.Tensor,
    fine: torch.Tensor,
    crow: torch.Tensor,
    col: torch.Tensor,
) -> torch.Tensor:
    """Compatible-relaxation independent set: fine-neighbour count plus measure, heaviest first.

    Cost:
        ``W = 0``, ``I = O((n + z) log n)``, ``Q = (n + z) w + 10 n``, ``D = n``, ``L = 1``,
        ``S = 0``. A max-heap yields the heaviest open node each step; selecting a node closes
        its fine neighbours and raises the weight of each open node next to one of them, one
        heap push per raise.

        Complexity: ``O((n + z) log n)`` time, ``O(n + z)`` memory.

        Roofline: integer-bound (``W = 0``, ``I`` above); not a flop roofline.

        Work-depth: ``I/D = (n + z) log n / n`` (a sequential selection chain).

    Args:
        measure: float64 ``(n,)`` candidate measure, on the CPU.
        eligible: Boolean ``(n,)`` candidate mask, on the CPU.
        fine: Boolean ``(n,)`` mask of the current fine points, on the CPU; edges to other
            points are ignored.
        crow: CSR row pointer of the guiding adjacency, on the CPU.
        col: CSR column indices of the adjacency, same dtype as ``crow``.

    Returns:
        torch.Tensor: Boolean ``(n,)`` mask of the selected nodes.
    """
    return torch.from_numpy(
        _rust.independent_set(_view(measure), _view(eligible), _view(fine), *_indices(crow, col))
    )


def _graph(crow: NDArray[Any], col: NDArray[Any]) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.from_numpy(crow), torch.from_numpy(col)


def strength_of_connection(
    crow: torch.Tensor, col: torch.Tensor, values: torch.Tensor, n: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strong off-diagonal pattern ``|a_ij| >= theta sqrt(|a_ii a_jj|)`` of a CSR matrix.

    Cost:
        ``W = 0``, ``I = O(z)``, ``Q = z (V + w) + 2 (n + 1) w + n V + 8 z_s + 8 (n + 1)``,
        ``D = z``, ``L = 1``, ``S = 0``, for ``z_s`` strong entries. One sequential pass tests
        ``|a_ij| >= theta sqrt(|a_ii a_jj|)`` per stored entry (about ``3 z`` flops, counted in
        ``I``).

        Complexity: ``O(z)`` time, ``O(n + z_s)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(z)``); not a flop roofline.

        Work-depth: ``I/D = 1`` (sequential).

    Args:
        crow: CSR row pointer, on the CPU.
        col: CSR column indices (strictly ascending per row), same dtype as ``crow``.
        values: float64 stored values.
        n: Matrix dimension.
        theta: Strength threshold.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: int64 ``crow`` and ``col`` of the strong pattern.
    """
    return _graph(*_rust.strength_of_connection(*_indices(crow, col), _view(values), n, theta))


def node_strength(
    crow: torch.Tensor, col: torch.Tensor, values: torch.Tensor, n: int, theta_sq: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strong node pattern ``a_ij^2 >= theta^2 |a_ii| |a_jj|`` of a one-dof-per-node CSR matrix.

    Cost:
        ``W = 0``, ``I = O(z)``, ``Q = z (V + w) + 2 (n + 1) w + n V + 8 z_s + 8 (n + 1)``,
        ``D = z``, ``L = 1``, ``S = 0``, for ``z_s`` strong entries. One sequential pass tests
        ``a_ij^2 >= theta^2 |a_ii| |a_jj|`` per stored entry (about ``3 z`` flops, counted in
        ``I``).

        Complexity: ``O(z)`` time, ``O(n + z_s)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(z)``); not a flop roofline.

        Work-depth: ``I/D = 1`` (sequential).

    Args:
        crow: CSR row pointer, on the CPU.
        col: CSR column indices (strictly ascending per row), same dtype as ``crow``.
        values: float64 stored values.
        n: Matrix dimension.
        theta_sq: ``theta ** 2``, computed by the caller so both paths share its rounding.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: int64 ``crow`` and ``col`` of the strong pattern.
    """
    return _graph(*_rust.node_strength(*_indices(crow, col), _view(values), n, theta_sq))


def strength_aggregation(
    crow: torch.Tensor, col: torch.Tensor, values: torch.Tensor, n: int, theta: float
) -> torch.Tensor:
    """Aggregate index per node of the strength graph of a CSR matrix, graph never built.

    Cost:
        ``W = 0``, ``I = O(z)``, ``Q = z (V + w) + 2 (n + 1) w + n V + 8 n``, ``D = n``,
        ``L = 1``, ``S = 0``. The strength test of ``strength_of_connection`` is re-evaluated at
        each of the three aggregation passes (about three tests per entry, unverified) instead
        of storing the graph, which saves the ``O(z_s)`` graph write and read.

        Complexity: ``O(z)`` time, ``O(n)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(z)``); not a flop roofline.

        Work-depth: ``I/D = z / n`` (sequential greedy chain).

    Args:
        crow: CSR row pointer, on the CPU.
        col: CSR column indices (strictly ascending per row), same dtype as ``crow``.
        values: float64 stored values.
        n: Matrix dimension.
        theta: Strength threshold.

    Returns:
        torch.Tensor: int64 aggregate index per node, ``-1`` for an isolated node.
    """
    return torch.from_numpy(
        _rust.strength_aggregation(*_indices(crow, col), _view(values), n, theta)
    )


def triangular_solver(
    triangle: torch.Tensor, direction: Literal["forward", "backward"]
) -> TriangularSolver:
    """Native copy of a CSR triangle that stores every diagonal entry.

    Cost:
        ``W = 0``, ``I = O(z_T)``, ``Q = 2 z_T (V + w) + 2 (n + 1) w``, ``D = n``, ``L = 1``,
        ``S = 0``, for the triangle's ``z_T`` entries: one sequential pass validates the
        structure (every diagonal stored at the row's end for a lower triangle, its start for an
        upper one) while copying it. The level schedule of the solve is built lazily at the
        first solve that could split it.

        Complexity: ``O(z_T)`` time, ``O(z_T)`` memory (the copy).

        Roofline: integer-bound (``W = 0``, ``I = O(z_T)``); not a flop roofline.

        Work-depth: ``I/D = z_T / n`` (sequential).

    Args:
        triangle: float64 sparse CSR lower (``"forward"``) or upper (``"backward"``)
            triangle on the CPU, columns strictly ascending per row.
        direction: Which half ``triangle`` holds.

    Returns:
        TriangularSolver: A handle owning its own copy of the structure and values.

    Raises:
        ValueError: If the CSR is invalid or a row does not store its diagonal.
    """
    return _rust.triangular_solver(
        *_indices(triangle.crow_indices(), triangle.col_indices()),
        _view(triangle.values()),
        triangle.shape[0],
        direction,
    )


def triangular_solve(solver: TriangularSolver, rhs: torch.Tensor) -> torch.Tensor:
    """Solve ``T x = rhs`` for every column of ``rhs``.

    Cost:
        ``W = 2 z_T k``, ``Q = z_T (V + w) + (n + 1) w + 4 V n k``, ``D = n``, ``L = 1``, ``S = 0``,
        for the triangle's ``z_T`` entries and ``k`` columns: each row is one dot over its stored
        entries (faer's expression), the block copied into a work array and back (``4 V n k``). Rows
        resolve in sequence.

        Breakdown: When the dependency levels are wide (mean width at least 4096 rows), the pool has
        more than one thread and the schedule is built, the rows of each level run in parallel and
        ``D = lv`` levels.

        Complexity: ``O(z_T k)`` time, ``O(n k)`` workspace.

        Roofline: ``W/Q`` is about 0.08 flop per byte at ``k = 1``, ``w = 4`` and ``z_T = 3n``
        (5-point stencil), approaching ``2 / (V + w) = 0.17`` as ``z_T / n`` grows, since the
        work-array copy adds ``4 V n k`` (memory-bound).

        Work-depth: ``W/D = 2 z_T k / n`` (sequential rows), ``2 z_T k / lv`` on the
        level-parallel path.

    Args:
        solver: Handle from ``triangular_solver``.
        rhs: float64 right-hand sides, shape ``(n, k)``.

    Returns:
        torch.Tensor: The solution, shape ``(n, k)``.
    """
    return torch.from_numpy(solver.solve(_view(rhs)))


def _order_name(order: SweepOrder) -> Literal["natural", "multicolor"]:
    """The literal the extension's ``gauss_seidel`` takes for ``order``."""
    match order:
        case SweepOrder.NATURAL:
            return "natural"
        case SweepOrder.MULTICOLOR:
            return "multicolor"
        case _:
            assert_never(order)


def gauss_seidel(
    matrix: torch.Tensor, zero_pivot_tol: float, order: SweepOrder = SweepOrder.NATURAL
) -> GaussSeidel:
    """Native copy of a square CSR matrix for symmetric Gauss-Seidel sweeps.

    Cost:
        ``W = 0``, ``I = O(z)``, ``Q = 2 z (V + w) + 3 (n + 1) w``, ``D = n``, ``L = 1``,
        ``S = 0``: one sequential pass validates and copies the matrix, splits each row at its
        diagonal and, for the level schedule of the sweeps, scans the dependency chains once.
        ``SweepOrder.MULTICOLOR`` adds the greedy colouring (``I = O(z)``, sequential) and
        stores each row in sweep order.

        Complexity: ``O(z)`` time, ``O(z)`` memory (the copy).

        Roofline: integer-bound (``W = 0``, ``I = O(z)``); not a flop roofline.

        Work-depth: ``I/D = z / n`` (sequential).

    Args:
        matrix: float64 sparse CSR matrix on the CPU, columns strictly ascending per row.
        zero_pivot_tol: A row whose diagonal is missing or at most this in magnitude
            freezes to its target.
        order: The row order of each symmetric iteration.

    Returns:
        GaussSeidel: A handle owning its own copy of the structure and values.

    Raises:
        ValueError: If the CSR is invalid.
    """
    return _rust.gauss_seidel(
        *_indices(matrix.crow_indices(), matrix.col_indices()),
        _view(matrix.values()),
        matrix.shape[0],
        zero_pivot_tol,
        _order_name(order),
    )


def greedy_coloring(matrix: torch.Tensor) -> torch.Tensor:
    """The greedy colour of each row of a square sparse CSR pattern, on any device.

    Rows ``i`` and ``j`` share no colour when ``a_ij`` or ``a_ji`` is stored; each row in
    ascending order takes the smallest colour its coloured neighbours leave free. Only the
    indices cross, copied to the host when ``matrix`` lives elsewhere.

    Cost:
        ``W = 0``, ``I = O(z)``, ``Q = 3 z w + 3 (n + 1) w + 8 n``, ``D = n``, ``L = 1``, ``S = 2``
        (the two index copies to the host; none on the CPU). The transposed pattern is built by
        counting (``O(z)``), then each row in ascending order takes the smallest colour its coloured
        neighbours leave free. The colour count is at most one more than the largest degree.

        Complexity: ``O(z)`` time, ``O(n + z)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(z)``); not a flop roofline.

        Work-depth: ``I/D = z / n`` (sequential greedy chain).

    Args:
        matrix: Square sparse CSR matrix.

    Returns:
        torch.Tensor: int64 colours, shape ``(n,)``, on the host.

    Raises:
        ValueError: If the CSR is invalid.
    """
    crow, col = _indices(matrix.crow_indices().cpu(), matrix.col_indices().cpu())
    return torch.from_numpy(_rust.greedy_coloring(crow, col, matrix.shape[0]))


def gauss_seidel_smooth(
    handle: GaussSeidel,
    rhs: torch.Tensor,
    x: torch.Tensor | None,
    steps: int,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """``steps`` symmetric Gauss-Seidel iterations from ``x`` on ``torch.get_num_threads()`` threads.

    ``x`` of ``None`` starts from zero. The rows of one colour class (``"multicolor"``),
    or of one wide dependency level, update in parallel; the result does not depend on
    the thread count.

    Cost:
        ``W = steps (2 (z + n) + 5 n) k`` plus ``(z - n) k`` once for a nonzero start, ``Q = steps
        (z + n)(V + w) + O(V n k)``, ``D = steps (lv_f + lv_b)``, ``L = 1``, ``S = 0`` (unverified:
        the per-iteration terms are the solve-time smoother of ``cost-model.md``), for ``k`` columns
        and ``lv_f``, ``lv_b`` the dependency levels of the two triangles.

        Breakdown: Natural order is a sequential recurrence, ``D = 2 n steps``. When both schedules
        are wide (mean width at least 4096 rows) and the pool has more than one thread, each level's
        rows run in parallel; with the multicolour order each colour class is one parallel step and
        ``D = 2 steps c_g`` for ``c_g`` colours, whatever the level widths.

        Complexity: ``O(steps (z + n) k)`` time, ``O(n k)`` workspace.

        Roofline: ``W/Q`` is about 0.17 flop per byte at ``k = 1`` (memory-bound).

        Work-depth: ``W/D = (2 (z + n) + 5 n) k / (lv_f + lv_b)`` per iteration (level-limited
        in natural order, parallel in colour classes for multicolour).

    Args:
        handle: Handle from ``gauss_seidel``.
        rhs: float64 right-hand sides, shape ``(n, k)``.
        x: float64 iterate, shape ``(n, k)``, not modified; ``None`` starts from zero
            and skips the first ``U x`` product.
        steps: Number of symmetric iterations.
        active: Boolean ``(n,)`` mask of the updatable rows; ``None`` updates every row.

    Returns:
        torch.Tensor: The iterate, shape ``(n, k)``.
    """
    start = None if x is None else _view(x)
    mask = None if active is None else _view(active)
    return torch.from_numpy(handle.smooth(_view(rhs), start, steps, mask, torch.get_num_threads()))


def arnoldi(
    matrix: torch.Tensor, first: torch.Tensor, steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``steps`` Arnoldi steps on ``torch.get_num_threads()`` threads, modified Gram-Schmidt.

    Cost:
        ``W = 2 z m + 2 n m (m + 1) + 5 n m``,
        ``Q = m (z (V + w) + (n + 1) w + 2 V n) + 2 V n m (m + 1)``,
        ``D = m (m + 1) / 2 (ceil(log2 n) + 1)``, ``L = 1``, ``S = 0``, for ``m = steps`` Krylov
        steps: one SpMV per step plus modified Gram-Schmidt against the growing basis (a dot and
        an axpy per basis vector). The SpMV rows, the chunked dots and the vector updates run on
        ``torch.get_num_threads()`` threads; the projections against successive basis vectors
        are sequential, which sets the depth. The host eigensolve of the Hessenberg matrix is
        not included.

        Complexity: ``O(m (z + n m))`` time, ``O(n m)`` memory (the basis).

        Roofline: ``W/Q`` is below 0.2 flop per byte (memory-bound).

        Work-depth: ``W/D = (2 z + 2 n (m + 1) + 5 n) / ((m + 1) / 2 (ceil(log2 n) + 1))``,
        large per step and bounded by the ``m^2`` projection chain.

    Args:
        matrix: Square float64 CSR matrix with int32 or int64 indices.
        first: float64 unit start vector, shape ``(n,)``.
        steps: Krylov dimension.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The basis, shape ``(steps + 1, n)``, one vector
            per row, and the Hessenberg matrix, shape ``(steps + 1, steps)``.

    Raises:
        ValueError: If the CSR is invalid, ``matrix`` is not square or ``first`` does not
            have one entry per row.
    """
    basis, hessenberg = _rust.arnoldi(_csr(matrix), _view(first), steps, torch.get_num_threads())
    return (
        torch.from_numpy(basis).view(steps + 1, matrix.shape[0]),
        torch.from_numpy(hessenberg).view(steps + 1, steps),
    )
