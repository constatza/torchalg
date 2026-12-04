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
