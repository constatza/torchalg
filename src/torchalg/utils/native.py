"""The only Python module importing ``torchalg._rust``: tensor in, tensor out.

Native kernels run from the ``"cpu"`` entry of an operation's device registry. Inputs
cross as ``tensor.detach().contiguous().numpy()`` views (``detach`` because ``.numpy()``
refuses a tensor that requires grad even under ``no_grad``); outputs come back through
``torch.from_numpy`` without a copy.

Those views share the tensors' memory and the kernels read them with the GIL released,
so no other thread may write a tensor in place while a call that received it runs.
Copying every input would lift the rule but add a full pass to every hot-path call.
Prepared handles (``TriangularSolver``, ``GaussSeidel``, ``Multigrid``) hold their own
copies and are unaffected.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Concatenate, Literal, Protocol

import torch
from numpy.typing import NDArray

from torchalg import _rust
from torchalg.utils.csr_index import INT32_INDEX_LIMIT, compact_csr_indices

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

IC0Breakdown = _rust.IC0Breakdown
"""Raised by ``ic0_factor`` with ``args == (row, pivot)``; a ``ValueError``."""

TriangularSolver = _rust.TriangularSolver
"""A validated, immutable native copy of one CSR triangle; ``deepcopy`` shares it."""

GaussSeidel = _rust.GaussSeidel
"""A validated, immutable native copy of a CSR matrix for symmetric Gauss-Seidel."""

type SweepOrder = Literal["natural", "multicolor"]
"""The row order of a symmetric Gauss-Seidel iteration: ascending then descending
(``"natural"``), or by greedy colour class, each class's rows updated in parallel
(``"multicolor"``, ``greedy_coloring``)."""

type NeighborOrder = Literal["sorted", "stored"]
"""The order standard aggregation's pass 2 walks a node's neighbours in, taking the first
already-aggregated one: ascending column order, required and validated (``"sorted"``), or
each row's columns as stored (``"stored"``)."""

Multigrid = _rust.Multigrid
"""A validated, immutable native multigrid hierarchy; ``deepcopy`` shares it."""

MultigridComposite = _rust.MultigridComposite
"""BootCMatch's composite over ``Multigrid`` handles and its own copy of ``A``; immutable."""


@dataclass(frozen=True, slots=True)
class LevelGaussSeidel:
    """Symmetric Gauss-Seidel on a float64 CSR ``matrix`` whose columns ascend per row.

    ``zero_pivot_tol`` freezes the rows whose diagonal is at most it in magnitude;
    ``order`` is the sweep order of the level's smoother.
    """

    matrix: torch.Tensor
    zero_pivot_tol: float
    order: SweepOrder


@dataclass(frozen=True, slots=True)
class LevelForwardBackwardGaussSeidel:
    """Forward Gauss-Seidel pre-smoothing, backward post-smoothing, on a float64 CSR ``matrix``.

    The natural row order, columns ascending per row; ``zero_pivot_tol`` freezes the rows
    whose diagonal is at most it in magnitude.
    """

    matrix: torch.Tensor
    zero_pivot_tol: float


@dataclass(frozen=True, slots=True)
class LevelJacobi:
    """Weighted Jacobi on a float64 CSR ``matrix``: ``x + scale * (rhs - A x)``.

    ``scale`` is the float64 ``(n,)`` ``omega / diag(A)``, 0 where the diagonal is near zero.
    """

    matrix: torch.Tensor
    scale: torch.Tensor


@dataclass(frozen=True, slots=True)
class LevelSparseTransfer:
    """float64 CSR prolongation ``(n, c)`` and restriction ``(c, n)``, columns in any order."""

    prolongation: torch.Tensor
    restriction: torch.Tensor


@dataclass(frozen=True, slots=True)
class LevelDenseTransfer:
    """A strided float64 ``(n, c)`` basis ``Phi``: prolongation ``Phi e``, restriction ``Phi^T r``."""

    basis: torch.Tensor


@dataclass(frozen=True, slots=True)
class LevelBlockGaussSeidel:
    """Block Gauss-Seidel: symmetric Gauss-Seidel on ``scaled`` after scaling the right-hand side.

    ``matrix`` is the float64 CSR level matrix ``A``, the residual's; ``scaled`` the float64
    CSR ``M = D^+ A`` (columns ascending per row) the sweeps run on, in ``order``, with
    ``zero_pivot_tol`` freezing the rows whose diagonal is at most it in magnitude;
    ``inverse_blocks`` the float64 ``(n / block, block, block)`` pseudo-inverses ``D_I^+``
    that scale the right-hand side per node.
    """

    matrix: torch.Tensor
    inverse_blocks: torch.Tensor
    scaled: torch.Tensor
    zero_pivot_tol: float
    order: SweepOrder


@dataclass(frozen=True, slots=True)
class MultigridLevel:
    """One non-coarsest level of a native hierarchy: its smoother and transfers.

    Each CSR has int32 or int64 indices (a mixed pair is widened to int64); int64 is
    narrowed to 32 bits and raises ``ValueError`` when a dimension or the stored count
    does not fit.
    """

    smoother: (
        LevelGaussSeidel | LevelForwardBackwardGaussSeidel | LevelJacobi | LevelBlockGaussSeidel
    )
    transfer: LevelSparseTransfer | LevelDenseTransfer


@dataclass(frozen=True, slots=True)
class CoarseLu:
    """``torch.linalg.lu_factor``'s float64 ``(c, c)`` factors and their int32 1-based pivots."""

    lu: torch.Tensor
    pivots: torch.Tensor


@dataclass(frozen=True, slots=True)
class CoarseInverse:
    """A float64 ``(c, c)`` (pseudo-)inverse of the coarsest matrix, applied by one product."""

    inverse: torch.Tensor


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


def _view(tensor: torch.Tensor) -> NDArray[Any]:
    # torch types .numpy() by array only; the extension checks the dtype at the boundary.
    return tensor.detach().contiguous().numpy()


def _indices(crow: torch.Tensor, col: torch.Tensor) -> tuple[NDArray[Any], NDArray[Any]]:
    # `sparse_csr_tensor(..., check_invariants=False)` skips torch's same-dtype check, and
    # the torch strength path pairs an int64 `cumsum` crow with int32 input columns; the
    # extension takes one width per pair, so widen (a no-op when they already match).
    dtype = torch.promote_types(crow.dtype, col.dtype)
    return _view(crow.to(dtype)), _view(col.to(dtype))


def eligible(values: torch.Tensor) -> bool:
    """Whether a native kernel may consume ``values``: float64.

    Args:
        values: The numeric array about to be factored or applied.

    Returns:
        bool: ``False`` for float32, which keeps the torch path.
    """
    return values.dtype == torch.float64


def host_operand(tensor: torch.Tensor) -> bool:
    """Whether a native kernel may read ``tensor`` now: on the CPU and float64.

    Args:
        tensor: The operand about to cross into the extension.

    Returns:
        bool: ``True`` when ``tensor`` is on the host and ``eligible``.
    """
    return tensor.device.type == "cpu" and eligible(tensor)


def widenable(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is on the host, so a float64 copy may cross over.

    Args:
        tensor: A floating operand about to be exported at its float64 widening.

    Returns:
        bool: ``True`` for a CPU tensor in any floating dtype.
    """
    return tensor.device.type == "cpu"


def host_column(tensor: torch.Tensor) -> bool:
    """``host_operand`` for one column: shape ``(n,)`` or ``(n, 1)``.

    Args:
        tensor: The right-hand side about to cross into the extension.

    Returns:
        bool: ``True`` for a single host column a native kernel may read.
    """
    column = tensor.ndim == 1 or (tensor.ndim == 2 and tensor.shape[-1] == 1)
    return column and host_operand(tensor)


def native_contract(matrix: torch.Tensor, *vectors: torch.Tensor | None) -> bool:
    """Whether a solve is on the native contract: float64 CPU CSR throughout.

    The contract is the set of solves the native kernels and loops must serve. The matrix
    must be CSR; the matrix values and every given vector (``None`` is skipped) must be
    float64 on the CPU (``contract_operand``). Autograd is not part of it: the public
    boundaries raise ``AutogradUnsupported`` first. A refusal on the contract raises
    ``NativeLoopUnavailable``; any other solve (dense, float32, another device) runs the
    torch path, its designated implementation.

    Args:
        matrix: The operator.
        *vectors: The solve's other tensor operands, such as ``b`` and ``x0``.

    Returns:
        bool: ``True`` when every operand is on the contract.
    """
    if matrix.layout != torch.sparse_csr:
        return False
    operands = (matrix.values(), *(v for v in vectors if v is not None))
    return all(contract_operand(t) for t in operands)


def contract_operand(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is a native-contract operand: float64 on the CPU.

    Args:
        tensor: A solve's operand (matrix values, a vector, a deflation tensor).

    Returns:
        bool: ``True`` for a float64 CPU tensor.
    """
    return tensor.device.type == "cpu" and tensor.dtype == torch.float64


def csr_operand(matrix: torch.Tensor) -> torch.Tensor | None:
    """``matrix`` with int32 indices when a native kernel may consume it, else ``None``.

    A native CSR operand is sparse CSR with ``eligible`` values whose dimensions and stored
    count fit 32-bit indices; ``compact_csr_indices`` narrows int64 ones (a no-op for int32).

    Args:
        matrix: The operator about to cross into the extension.

    Returns:
        torch.Tensor | None: The int32-indexed operator, or ``None`` to keep the torch path.
    """
    return compact_csr_indices(matrix) if csr_fits(matrix) else None


def csr_fits(matrix: torch.Tensor) -> bool:
    """Whether ``csr_operand`` takes ``matrix``, decided without narrowing an index.

    Args:
        matrix: The operator a caller may later pass to ``csr_operand``.

    Returns:
        bool: ``True`` for sparse CSR with ``eligible`` values whose indices are int32 or
            whose dimensions and stored count fit 32-bit indices.
    """
    if matrix.layout != torch.sparse_csr or not eligible(matrix.values()):
        return False
    if matrix.crow_indices().dtype == torch.int32:
        return matrix.col_indices().dtype == torch.int32
    return max(*matrix.shape, matrix.values().numel()) <= INT32_INDEX_LIMIT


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


def gauss_seidel(
    matrix: torch.Tensor, zero_pivot_tol: float, order: SweepOrder = "natural"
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
        order,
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


type _CsrArg = tuple[NDArray[Any], NDArray[Any], NDArray[Any], int, int]
"""``(crow, col, values, n_rows, n_cols)`` as the extension takes a CSR matrix."""


def _csr(matrix: torch.Tensor) -> _CsrArg:
    rows, cols = matrix.shape
    return (
        *_indices(matrix.crow_indices(), matrix.col_indices()),
        _view(matrix.values()),
        rows,
        cols,
    )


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


def _csr_tensor(
    arrays: tuple[NDArray[Any], NDArray[Any], NDArray[Any]], shape: tuple[int, int]
) -> torch.Tensor:
    crow, col, values = (torch.from_numpy(a) for a in arrays)
    return torch.sparse_csr_tensor(crow, col, values, shape, check_invariants=False)


def galerkin(prolongation: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """The Galerkin operator ``P^T A P``, summed in the torch product's order.

    Args:
        prolongation: float64 CSR ``P``, shape ``(n, c)``, int32 or int64 indices.
        matrix: Square float64 CSR ``A``, shape ``(n, n)``, int32 or int64 indices.

    Returns:
        torch.Tensor: float64 CSR ``(c, c)`` with int64 indices, columns ascending per row
            and entries that cancel to zero kept.

    Raises:
        ValueError: If a CSR is invalid or the shapes do not match.
    """
    coarse = prolongation.shape[1]
    return _csr_tensor(_rust.galerkin(_csr(prolongation), _csr(matrix)), (coarse, coarse))


def smoothed_prolongation(
    matrix: torch.Tensor, tentative: torch.Tensor, omega: float, near_zero: float
) -> torch.Tensor:
    """``P0 - omega D^-1 A P0`` in the torch path's operation order.

    Args:
        matrix: Square float64 CSR ``A``, shape ``(n, n)``, int32 or int64 indices.
        tentative: float64 CSR ``P0``, shape ``(n, c)``, columns strictly ascending per row.
        omega: Jacobi damping factor.
        near_zero: A diagonal entry at most this in magnitude is read as 1.

    Returns:
        torch.Tensor: float64 CSR ``(n, c)`` with int64 indices on the union of the patterns
            of ``P0`` and ``A P0``, columns ascending per row.

    Raises:
        ValueError: If a CSR is invalid, a row of ``tentative`` is unsorted or the shapes do
            not match.
    """
    arrays = _rust.smoothed_prolongation(_csr(matrix), _csr(tentative), omega, near_zero)
    return _csr_tensor(arrays, (matrix.shape[0], tentative.shape[1]))


def _coarse_arg(
    coarse: CoarseLu | CoarseInverse,
) -> tuple[NDArray[Any], NDArray[Any]] | NDArray[Any]:
    # Strided as LAPACK left it: a torch copy to row-major would be one more setup kernel;
    # the extension reads the matrix in logical order.
    match coarse:
        case CoarseLu(lu=lu, pivots=pivots):
            return lu.detach().numpy(), _view(pivots)
        case CoarseInverse(inverse=inverse):
            return inverse.detach().numpy()


def _smoother_arg(
    smoother: LevelGaussSeidel
    | LevelForwardBackwardGaussSeidel
    | LevelJacobi
    | LevelBlockGaussSeidel,
) -> _rust.MultigridSmoother:
    # The extension tells the smoothers apart by the leading kind, one per ``Level*`` class.
    match smoother:
        case LevelJacobi(matrix=matrix, scale=scale):
            return "jacobi", _csr(matrix), _view(scale)
        case LevelGaussSeidel(matrix=matrix, zero_pivot_tol=zero_pivot_tol, order=order):
            return "gauss_seidel", _csr(matrix), zero_pivot_tol, order
        case LevelForwardBackwardGaussSeidel(matrix=matrix, zero_pivot_tol=zero_pivot_tol):
            return "forward_backward_gauss_seidel", _csr(matrix), zero_pivot_tol
        case LevelBlockGaussSeidel(
            matrix=matrix,
            inverse_blocks=inverse_blocks,
            scaled=scaled,
            zero_pivot_tol=zero_pivot_tol,
            order=order,
        ):
            return (
                "block_gauss_seidel",
                _csr(matrix),
                _view(inverse_blocks.reshape(-1)),
                inverse_blocks.shape[1],
                _csr(scaled),
                zero_pivot_tol,
                order,
            )


def _transfer_arg(
    transfer: LevelSparseTransfer | LevelDenseTransfer,
) -> tuple[_CsrArg, _CsrArg] | NDArray[Any]:
    match transfer:
        case LevelSparseTransfer(prolongation=prolongation, restriction=restriction):
            return _csr(prolongation), _csr(restriction)
        case LevelDenseTransfer(basis=basis):
            # Strided as it is: the extension reads the basis in logical order.
            return basis.detach().numpy()


def multigrid(
    levels: Sequence[MultigridLevel],
    coarse: CoarseLu | CoarseInverse,
    gamma: Literal[1, 2],
    n_pre: int,
    n_post: int,
) -> Multigrid:
    """Native copy of a hierarchy and the cycle that applies it.

    Args:
        levels: Non-coarsest levels, finest first.
        coarse: The coarsest solve.
        gamma: Coarse corrections per visit: 1 for the V-cycle, 2 for the W-cycle.
        n_pre: Pre-smoothing steps, from the zero guess.
        n_post: Post-smoothing steps.

    Returns:
        Multigrid: A handle owning its own copy of every level.

    Raises:
        ValueError: If a CSR is invalid or the level dimensions do not chain.
    """
    return _rust.multigrid(
        [(_smoother_arg(level.smoother), _transfer_arg(level.transfer)) for level in levels],
        _coarse_arg(coarse),
        gamma,
        n_pre,
        n_post,
    )


def k_cycle_multigrid(
    levels: Sequence[MultigridLevel],
    coarse: CoarseLu | CoarseInverse,
    threshold: float,
    n_pre: int,
    n_post: int,
) -> Multigrid:
    """Native copy of a hierarchy and the K-cycle (``multigrid.KCycle``) that applies it.

    Args:
        levels: Non-coarsest levels, finest first.
        coarse: The coarsest solve.
        threshold: Residual-reduction fraction that ends an inner flexible-CG solve after
            one step.
        n_pre: Pre-smoothing steps, from the zero guess.
        n_post: Post-smoothing steps.

    Returns:
        Multigrid: A handle owning its own copy of every level.

    Raises:
        ValueError: If a CSR is invalid or the level dimensions do not chain.
    """
    return _rust.k_cycle_multigrid(
        [(_smoother_arg(level.smoother), _transfer_arg(level.transfer)) for level in levels],
        _coarse_arg(coarse),
        threshold,
        n_pre,
        n_post,
    )


def multigrid_composite(
    matrix: torch.Tensor, components: Sequence[Multigrid], order: Sequence[int]
) -> MultigridComposite:
    """Native composite that applies ``components[j]`` for each ``j`` of ``order`` in turn.

    From ``x = 0`` each visit adds its cycle of the current residual,
    ``x = x + cycle_j(rhs - A x)``, as ``BootCMatchPreconditioner.apply`` does.

    Args:
        matrix: Square float64 CSR ``A``, the finest matrix of every component.
        components: Compiled hierarchies over ``A``, shared with the composite.
        order: Application order, indices into ``components``, at least one.

    Returns:
        MultigridComposite: A handle over its own copy of ``A`` and the components.

    Raises:
        ValueError: If the CSR is invalid, a component has another size, or ``order`` is
            empty or names no component.
    """
    return _rust.multigrid_composite(_csr(matrix), list(components), list(order))


def multigrid_apply(handle: Multigrid | MultigridComposite, rhs: torch.Tensor) -> torch.Tensor:
    """One cycle of ``handle`` from the zero guess, on ``torch.get_num_threads()`` threads.

    Args:
        handle: Handle from ``multigrid`` or ``multigrid_composite``.
        rhs: float64 right-hand side, shape ``(n,)``, or a block of ``k`` columns,
            shape ``(n, k)``, each column bitwise its own one-column cycle.

    Returns:
        torch.Tensor: The cycle's result, same shape as ``rhs``.
    """
    return torch.from_numpy(handle.apply(_view(rhs), torch.get_num_threads()))


@dataclass(frozen=True, slots=True)
class PcgIdentity:
    """The unpreconditioned loop: ``w = r``."""


@dataclass(frozen=True, slots=True)
class PcgJacobi:
    """Sparse Jacobi: ``w = inv_diag * r`` with a float64 ``(n,)`` inverse diagonal."""

    inv_diag: torch.Tensor


@dataclass(frozen=True, slots=True)
class PcgTriangularPair:
    """``w = backward(forward(r))``: the substitutions of an incomplete factorization."""

    forward: TriangularSolver
    backward: TriangularSolver


@dataclass(frozen=True, slots=True)
class PcgMultigrid:
    """``w = cycle(r)``: one cycle of a compiled hierarchy or composite from the zero guess."""

    handle: Multigrid | MultigridComposite


type PcgPreconditioner = PcgIdentity | PcgJacobi | PcgTriangularPair | PcgMultigrid
"""A preconditioner the native PCG loop applies without returning to Python."""


class PcgStatus(Enum):
    """Why the native PCG loop stopped."""

    CONVERGED = "converged"
    MAX_ITERATIONS = "max_iterations"
    NON_FINITE = "non_finite"
    """``(r, w)`` or ``(d, q)`` was not finite; the caller reruns the solve in torch."""


@dataclass(frozen=True, slots=True)
class PcgRun:
    """The native PCG loop's final vectors, per-iteration telemetry and outcome.

    ``residual_norms`` holds iteration 0 and every iteration after it;
    ``energy_decrements`` one ``alpha * (r, w)`` per iteration; ``error_norms`` one
    ``||x_exact - x||_A`` per residual norm, empty without ``x_exact``; ``rw`` the last
    ``(r, w)`` (0 before any iteration).
    """

    x: torch.Tensor
    r: torch.Tensor
    w: torch.Tensor
    d: torch.Tensor
    q: torch.Tensor
    residual_norms: torch.Tensor
    energy_decrements: torch.Tensor
    error_norms: torch.Tensor
    rw: float
    iterations: int
    status: PcgStatus

    @property
    def needs_torch_rerun(self) -> bool:
        """Whether the solve must rerun in torch, which rescales a non-finite dot.

        Returns:
            bool: ``True`` when the loop met a non-finite ``(r, w)`` or ``(d, q)``, or an
                error norm is not finite.
        """
        return self.status is PcgStatus.NON_FINITE or not bool(self.error_norms.isfinite().all())


def _pcg_preconditioner_arg(
    preconditioner: PcgPreconditioner,
) -> (
    NDArray[Any] | tuple[TriangularSolver, TriangularSolver] | Multigrid | MultigridComposite | None
):
    match preconditioner:
        case PcgIdentity():
            return None
        case PcgJacobi(inv_diag=inv_diag):
            return _view(inv_diag)
        case PcgTriangularPair(forward=forward, backward=backward):
            return forward, backward
        case PcgMultigrid(handle=handle):
            return handle


type DeflationOperands = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
"""``(A Z, Z, factor)`` of a DEF1 deflation, as ``pcg`` takes them."""


def _deflation_arg(deflation: DeflationOperands) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    az, z, factor = deflation
    return _view(az), _view(z), _view(factor)


def pcg(
    matrix: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor | None,
    preconditioner: PcgPreconditioner,
    rhs_norm: float,
    rtol: float,
    atol: float,
    maxiter: int,
    x_exact: torch.Tensor | None = None,
    deflation: DeflationOperands | None = None,
) -> PcgRun:
    """Fletcher-Reeves PCG with the combined-tolerance Euclidean stopping test, whole.

    Runs on the extension's pool of ``torch.get_num_threads()`` threads; the result is
    bitwise the same on any thread count. With ``x_exact`` it also records
    ``sqrt(max((x_exact - x, r), 0))`` after every residual norm, the torch history's
    ``||x - x_exact||_A``; tracking it leaves every other output bitwise unchanged.

    Args:
        matrix: float64 CPU CSR system matrix with int32 or int64 indices.
        b: float64 right-hand side, shape ``(n,)``.
        x0: float64 initial guess, or ``None`` for zero.
        preconditioner: The preconditioner the loop applies.
        rhs_norm: ``||b||`` as the stopping test measures it.
        rtol: Relative tolerance of ``||r|| <= max(rtol * rhs_norm, atol)``.
        atol: Absolute tolerance of that test.
        maxiter: Iteration limit.
        x_exact: float64 exact solution, shape ``(n,)``, or ``None`` for no error history.
        deflation: ``(A Z, Z, factor)``, float64 with shapes ``(n, k)``, ``(n, k)`` and
            ``(k, k)`` (the lower Cholesky factor of ``E = Z^T A Z``), or ``None``. The loop
            then runs on ``P A``, ``P = I - A Z E^-1 Z^T``, and ``b`` and ``x0`` are the
            caller's ``P b`` and ``x_hat``.

    Returns:
        PcgRun: The final state and telemetry.

    Raises:
        ValueError: If the CSR is invalid, an operand has the wrong length or shape, or
            ``rtol`` or ``atol`` is negative or not finite.
    """
    run = _rust.pcg(
        _csr(matrix),
        _view(b),
        None if x0 is None else _view(x0),
        _pcg_preconditioner_arg(preconditioner),
        (rhs_norm, rtol, atol, maxiter),
        None if x_exact is None else _view(x_exact),
        None if deflation is None else _deflation_arg(deflation),
        torch.get_num_threads(),
    )
    return PcgRun(
        x=torch.from_numpy(run.x),
        r=torch.from_numpy(run.r),
        w=torch.from_numpy(run.w),
        d=torch.from_numpy(run.d),
        q=torch.from_numpy(run.q),
        residual_norms=torch.from_numpy(run.residual_norms),
        energy_decrements=torch.from_numpy(run.energy_decrements),
        error_norms=torch.from_numpy(run.error_norms),
        rw=run.rw,
        iterations=run.iterations,
        status=PcgStatus(run.status),
    )


PcgScratch = _rust.PcgScratch
"""The working blocks of ``pcg_block``: one per solver, reused across its solves."""


def pcg_block(
    matrix: torch.Tensor,
    b: torch.Tensor,
    preconditioner: PcgPreconditioner,
    iterations: int,
    scratch: PcgScratch,
) -> torch.Tensor:
    """Batched PCG on the columns of ``b``: exactly ``iterations`` steps from zero, whole.

    ``BatchedPCGSolver`` semantics: no stopping test, unguarded step lengths, so a column
    that breaks down turns non-finite in that column only. Each product and preconditioner
    apply reads its matrices once for the block, and column ``j`` is bitwise ``pcg`` on
    ``b[:, j]`` run for ``iterations`` steps without a stopping test. Runs on the
    extension's pool of ``torch.get_num_threads()`` threads, bitwise the same on any count.

    Args:
        matrix: float64 CPU CSR system matrix with int32 or int64 indices.
        b: float64 right-hand sides, shape ``(n, k)``.
        preconditioner: The preconditioner the loop applies.
        iterations: Exact number of iterations, ``>= 0``.
        scratch: Working blocks to reuse and refill; held for the call, so it is not
            shared between threads.

    Returns:
        torch.Tensor: The iterate after ``iterations`` steps, shape ``(n, k)``.

    Raises:
        ValueError: If the CSR is invalid, an operand has the wrong length or ``b`` is
            not finite.
        RuntimeError: If another call is using ``scratch``.
    """
    return torch.from_numpy(
        _rust.pcg_block(
            _csr(matrix),
            _view(b),
            _pcg_preconditioner_arg(preconditioner),
            iterations,
            scratch,
            torch.get_num_threads(),
        )
    )


def pcg_block_trace(
    matrix: torch.Tensor, b: torch.Tensor, preconditioner: PcgPreconditioner, iterations: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``pcg_block`` recording the residual and iterate block of every step.

    Args:
        matrix: float64 CPU CSR system matrix with int32 or int64 indices.
        b: float64 right-hand sides, shape ``(n, k)``.
        preconditioner: The preconditioner the loop applies.
        iterations: Exact number of iterations, ``>= 0``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Residuals and iterates, each of shape
            ``(iterations + 1, n, k)``; row 0 is ``b`` and zero.

    Raises:
        ValueError: If the CSR is invalid, an operand has the wrong length or ``b`` is
            not finite.
        MemoryError: If the histories cannot be allocated.
    """
    residuals, iterates = _rust.pcg_block_trace(
        _csr(matrix),
        _view(b),
        _pcg_preconditioner_arg(preconditioner),
        iterations,
        torch.get_num_threads(),
    )
    return torch.from_numpy(residuals), torch.from_numpy(iterates)
