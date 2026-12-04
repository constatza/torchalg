"""Level-scheduled sparse triangular systems over a CSR matrix's own entries.

Generic machinery, not IC0-specific: consumed both by ``GaussSeidelSmoother``'s
sparse path (triangular solve against ``A``'s own ``D``/``L``/``U`` split, no
factorization) and, in a later phase, by IC0/ILU's apply step against a
computed incomplete factor. Forward and backward level schedules must each be
computed independently, never one derived from the other by reversal: a reversed
forward schedule is not a valid backward schedule (see
``test_backward_schedule_is_not_reversed_forward_schedule`` for a counterexample).

References:
    - Anderson, E., & Saad, Y. (1989). Solving sparse triangular linear
      systems on parallel computers. Int. J. High Speed Comput. 1(1), 73-95.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Self

import torch
from torch import nn

from torchalg.execution import dispatch
from torchalg.models.execution import NativeLoopUnavailable, RefusalReason
from torchalg.sparse.kernels.diagonal import sparse_diagonal
from torchalg.utils import native
from torchalg.utils.numerics import ZERO_PIVOT_TOL


@dataclass(frozen=True, slots=True)
class LevelSchedule:
    """A row partition into independence levels for triangular substitution.

    Cost:
        ``W = 0``, ``Q = 8 (n + lv)``, ``D = 0``, ``L = 0``, ``S = 0``: a holder of two int64
        arrays, ``n`` rows in ``lv`` levels; building it is ``level_schedule``.

        Complexity: ``O(n + lv)`` time to store, ``O(n + lv)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = 0``); not a flop roofline.

        Work-depth: ``W/D`` is undefined (no work); the level count ``lv`` is the depth
        of every solve that uses it.

    Attributes:
        row_order (torch.Tensor): int64 ``(n,)``, rows grouped by level,
            ascending.
        level_sizes (torch.Tensor): int64 ``(num_levels,)``, rows per level.
    """

    row_order: torch.Tensor
    level_sizes: torch.Tensor


def _ragged_positions(starts: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Expand grouped ``start``/``length`` pairs into flat storage positions.

    Args:
        starts: Start position of each selected group.
        lengths: Number of positions in each selected group.

    Returns:
        Concatenated positions for all selected groups.
    """
    repeated_starts = torch.repeat_interleave(starts, lengths)
    repeated_offsets = torch.repeat_interleave(torch.cumsum(lengths, dim=0) - lengths, lengths)
    within_group = torch.arange(repeated_starts.numel(), device=starts.device) - repeated_offsets
    return repeated_starts + within_group


def _device_dependency_schedule(
    dep_row: torch.Tensor,
    dep_col: torch.Tensor,
    n: int,
) -> LevelSchedule:
    """Build a level schedule by processing each dependency edge once.

    Reverse adjacency groups dependent rows by the row they depend on. Each
    wavefront therefore touches only edges leaving that frontier instead of
    rescanning the full dependency set for every level.

    Args:
        dep_row: Row owning each strict triangular dependency.
        dep_col: Dependency column for each entry in ``dep_row``.
        n: Matrix dimension.

    Returns:
        Rows grouped into deterministic ascending wavefronts.

    Raises:
        RuntimeError: If the dependency graph cannot schedule every row.
    """
    device = dep_row.device
    unresolved = torch.bincount(dep_row, minlength=n)

    reverse_order = torch.argsort(dep_col, stable=True)
    reverse_dependency = dep_col[reverse_order]
    reverse_dependent = dep_row[reverse_order]
    reverse_counts = torch.bincount(reverse_dependency, minlength=n)
    reverse_crow = torch.zeros(n + 1, dtype=torch.int64, device=device)
    reverse_crow[1:] = torch.cumsum(reverse_counts, dim=0)

    frontier = torch.nonzero(unresolved == 0, as_tuple=True)[0]
    frontiers: list[torch.Tensor] = []
    level_sizes: list[int] = []
    scheduled = 0

    while scheduled < n:
        frontier_size = frontier.numel()
        if frontier_size == 0:
            raise RuntimeError("triangular dependency graph contains an unschedulable cycle")

        frontiers.append(frontier)
        level_sizes.append(frontier_size)
        scheduled += frontier_size

        starts = reverse_crow[frontier]
        lengths = reverse_counts[frontier]
        positions = _ragged_positions(starts, lengths)
        affected_rows = reverse_dependent[positions]
        decrements = torch.bincount(affected_rows, minlength=n)
        unresolved = unresolved - decrements

        candidates = torch.unique(affected_rows, sorted=True)
        frontier = candidates[unresolved[candidates] == 0]

    return LevelSchedule(
        row_order=torch.cat(frontiers),
        level_sizes=torch.tensor(level_sizes, dtype=torch.int64, device=device),
    )


def _require_csr(matrix: torch.Tensor, caller: str) -> None:
    """Raise ``ValueError`` unless ``matrix`` is sparse CSR.

    Args:
        matrix (torch.Tensor): Candidate matrix.
        caller (str): Name of the calling function, for the error message.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR.
    """
    if matrix.layout != torch.sparse_csr:
        raise ValueError(f"{caller} requires a sparse CSR tensor, got layout {matrix.layout}")


def _expand_row_index(matrix: torch.Tensor) -> torch.Tensor:
    """Expand ``crow_indices()`` into a per-nonzero-entry row index.

    Mirrors ``sparse_diagonal``'s vectorized expansion trick.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix.

    Returns:
        torch.Tensor: int64, one row index per stored nonzero entry.
    """
    n = matrix.shape[0]
    crow = matrix.crow_indices()
    row_nnz = crow[1:] - crow[:-1]
    return torch.repeat_interleave(
        torch.arange(n, device=matrix.device), row_nnz, output_size=matrix.col_indices().numel()
    )


def level_schedule(
    matrix: torch.Tensor, *, direction: Literal["forward", "backward"] = "forward"
) -> LevelSchedule:
    """Build a direction-specific level schedule from ``matrix``'s sparsity pattern.

    Forward: ``level[i] = 0`` if row ``i`` has no strictly-lower (``col <
    i``) stored neighbor, else ``1 + max(level[j])`` over those neighbors.
    Backward: the mirror, over strictly-upper (``col > i``) neighbors.
    Computed independently per direction - never one derived from the other
    by reversal, see module docstring.

    Cost:
        ``W = 0``, ``I = O(n + d)``, ``Q = (n + z) w + 8 (n + lv)``, ``D = n``, ``L = 12``
        (unverified), ``S = 2`` on the CPU, with ``z = nnz``, ``d`` the strict dependencies and
        ``lv`` the levels. The extension walks the rows once (each row's level reads the levels of
        earlier rows, a sequential recurrence); the two ``S`` are the boolean-mask selections of the
        dependency edges.

        Breakdown: Accelerator (one wavefront per level): ``I = O(d log d)`` (one stable sort of the
        reverse adjacency plus work proportional to the edges leaving each frontier), ``D = lv``,
        ``L = 20 lv`` and ``S = 5 lv + 2`` (unverified: the unique, nonzero, bincount and
        ``repeat_interleave`` of each wavefront read their sizes back). The schedule is a function
        of the pattern, so callers build it once per matrix.

        Complexity: ``O(n + d)`` time and memory on the CPU, ``O(d log d)`` time on an
        accelerator.

        Roofline: integer-bound (``W = 0``, ``I`` above); not a flop roofline.

        Work-depth: ``I/D`` is about 1 on the CPU (a sequential chain) and ``d / lv`` on an
        accelerator.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix, shape ``(n, n)``.
        direction (Literal["forward", "backward"]): Which triangular half's
            dependency graph to schedule.

    Returns:
        LevelSchedule: Rows partitioned into independence levels.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR.
    """
    _require_csr(matrix, "level_schedule")

    n = matrix.shape[0]
    if n == 0:
        return LevelSchedule(
            row_order=torch.empty(0, dtype=torch.int64, device=matrix.device),
            level_sizes=torch.empty(0, dtype=torch.int64, device=matrix.device),
        )

    row_index = _expand_row_index(matrix)
    col = matrix.col_indices()
    is_strict_dependency = col < row_index if direction == "forward" else col > row_index

    dep_row = row_index[is_strict_dependency]
    dep_col = col[is_strict_dependency]
    scheduler = dispatch(LEVEL_SCHEDULER_BY_DEVICE, matrix.device, _wavefront_schedule)
    return scheduler(dep_row, dep_col, n, direction)


def _recurrence_schedule(
    dep_row: torch.Tensor,
    dep_col: torch.Tensor,
    n: int,
    direction: Literal["forward", "backward"],
) -> LevelSchedule:
    order, level_sizes = native.level_schedule(dep_row, dep_col, n, direction)
    return LevelSchedule(row_order=order, level_sizes=level_sizes)


def _wavefront_schedule(
    dep_row: torch.Tensor,
    dep_col: torch.Tensor,
    n: int,
    direction: Literal["forward", "backward"],
) -> LevelSchedule:
    del direction  # the wavefront reads the dependency edges, not the direction
    return _device_dependency_schedule(dep_row, dep_col, n)


type LevelScheduler = Callable[
    [torch.Tensor, torch.Tensor, int, Literal["forward", "backward"]], LevelSchedule
]
"""Builds a schedule from the strict dependency edges ``(dep_row, dep_col)``."""

LEVEL_SCHEDULER_BY_DEVICE: Mapping[str, LevelScheduler] = MappingProxyType(
    {"cpu": _recurrence_schedule}
)
"""Device type to level-schedule builder; unlisted devices get the wavefront traversal.

CPU walks the rows once in the Rust extension (a host recurrence is cheapest there); an
accelerator processes one wavefront per level with reverse adjacency, so no per-row
device scalar is read back."""


class PreparedTriangularSolve(nn.Module):
    """Level-scheduled triangular substitution bound to one sparse CSR matrix.

    Everything that depends only on the matrix is computed once, at construction: the
    level schedule, the diagonal and its zero-pivot mask, and the strictly-off-diagonal
    entries of the selected triangle sorted by level with their within-level row
    position. ``solve`` then runs one gather, one segment-sum and one divide per level -
    O(nnz + n) work in total, no host synchronization, no mask over all stored entries per
    level (the previous per-call implementation was O(levels * nnz)).

    ``matrix`` is always the full CSR matrix, restricted here to the half ``direction``
    selects: forward is ``col <= row`` (lower, incl. diagonal), backward is ``col >= row``
    (upper, incl. diagonal). Rows with a structurally-zero diagonal freeze to ``target``.

    The derived tensors are non-persistent buffers, so ``.to()`` moves them with the module.
    The values are captured at construction.

    Cost:
        Symbols: ``t`` strict entries of the selected triangle, ``lv`` levels, ``m`` the
        largest strict row count, ``z = nnz``, ``V = 8`` bytes per ``float64``.

        Setup:
            ``W = 0``, ``Q = O(z (V + w) + 24 t)``, ``D = ceil(log2 t)^2 + lv``, ``L = 45``, ``S =
            2``, plus the cost of ``level_schedule``.

            Breakdown: The by-level argsort of the entries is the dominant step; the level sizes and
            counts reach the host in two copies (``S = 2``), so the solves slice without
            synchronising. ``L`` is unverified.

            Complexity: ``O(t log t + n)`` time, ``O(t + n)`` memory (the sorted entries).

            Roofline: integer-bound (``W = 0``, ``I = O(t log t)``); not a flop roofline.

            Work-depth: ``I/D = t log t / (ceil(log2 t)^2 + lv)`` (parallel sort, then a
            chain of ``lv`` only through the schedule).
        Apply, per call with ``k`` columns:
            ``W = (2 t + 2 n) k`` (a multiply and an add per strict entry, a subtract and a divide
            per row), ``Q = O(t (V + 8) k + V n k)`` (the touched entries and rows of each level
            plus the per-kernel temporaries, a small multiple of that), ``D = lv (ceil(log2 m) +
            1)`` (the levels are a dependent chain, each a segment sum), ``L = 12 lv + 1`` (gathers,
            multiply, ``index_add``, subtract, divide, ``where``, scatter per level), ``S = 0``
            (``1`` when ``active`` is given without ``current``).

            Breakdown: The previous per-call implementation was ``O(lv z)``; a vendor library solve
            (``LibraryTriangularSolve``) has the same ``W`` with ``L = 1``.

            Complexity: ``O(t k + n k)`` time, ``O(n k)`` workspace.

            Roofline: ``W/Q`` is below 0.1 flop per byte (memory- and launch-bound).

            Work-depth: ``W/D = (2 t + 2 n) k / (lv (ceil(log2 m) + 1))``, about ``10^3``
            for 3D problems: the depth limits parallel speed-up, so this belongs on the
            CPU or in a library kernel, not on an accelerator.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix, shape ``(n, n)``.
        direction (Literal["forward", "backward"]): Which triangular half to solve.
        diagonal_tol (float): Diagonal magnitude below this is treated as zero.
        schedule (LevelSchedule | None): Matching ``direction``'s schedule if the caller
            already built it; computed here when ``None``.
        row_index (torch.Tensor | None): Per-stored-entry row index of ``matrix`` if the
            caller already built it; computed here when ``None``.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR.
    """

    def __init__(
        self,
        matrix: torch.Tensor,
        direction: Literal["forward", "backward"] = "forward",
        diagonal_tol: float = ZERO_PIVOT_TOL,
        *,
        schedule: LevelSchedule | None = None,
        row_index: torch.Tensor | None = None,
    ) -> None:
        """Precompute the schedule, diagonal and level-sorted off-diagonal entries."""
        super().__init__()
        _require_csr(matrix, "PreparedTriangularSolve")
        n = matrix.shape[0]
        device = matrix.device
        if schedule is None:
            schedule = level_schedule(matrix, direction=direction)
        if row_index is None:
            row_index = _expand_row_index(matrix)
        col = matrix.col_indices()
        values = matrix.values()

        is_diag = col == row_index
        diag = torch.zeros(n, dtype=matrix.dtype, device=device)
        diag = diag.scatter_add(0, row_index[is_diag], values[is_diag])

        in_triangle = col < row_index if direction == "forward" else col > row_index
        entry_row = row_index[in_triangle]
        # int64 even for an int32 operand: advanced-index gathers (``x[entry_col]``) measured
        # 10-40% slower with int32 indices.
        entry_col = col[in_triangle].to(torch.int64)
        entry_val = values[in_triangle]

        level_sizes = schedule.level_sizes
        num_levels = len(level_sizes)
        level_start = torch.cumsum(level_sizes, 0) - level_sizes
        row_to_level = torch.empty(n, dtype=torch.int64, device=device)
        row_to_level[schedule.row_order] = torch.repeat_interleave(
            torch.arange(num_levels, device=device), level_sizes
        )
        rank = torch.empty(n, dtype=torch.int64, device=device)
        rank[schedule.row_order] = torch.arange(n, device=device)
        entry_level = row_to_level[entry_row]
        by_level = torch.argsort(entry_level, stable=True)
        entry_counts = torch.bincount(entry_level, minlength=num_levels)

        self.row_order: torch.Tensor
        self.diag: torch.Tensor
        self.frozen_diagonal: torch.Tensor
        self.entry_local_row: torch.Tensor
        self.entry_col: torch.Tensor
        self.entry_val: torch.Tensor
        local_row = rank[entry_row] - level_start[entry_level]
        self.register_buffer("row_order", schedule.row_order, persistent=False)
        self.register_buffer("diag", diag, persistent=False)
        self.register_buffer("frozen_diagonal", diag.abs() <= diagonal_tol, persistent=False)
        self.register_buffer("entry_local_row", local_row[by_level], persistent=False)
        self.register_buffer("entry_col", entry_col[by_level], persistent=False)
        self.register_buffer("entry_val", entry_val[by_level], persistent=False)
        # One host transfer at build time buys sync-free slicing in every solve.
        self._level_sizes: tuple[int, ...] = tuple(level_sizes.tolist())
        counts = entry_counts.tolist()
        self._entry_bounds: tuple[int, ...] = (0, *itertools.accumulate(counts))

    def solve(
        self,
        target: torch.Tensor,
        *,
        active: torch.Tensor | None = None,
        current: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Solve the triangular system for ``target``.

        ``active``/``current`` add PyAMG's ``gauss_seidel_indexed`` masking: rows where
        ``active`` is ``False`` are excluded from this solve and instead frozen to their
        ``current`` value - distinct from the zero-diagonal freeze, which keeps using
        ``target``. A frozen row's own equation becomes the identity, but it still couples
        into other rows' equations through its frozen value.

        Args:
            target (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            active (torch.Tensor | None): Boolean mask of rows allowed to change, shape
                ``(n,)``. ``None`` (default) updates every row.
            current (torch.Tensor | None): Current iterate, shape matching ``target``,
                required whenever ``active`` excludes at least one row.

        Returns:
            torch.Tensor: Solution, same shape as ``target``.

        Raises:
            ValueError: If ``active`` excludes a row but ``current`` is not given.
        """
        batched = target.ndim == 2
        if active is None:
            frozen = self.frozen_diagonal
            freeze_value = target
        else:
            inactive = ~active
            if current is None:
                if bool(inactive.any()):
                    raise ValueError("current is required when active excludes at least one row")
                freeze_value = target
            else:
                freeze_value = torch.where(
                    inactive.unsqueeze(-1) if batched else inactive, current, target
                )
            frozen = self.frozen_diagonal | inactive

        x = torch.zeros_like(target)
        row_start = 0
        for level, size in enumerate(self._level_sizes):
            rows = self.row_order[row_start : row_start + size]
            row_start += size
            entries = slice(self._entry_bounds[level], self._entry_bounds[level + 1])
            rhs = target[rows]
            if entries.stop > entries.start:
                weights = self.entry_val[entries]
                gathered = x[self.entry_col[entries]]
                if batched:
                    weights = weights.unsqueeze(-1)
                contribution = torch.zeros_like(rhs).index_add_(
                    0, self.entry_local_row[entries], weights * gathered
                )
                rhs = rhs - contribution
            diag = self.diag[rows].unsqueeze(-1) if batched else self.diag[rows]
            is_frozen = frozen[rows].unsqueeze(-1) if batched else frozen[rows]
            x[rows] = torch.where(is_frozen, freeze_value[rows], rhs / diag)
        return x

    def with_identity_rows(self, frozen: torch.Tensor) -> PreparedTriangularSolve:
        """This substitution with the ``frozen`` rows replaced by identity rows.

        An identity row solves to its target, which is exactly the zero-pivot freeze, so
        the new substitution only widens that freeze mask; the schedule and the
        level-sorted entries are shared.

        Cost: ``W = 0``, one ``O(n)`` mask, ``S = 0``.

        Args:
            frozen (torch.Tensor): Boolean mask of rows replaced by identity rows, ``(n,)``.

        Returns:
            PreparedTriangularSolve: A new substitution; this one is unchanged.
        """
        masked = copy.copy(self)
        # ``copy.copy`` shares the buffer dict: give the copy its own before replacing one.
        masked._buffers = {**self._buffers, "frozen_diagonal": self.frozen_diagonal | frozen}
        return masked


def _triangle(matrix: torch.Tensor, direction: Literal["forward", "backward"]) -> torch.Tensor:
    """CSR copy of ``matrix`` keeping only its lower (forward) or upper (backward) half."""
    row = _expand_row_index(matrix)
    col = matrix.col_indices()
    keep = col <= row if direction == "forward" else col >= row
    # ``crow`` takes ``col``'s width: a CSR tensor needs both index arrays in one dtype, and
    # an int32 triangle keeps the MKL solve from narrowing int64 indices on every call.
    index_dtype = col.dtype
    counts = torch.zeros(matrix.shape[0] + 1, dtype=index_dtype, device=matrix.device)
    counts[1:] = torch.bincount(row[keep], minlength=matrix.shape[0])
    # A row-wise filter of a valid CSR is valid; checking it would add O(nnz) to the setup.
    return torch.sparse_csr_tensor(
        torch.cumsum(counts, 0, dtype=index_dtype),
        col[keep],
        matrix.values()[keep],
        matrix.shape,
        check_invariants=False,
    )


class LibraryTriangularSolve(nn.Module):
    """Triangular substitution through ``torch.triangular_solve`` on a CSR triangle.

    Solves the same system as ``PreparedTriangularSolve`` (``direction`` selects the half
    of ``matrix`` incl. the diagonal) with one library call per solve instead of a
    level-scheduled loop. It has no zero-pivot freeze and no ``active`` masking, so build
    it through ``prepare_triangular_solve``, which only picks it when every pivot is
    nonzero. The library call does not accept a tracked operand: a target or triangle that
    requires grad (off the supported contract, where autograd is unsupported) is solved by
    a level-scheduled ``PreparedTriangularSolve`` on the same triangle instead. That torch
    solve is built on the first such call and reused, because its level schedule is an
    ``O(n + nnz)`` host recurrence. A triangle that itself requires grad is the exception:
    the solve captures its values at construction, so it is rebuilt on every call.

    Cost:
        Symbols: ``T`` the stored triangle with ``nnz(T)`` entries, ``lv`` its dependency
        levels, ``w`` the index width, ``V = 8`` bytes per ``float64``.

        Setup:
            ``W = 0``, ``Q = z (V + w) + nnz(T) (V + w)``, ``D = ceil(log2 z) + 6``, ``L = 12``
            (unverified), ``S = 4`` (three boolean-mask compactions and the ``bincount``),
            extracting the triangle once.

            Complexity: ``O(z)`` time, ``O(nnz(T))`` memory.

            Roofline: integer-bound (``W = 0``, ``I = O(z)``); not a flop roofline.

            Work-depth: ``I/D = z / (ceil(log2 z) + 6)`` (parallel mask and prefix sum).
        Apply, per call with ``k`` columns:
            ``W = 2 nnz(T) k``, ``Q = nnz(T)(V + w) + (n + 1) w + 2 V n k``, ``D = lv`` (the
            library's own recurrence, analytic and hidden inside one kernel), ``L = 1`` (one library
            call, so the launch count does not grow with the dependency depth; a strided target adds
            one copy), ``S = 0``.

            Complexity: ``O(nnz(T) k)`` time, ``O(n k)`` workspace.

            Roofline: ``W/Q`` is about 0.11 flop per byte at ``k = 1``, ``w = 4`` and
            ``nnz(T) = 3n`` (5-point stencil), approaching ``2 / (V + w) = 0.17`` as
            ``nnz(T) / n`` grows (memory-bound).

            Work-depth: ``W/D = 2 nnz(T) k / lv``, the same depth limit as the
            level-scheduled solve, but without its per-level launch latency.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix, shape ``(n, n)``.
        direction (Literal["forward", "backward"]): Which triangular half to solve.
    """

    def __init__(
        self, matrix: torch.Tensor, direction: Literal["forward", "backward"] = "forward"
    ) -> None:
        """Extract and store the selected triangle."""
        super().__init__()
        _require_csr(matrix, "LibraryTriangularSolve")
        self._hold(_triangle(matrix, direction), direction)

    def _hold(self, triangle: torch.Tensor, direction: Literal["forward", "backward"]) -> None:
        """Bind an already extracted ``direction`` triangle."""
        self.triangle: torch.Tensor
        self.register_buffer("triangle", triangle, persistent=False)
        self._direction: Literal["forward", "backward"] = direction
        # A submodule once built, so ``.to()`` moves it with the triangle.
        self._level_scheduled_copy: PreparedTriangularSolve | None = None
        self._widened: native.TriangularSolver | None = None

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse)
        self._widened = None
        return self

    def __getstate__(self) -> dict[str, object]:
        """Pickle state without the extension's widened copy, which does not pickle."""
        return {**self.__dict__, "_widened": None}

    def export_copy(self) -> native.TriangularSolver | None:
        """The extension's float64 copy of the triangle for the native PCG loop, or ``None``.

        A triangle on the host is validated and widened to float64 once and
        cached until the next move, so a float64 solve can run a float32 factorization
        natively. The widened values are the stored ones exactly; only the arithmetic differs
        from the float32 torch substitution, by rounding.

        Returns:
            native.TriangularSolver | None: The extension's copy, or ``None`` for a triangle
                on another device or recorded by autograd.
        """
        triangle = self.triangle
        if not native.widenable(triangle.values()):
            return None
        if self._widened is None:
            self._widened = native.triangular_solver(triangle.to(torch.float64), self._direction)
        return self._widened

    def with_identity_rows(self, frozen: torch.Tensor) -> Self:
        """This substitution with the ``frozen`` rows replaced by identity rows.

        A frozen row solves to its target (PyAMG's ``gauss_seidel_indexed`` skip) and the
        other rows read that value through their own entries. The stored pattern is kept:
        a frozen row's off-diagonal entries become explicit zeros and its diagonal one, so
        the index arrays are shared and nothing is sorted. ``prepare_triangular_solve``
        builds this class only when every pivot is nonzero, so every row stores its
        diagonal. For a finite iterate the frozen row computes ``(t - 0) / 1 = t`` exactly
        and every other row keeps its entries, so the solve equals the one on the triangle
        without those zeros.

        Cost: ``W = 0``, ``Q = O(nnz(T)(V + w))`` (one pass over the stored entries),
        ``L`` a few elementwise kernels, ``S = 0``.

        Args:
            frozen (torch.Tensor): Boolean mask of rows replaced by identity rows, ``(n,)``.

        Returns:
            Self: A new substitution; this one is unchanged.
        """
        triangle = self.triangle
        row = _expand_row_index(triangle)
        col = triangle.col_indices()
        values = torch.where(frozen[row], (col == row).to(triangle.dtype), triangle.values())
        masked = type(self).__new__(type(self))
        nn.Module.__init__(masked)
        # Same pattern as ``triangle``, which is already valid.
        masked._hold(
            torch.sparse_csr_tensor(
                triangle.crow_indices(), col, values, triangle.shape, check_invariants=False
            ),
            self._direction,
        )
        return masked

    def _level_scheduled(self) -> PreparedTriangularSolve:
        """The off-contract level-scheduled torch solve on ``triangle``, built on first use."""
        if self.triangle.requires_grad:
            return PreparedTriangularSolve(self.triangle, self._direction)
        if self._level_scheduled_copy is None:
            self._level_scheduled_copy = PreparedTriangularSolve(self.triangle, self._direction)
        return self._level_scheduled_copy

    def solve(self, target: torch.Tensor) -> torch.Tensor:
        """Solve the triangular system for ``target`` (``(n,)`` or ``(n, k)``).

        Args:
            target (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.

        Returns:
            torch.Tensor: Solution, same shape as ``target``.
        """
        if target.requires_grad or self.triangle.requires_grad:
            return self._level_scheduled().solve(target)
        # The library call misreads a strided target (a column view of a block): copy it.
        column = target if target.ndim == 2 else target.unsqueeze(-1)
        column = column.contiguous()
        solution = torch.triangular_solve(
            column, self.triangle, upper=self._direction == "backward"
        ).solution
        return solution if target.ndim == 2 else solution.squeeze(-1)


class NativeTriangularSolve(LibraryTriangularSolve):
    """``LibraryTriangularSolve`` whose library call is a faer substitution on the host.

    Only the call differs: it holds a validated copy of the triangle in the extension
    (``u32`` indices when they fit) and solves ``k`` columns with one sequential sparse
    substitution, equal to the MKL solve to rounding. Everything else is inherited: the
    off-contract level-scheduled solve, ``with_identity_rows`` (which rebuilds the copy for its new values)
    and the contract that every pivot is nonzero. The copy exists only for a float64
    triangle on the host; without one, ``solve`` takes the inherited path. With one, a
    target off the host or not float64 raises ``NativeLoopUnavailable(OPERAND_OFF_PREPARED)``
    instead of running torch. ``.to()`` rebuilds the copy for
    the moved triangle, or drops it when the triangle no longer qualifies. The copy does not
    pickle: pickling drops it and a load rebuilds it, as ``.to()`` does.

    Cost:
        Symbols: ``T`` the stored triangle with ``nnz(T)`` entries, ``lv`` its dependency
        levels, ``w`` the index width (4 once the copy is narrowed), ``V = 8`` bytes per
        ``float64``.

        Setup:
            ``W = 0``, ``Q = z (V + w) + 2 nnz(T) (V + w)``, ``D = ceil(log2 z) + 6``, ``L = 13``
            (unverified), ``S = 4``: the inherited triangle extraction plus the extension's
            validation and copy of the triangle.

            Complexity: ``O(z)`` time, ``O(nnz(T))`` memory (two copies).

            Roofline: integer-bound (``W = 0``, ``I = O(z)``); not a flop roofline.

            Work-depth: ``I/D = z / (ceil(log2 z) + 6)`` (the copy is sequential, the
            extraction parallel).
        Apply, per call with ``k`` columns:
            ``W = 2 nnz(T) k``, ``Q = nnz(T)(V + w) + (n + 1) w + 6 V n k`` (the call also copies
            the right-hand side into column-major storage and back), ``D = n`` rows (a sequential
            substitution; the per-row dot is vectorised, not the rows), ``L = 1`` (one call), ``S =
            0``.

            Breakdown: When the levels are wide (mean width at least 4096 rows), the pool has more
            than one thread and ``k = 1``, the rows of each level run in parallel and ``D = lv``.

            Complexity: ``O(nnz(T) k)`` time, ``O(n k)`` workspace.

            Roofline: ``W/Q`` is about 0.07 flop per byte at ``k = 1``, ``w = 4`` and
            ``nnz(T) = 3n`` (5-point stencil), approaching ``2 / (V + w) = 0.17`` as
            ``nnz(T) / n`` grows, since the column-major copy adds ``6 V n k`` (memory-bound).

            Work-depth: ``W/D = 2 nnz(T) k / n``, one row's dot per step; ``2 nnz(T) / lv``
            on the wide-level parallel path.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix, shape ``(n, n)``.
        direction (Literal["forward", "backward"]): Which triangular half to solve.
    """

    def _hold(self, triangle: torch.Tensor, direction: Literal["forward", "backward"]) -> None:
        """Bind the triangle and its native copy."""
        super()._hold(triangle, direction)
        self._handle = self._native_copy()

    def _native_copy(self) -> native.TriangularSolver | None:
        """The extension's copy of ``triangle``, or ``None`` when it does not qualify."""
        triangle = self.triangle
        if not native.host_operand(triangle.values()):
            return None
        return native.triangular_solver(triangle, self._direction)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse)
        self._handle = self._native_copy()
        return self

    def __getstate__(self) -> dict[str, object]:
        """Pickle state without the extension's copy, which does not pickle."""
        return {**super().__getstate__(), "_handle": None}

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore the pickled state and rebuild the extension's copy, as ``.to()`` does."""
        super().__setstate__(state)
        self._handle = self._native_copy()

    @property
    def native_copy(self) -> native.TriangularSolver | None:
        """The extension's copy of ``triangle``, or ``None`` when it does not qualify."""
        return self._handle

    def export_copy(self) -> native.TriangularSolver | None:
        """``native_copy`` when it exists, else the widened copy of the base class."""
        handle = self._handle
        return handle if handle is not None else super().export_copy()

    def _native_takes(self, target: torch.Tensor) -> bool:
        """Whether the native copy may solve ``target``: right row count, on the host."""
        if target.shape[0] != self.triangle.shape[0]:
            return False
        return native.host_operand(target)

    def solve(self, target: torch.Tensor) -> torch.Tensor:
        """Solve the triangular system for ``target`` (``(n,)`` or ``(n, k)``).

        Args:
            target (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.

        Returns:
            torch.Tensor: Solution, same shape as ``target``.
        """
        handle = self._handle
        if handle is None:
            return super().solve(target)
        if not self._native_takes(target):
            raise NativeLoopUnavailable(RefusalReason.OPERAND_OFF_PREPARED)
        column = target if target.ndim == 2 else target.unsqueeze(-1)
        solution = native.triangular_solve(handle, column)
        return solution if target.ndim == 2 else solution.squeeze(-1)


TriangularSolver = NativeTriangularSolve | LibraryTriangularSolve | PreparedTriangularSolve
"""Any prepared substitution: both expose ``solve(target)`` with identical results."""

TriangularSolverFactory = Callable[
    [torch.Tensor, Literal["forward", "backward"], float], TriangularSolver
]
"""Builds a prepared substitution for ``(matrix, direction, diagonal_tol)``."""


def _level_scheduled(
    matrix: torch.Tensor, direction: Literal["forward", "backward"], diagonal_tol: float
) -> TriangularSolver:
    return PreparedTriangularSolve(matrix, direction, diagonal_tol)


def _unless_zero_pivot(
    matrix: torch.Tensor,
    direction: Literal["forward", "backward"],
    diagonal_tol: float,
    solver_class: type[LibraryTriangularSolve],
) -> TriangularSolver:
    # One host read at setup; the library call has no zero-pivot freeze.
    if matrix.shape[0] == 0 or bool((sparse_diagonal(matrix).abs() <= diagonal_tol).any()):
        return _level_scheduled(matrix, direction, diagonal_tol)
    return solver_class(matrix, direction)


def _library_unless_zero_pivot(
    matrix: torch.Tensor, direction: Literal["forward", "backward"], diagonal_tol: float
) -> TriangularSolver:
    return _unless_zero_pivot(matrix, direction, diagonal_tol, LibraryTriangularSolve)


# Float32 operands keep the library call: the extension is float64-only.
@native.unless_eligible(_library_unless_zero_pivot)
def _native_unless_zero_pivot(
    matrix: torch.Tensor, direction: Literal["forward", "backward"], diagonal_tol: float
) -> TriangularSolver:
    return _unless_zero_pivot(matrix, direction, diagonal_tol, NativeTriangularSolve)


TRIANGULAR_SOLVER_BY_DEVICE: Mapping[str, TriangularSolverFactory] = MappingProxyType(
    {"cpu": _native_unless_zero_pivot, "cuda": _library_unless_zero_pivot}
)
"""The one place that maps a device type to its triangular-solve implementation.

Unlisted device types get the level-scheduled ``PreparedTriangularSolve``. ``"cpu"`` runs
``NativeTriangularSolve`` (a faer substitution in the extension) for a float64 operand
outside autograd and ``torch.triangular_solve`` (MKL) otherwise; ``"cuda"`` uses cuSPARSE
``SpSV``, which runs the whole substitution in one call instead of about 13 launches per
dependency level. The library solves are 0.28 ms against 14.7 ms level-scheduled per IC(0)
apply at n = 10000, equal to rounding. ROCm also reports as ``"cuda"`` and is unsupported:
its library solve faults on the second call (gfx1030, rocm7.2). Callers never branch on the device; they call
``prepare_triangular_solve``."""


def prepare_triangular_solve(
    matrix: torch.Tensor,
    direction: Literal["forward", "backward"] = "forward",
    diagonal_tol: float = ZERO_PIVOT_TOL,
) -> TriangularSolver:
    """Prepare the substitution registered for ``matrix``'s device type.

    Resolved once, at setup (or when a holder moves to another device); ``solve`` itself
    never consults the device. See ``TRIANGULAR_SOLVER_BY_DEVICE``.

    Cost:
        ``W = 2 n``, ``Q = z (V + w) + 3 V n``, ``D = ceil(log2 n) + 6``, ``L = 4``, ``S = 1``,
        with ``z = nnz``: the zero-pivot test reads the diagonal (``sparse_diagonal``, its
        own cost added), takes ``abs`` and a compare, and reads one ``any`` back to the host
        (CPU and CUDA entries only). The chosen class's ``Setup`` is added in full:
        ``PreparedTriangularSolve`` on a zero pivot or another device,
        ``LibraryTriangularSolve`` (MKL or cuSPARSE) or ``NativeTriangularSolve`` otherwise.

        Complexity: ``O(n)`` for the test, then the chosen class's setup.

        Roofline: ``W/Q`` is about 0.05 flop per byte (memory-bound).

        Work-depth: ``W/D = 2 n / (ceil(log2 n) + 6)`` (parallel reduction).

    Args:
        matrix (torch.Tensor): Sparse CSR matrix, shape ``(n, n)``.
        direction (Literal["forward", "backward"]): Which triangular half to solve.
        diagonal_tol (float): Diagonal magnitude below this counts as a zero pivot.

    Returns:
        TriangularSolver: An object with ``solve(target)``.
    """
    _require_csr(matrix, "prepare_triangular_solve")
    factory = dispatch(TRIANGULAR_SOLVER_BY_DEVICE, matrix.device, _level_scheduled)
    return factory(matrix, direction, diagonal_tol)
