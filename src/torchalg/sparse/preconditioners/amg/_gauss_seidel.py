"""Sparse-CSR symmetric Gauss-Seidel, prepared once per matrix.

No factorization step: each sweep is a direct triangular solve against ``A``'s own
entries, split by position relative to the diagonal. Mirrors the dense
``_relaxation.py``'s D/L/U convention: forward sweep solves ``(D + L) x_new = rhs - U @
x_old``, backward solves ``(D + U) x_new = rhs - L @ x_old``, one iteration = one forward
sweep followed by one backward sweep.

``prepare_csr_gauss_seidel`` does every computation on the matrix once and returns a
frozen prepared object; ``smooth``/``smooth_from_zero`` then only sweep. It resolves the
implementation per device (``GAUSS_SEIDEL_BY_DEVICE``): on the CPU a float64 matrix
gets ``NativeSymmetricGaussSeidel``, whose sweeps run in the extension,
equal to the torch sweeps below to rounding for either ``SweepProducts``; its setups build
the same hierarchies, but not bit-identical ones. Every other case gets the torch sweeps,
``PreparedSymmetricGaussSeidel``, described in the rest of this docstring.

In the torch sweeps every sweep is a vendor triangular solve (``kernels.triangular.prepare_triangular_solve``,
resolved per device through ``TRIANGULAR_SOLVER_BY_DEVICE``) on int32-indexed triangles.

The caller picks how a sweep gets its strict-triangle products (``SweepProducts``).
With ``FROM_SOLVES`` and every pivot nonzero, each solve satisfies its triangular system,
so the products come from the solves themselves: ``(D + L) x_f = rhs - U x_old`` gives
``rhs - L x_f = U x_old + D x_f``, and ``(D + U) x_b = t_b`` gives ``U x_b = t_b - D x_b``.
A call then applies ``U`` once (to the incoming iterate) and no strict product per step;
the results agree with the explicit products to rounding (about ``1e-16``). ``EXPLICIT``
applies ``L`` and ``U`` every sweep. Setup stages (compatible relaxation, adaptive and
bootstrap test-vector relaxation, their setup cycles) use ``EXPLICIT``: their coarsening
and fitting amplify that rounding to ``1e-10`` in the built hierarchy, so explicit
products keep setups bit-identical to the textbook sweep. The solve-time smoother uses
``FROM_SOLVES``, where the rounding stays at ``1e-16``. A zero pivot freezes its row to
the target, which breaks both identities, so such a matrix always applies the products
explicitly.

A masked sweep (``rows=``, the adaptive smoothed-aggregation general stage) runs on
triangles whose frozen rows are identity rows, solved for the target ``current`` on those
rows - the same construction as the dense ``_relaxation._prepare_sweep``. Its mask is
drawn from the iterate (the nonzero rows of a prolongated candidate), so it differs on
every call and a per-mask cache would never hit. Each call instead derives both
identity-row solves from the prepared ones (``with_identity_rows``): the vendor triangles
keep their pattern and only their values are masked, a level-scheduled solve only widens
its freeze mask, so no triangle is sorted or rebuilt. Callers that relax the same matrix
many times (smoothers, compatible relaxation, adaptive setup stages) hold one prepared
object per matrix instead of rebuilding per call.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum, auto
from functools import cache, partial
from types import MappingProxyType

import torch

from torchalg.execution import dispatch
from torchalg.sparse.kernels.diagonal import sparse_diagonal
from torchalg.sparse.kernels.triangular import (
    ZERO_PIVOT_TOL,
    TriangularSolver,
    _expand_row_index,
    _require_csr,
    prepare_triangular_solve,
)
from torchalg.utils import native
from torchalg.utils.csr_index import compact_csr_indices
from torchalg.utils.device import moved_tensor


def _strict_triangle(
    row_index: torch.Tensor, matrix: torch.Tensor, keep: torch.Tensor
) -> torch.Tensor:
    """CSR matrix of the stored entries of ``matrix`` selected by ``keep``.

    Args:
        row_index (torch.Tensor): Row of each stored entry of ``matrix``.
        matrix (torch.Tensor): Sparse CSR matrix ``A``, shape ``(n, n)``.
        keep (torch.Tensor): Boolean mask over the stored entries.

    Returns:
        torch.Tensor: Row-wise filter of ``matrix`` (int32 indices where they fit).
    """
    n = matrix.shape[0]
    crow = torch.zeros(n + 1, dtype=row_index.dtype, device=matrix.device)
    crow[1:] = torch.cumsum(torch.bincount(row_index[keep], minlength=n), 0)
    # A row-wise filter of a valid CSR is valid; checking it would add O(nnz) to the setup.
    triangle = torch.sparse_csr_tensor(
        crow,
        matrix.col_indices()[keep],
        matrix.values()[keep],
        matrix.shape,
        check_invariants=False,
    )
    return compact_csr_indices(triangle)


class SweepProducts(Enum):
    """How a sweep gets the strict-triangle products ``L x`` and ``U x``.

    Attributes:
        FROM_SOLVES: Read them off the triangular solves (solve-time smoothing).
        EXPLICIT: Apply ``L`` and ``U`` every sweep (setup stages, bit-identical setups).
    """

    FROM_SOLVES = auto()
    EXPLICIT = auto()


@dataclass(frozen=True, slots=True)
class _ProductsFromSolves:
    """Every pivot is nonzero and ``FROM_SOLVES`` was chosen: sweeps skip strict products.

    Attributes:
        diagonal (torch.Tensor): ``D``, the diagonal of ``A``, shape ``(n,)``.
    """

    diagonal: torch.Tensor


@dataclass(frozen=True, slots=True)
class _ExplicitProducts:
    """Sweeps apply ``L`` and ``U``: ``EXPLICIT`` was chosen or some pivot is zero.

    Attributes:
        frozen (torch.Tensor): Boolean mask of the zero-pivot rows, which freeze to the
            target, shape ``(n,)``; all ``False`` when every pivot is nonzero.
    """

    frozen: torch.Tensor


def _as_column(diagonal: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return diagonal.unsqueeze(-1) if like.ndim == 2 else diagonal


@dataclass(frozen=True, slots=True)
class PreparedSymmetricGaussSeidel:
    """Symmetric Gauss-Seidel bound to one sparse CSR matrix.

    Create with ``prepare_csr_gauss_seidel``; every field is computed from the
    matrix once and captures its values.

    Attributes:
        matrix (torch.Tensor): The sparse CSR matrix ``A``, shape ``(n, n)``, with
            int32 indices where it fits.
        upper (torch.Tensor): Strict upper triangle ``U`` as sparse CSR.
        lower (torch.Tensor): Strict lower triangle ``L`` as sparse CSR (explicit and
            masked sweeps only).
        forward (TriangularSolver): ``(D + L)`` substitution of the forward sweep.
        backward (TriangularSolver): ``(D + U)`` substitution of the backward sweep.
        products (_ProductsFromSolves | _ExplicitProducts): How a sweep gets its
            strict-triangle products.

    Cost:
        Apply, one symmetric iteration (forward plus backward sweep), ``k`` columns,
        ``z = nnz``, ``V = 8`` bytes per ``float64``, ``w`` the index width,
        ``lv_f`` and ``lv_b`` the dependency levels of ``D + L`` and ``D + U``.
        Products from the solves: ``W = (2(z + n) + 5n)k`` per iteration (two
        triangular solves plus three ``O(n)`` vector kernels: one subtraction and
        two ``addcmul``), plus ``(z - n)k`` once per ``smooth`` call for ``U x``;
        ``smooth_from_zero`` applies no strict product. ``Q = (z + n)(V + w)`` per
        iteration plus ``O(Vnk)`` vector passes, ``D = lv_f + lv_b + 3`` (each solve
        is a recurrence over its levels), ``L = 5`` per iteration plus one per
        ``smooth`` call, and ``S = 0``.
        Explicit products (setup stages, zero pivots): two strict-triangle products
        per iteration, ``W = (4z + 2n)k``, ``Q = 2z(V + w)`` per iteration,
        ``D = lv_f + lv_b + 2 ceil(log2 m) + O(1)`` (``m`` the largest row count),
        ``L = 6`` per iteration, one product fewer for ``smooth_from_zero``.
        A masked call (``rows=``) masks the values of its two triangles once
        (``W = 0``, ``Q = O(z(V + w))``, ``L = 18``, no sort) and then sweeps at
        ``L = 8`` per iteration.
        Roofline: ``W/Q`` is about 0.16 flop per byte (memory-bound).
        Work-depth: ``W/D = (2z + 7n)k / (lv_f + lv_b)``, about ``10^3`` at
        ``nnz/n`` near 37, far below SpMV and Jacobi: the depth, not the flops,
        limits parallel speed-up. The library solves keep ``L`` independent of the
        depth; on a device without a registered library solve each solve is
        level-scheduled (``PreparedTriangularSolve``, ``L = O(lv)``).
    """

    matrix: torch.Tensor
    upper: torch.Tensor
    lower: torch.Tensor
    forward: TriangularSolver
    backward: TriangularSolver
    products: _ProductsFromSolves | _ExplicitProducts

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return ``rhs - A x`` with the bound level matrix.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape as ``rhs``.

        Returns:
            torch.Tensor: Residual, same shape as ``rhs``.
        """
        return rhs - self.matrix @ x

    def smooth(
        self,
        rhs: torch.Tensor,
        x: torch.Tensor,
        steps: int,
        *,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply ``steps`` symmetric Gauss-Seidel iterations from ``x``.

        Cost: per iteration two vendor triangular solves; ``U x`` once per call with products
        from the solves, two strict-triangle products per iteration otherwise (class
        ``Cost:``).

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape; not modified.
            steps (int): Number of symmetric iterations.
            rows (torch.Tensor | None): If given, only these rows (indices) are
                updated - sparse sibling of the dense indexed sweep (PyAMG's
                ``gauss_seidel_indexed``). Rows outside ``rows`` stay frozen
                at their current value for the whole call.

        Returns:
            torch.Tensor: Updated iterate, same shape as ``x``.
        """
        if steps == 0:
            return x.clone()
        if rows is not None:
            return self._smooth_masked(rhs, x, steps, rows)
        match self.products:
            case _ProductsFromSolves(diagonal=diagonal):
                return self._exact_sweeps(rhs, self.upper @ x, steps, diagonal)
            case _ExplicitProducts():
                return self._explicit_sweeps(rhs, x, steps)

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` symmetric iterations from the zero guess.

        The first forward sweep's right-hand side is ``rhs - U @ 0 = rhs``, so
        that strict-triangle matvec is skipped.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            steps (int): Number of symmetric iterations.

        Returns:
            torch.Tensor: Iterate after ``steps`` iterations, same shape as ``rhs``.
        """
        if steps == 0:
            return torch.zeros_like(rhs)
        match self.products:
            case _ProductsFromSolves(diagonal=diagonal):
                return self._exact_sweeps(rhs, None, steps, diagonal)
            case _ExplicitProducts():
                x = self.backward.solve(rhs - self.lower @ self.forward.solve(rhs))
                return self._explicit_sweeps(rhs, x, steps - 1)

    def _exact_sweeps(
        self,
        rhs: torch.Tensor,
        upper_x: torch.Tensor | None,
        steps: int,
        diagonal: torch.Tensor,
    ) -> torch.Tensor:
        """Sweep pairs whose strict-triangle products come from the solves.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            upper_x (torch.Tensor | None): ``U x_old``, or ``None`` for the zero iterate.
            steps (int): Number of symmetric iterations, at least one.
            diagonal (torch.Tensor): ``D``, shape ``(n,)``.

        Returns:
            torch.Tensor: Iterate after ``steps`` iterations.
        """
        d = _as_column(diagonal, rhs)
        x = rhs
        for _ in range(steps):
            if upper_x is None:
                # ``rhs - L x_f = D x_f`` when ``x_old = 0``.
                x_forward = self.forward.solve(rhs)
                backward_target = d * x_forward
            else:
                # ``rhs - L x_f = U x_old + D x_f``.
                x_forward = self.forward.solve(rhs - upper_x)
                backward_target = torch.addcmul(upper_x, d, x_forward)
            x = self.backward.solve(backward_target)
            # ``U x_b = t_b - D x_b``: the next forward sweep's strict product.
            upper_x = torch.addcmul(backward_target, d, x, value=-1)
        return x

    def _explicit_sweeps(self, rhs: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
        """Sweep pairs with explicit strict-triangle products.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape.
            steps (int): Number of symmetric iterations.

        Returns:
            torch.Tensor: Iterate after ``steps`` iterations.
        """
        for _ in range(steps):
            x_forward = self.forward.solve(rhs - self.upper @ x)
            x = self.backward.solve(rhs - self.lower @ x_forward)
        return x

    def _smooth_masked(
        self, rhs: torch.Tensor, x: torch.Tensor, steps: int, rows: torch.Tensor
    ) -> torch.Tensor:
        """Sweep only ``rows``; every other row keeps its value from ``x``.

        Inactive rows and zero-pivot rows become identity rows of both triangles; the
        target on an inactive row is its current value, on a zero-pivot row the sweep's own
        target (the unmasked freeze).

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape.
            steps (int): Number of symmetric iterations, at least one.
            rows (torch.Tensor): Indices of the updatable rows.

        Returns:
            torch.Tensor: Iterate after ``steps`` iterations.
        """
        inactive = torch.ones(self.matrix.shape[0], dtype=torch.bool, device=x.device)
        inactive[rows] = False
        frozen = inactive
        if isinstance(self.products, _ExplicitProducts):
            frozen = frozen | self.products.frozen
        forward = self.forward.with_identity_rows(frozen)
        backward = self.backward.with_identity_rows(frozen)
        keep = _as_column(inactive, x)
        for _ in range(steps):
            x_forward = forward.solve(torch.where(keep, x, rhs - self.upper @ x))
            x = backward.solve(torch.where(keep, x_forward, rhs - self.lower @ x_forward))
        return x

    def moved_to(self, device: torch.device, dtype: torch.dtype) -> SymmetricGaussSeidel:
        """Prepare the matrix again on ``device`` in ``dtype`` (see ``_reprepared``).

        Args:
            device (torch.device): Target device.
            dtype (torch.dtype): Target floating dtype.

        Returns:
            SymmetricGaussSeidel: The sweeps registered for the target.
        """
        products = (
            SweepProducts.FROM_SOLVES
            if isinstance(self.products, _ProductsFromSolves)
            else SweepProducts.EXPLICIT
        )
        return _reprepared(self.matrix, products, device, dtype)


@dataclass(frozen=True, slots=True)
class _ColorClass:
    """The rows of one colour class and their split of ``A``, for the multicolour sweeps.

    Attributes:
        rows (torch.Tensor): int64 rows of the class, ascending, shape ``(m,)``.
        before (torch.Tensor): Sparse CSR ``(m, n)``: the rows' entries in columns of an
            earlier colour.
        after (torch.Tensor): Sparse CSR ``(m, n)``: their entries in columns of a later
            colour.
        pivot (torch.Tensor): The rows' diagonal, ``1`` on frozen rows, shape ``(m,)``.
        frozen (torch.Tensor): Boolean mask of the zero-pivot rows, which take their
            target unscaled, shape ``(m,)``.
    """

    rows: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    pivot: torch.Tensor
    frozen: torch.Tensor


@dataclass(frozen=True, slots=True)
class PreparedMulticolorGaussSeidel:
    """Multicolour symmetric Gauss-Seidel on torch kernels, for any device and dtype.

    The rows of one greedy colour class (``native.greedy_coloring``) never read each
    other, so each class updates at once: a forward sweep visits the classes in
    ascending colour, the backward sweep in descending colour. Row ``i`` of colour ``c``
    takes ``((b_i - after_i) - before_i) / a_ii`` forward and ``((b_i - before_i) -
    after_i) / a_ii`` backward, ``before_i`` and ``after_i`` its products over the
    columns of earlier and later colours; a zero pivot takes ``b_i - after_i`` forward and
    ``b_i - before_i`` backward. That is the extension's multicolour sweep
    (``native.gauss_seidel(..., "multicolor")``) expression for expression, equal to
    rounding (the products sum in another order). A different linear operator from the
    natural-order ``PreparedSymmetricGaussSeidel``.

    Attributes:
        matrix (torch.Tensor): The sparse CSR matrix ``A``, int32 indices where they fit.
        classes (tuple[_ColorClass, ...]): The colour classes, ascending.
    """

    matrix: torch.Tensor
    classes: tuple[_ColorClass, ...]

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return ``rhs - A x`` with the bound level matrix.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape as ``rhs``.

        Returns:
            torch.Tensor: Residual, same shape as ``rhs``.
        """
        return rhs - self.matrix @ x

    def smooth(
        self,
        rhs: torch.Tensor,
        x: torch.Tensor,
        steps: int,
        *,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply ``steps`` symmetric multicolour iterations from ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape; not modified.
            steps (int): Number of symmetric iterations.
            rows (torch.Tensor | None): If given, only these rows are updated; every other
                row keeps its value from ``x``.

        Returns:
            torch.Tensor: Updated iterate, same shape as ``x``.
        """
        if steps == 0:
            return x.clone()
        active = None
        if rows is not None:
            active = torch.zeros(self.matrix.shape[0], dtype=torch.bool, device=x.device)
            active[rows] = True
        for _ in range(steps):
            for color in self.classes:
                x = _update_class(color, color.after, color.before, rhs, x, active)
            for color in reversed(self.classes):
                x = _update_class(color, color.before, color.after, rhs, x, active)
        return x

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` symmetric multicolour iterations from the zero guess.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            steps (int): Number of symmetric iterations.

        Returns:
            torch.Tensor: Iterate after ``steps`` iterations, same shape as ``rhs``.
        """
        return self.smooth(rhs, torch.zeros_like(rhs), steps)

    def moved_to(self, device: torch.device, dtype: torch.dtype) -> SymmetricGaussSeidel:
        """Prepare the matrix again on ``device`` in ``dtype`` (see ``_reprepared``).

        Args:
            device (torch.device): Target device.
            dtype (torch.dtype): Target floating dtype.

        Returns:
            SymmetricGaussSeidel: The sweeps registered for the target.
        """
        return _reprepared(self.matrix, SweepProducts.EXPLICIT, device, dtype, "multicolor")


def _update_class(
    color: _ColorClass,
    first: torch.Tensor,
    fresh: torch.Tensor,
    rhs: torch.Tensor,
    x: torch.Tensor,
    active: torch.Tensor | None,
) -> torch.Tensor:
    """``x`` with the rows of ``color`` updated, the ``first`` product subtracted first.

    Args:
        color (_ColorClass): The class to update.
        first (torch.Tensor): The class's product carried from the previous sweep.
        fresh (torch.Tensor): The class's product over the rows this sweep has updated.
        rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
        x (torch.Tensor): Current iterate, same shape.
        active (torch.Tensor | None): Boolean ``(n,)`` mask of the updatable rows.

    Returns:
        torch.Tensor: A new iterate; ``x`` is not modified.
    """
    target = rhs[color.rows] - first @ x
    value = torch.where(
        _as_column(color.frozen, x), target, (target - fresh @ x) / _as_column(color.pivot, x)
    )
    if active is not None:
        value = torch.where(_as_column(active[color.rows], x), value, x[color.rows])
    return x.index_copy(0, color.rows, value)


def _class_rows(
    matrix: torch.Tensor, keep: torch.Tensor, local_row: torch.Tensor, m: int
) -> torch.Tensor:
    """CSR ``(m, n)`` of the stored entries selected by ``keep``, rows renumbered.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix ``A``, shape ``(n, n)``.
        keep (torch.Tensor): Boolean mask over the stored entries, all in one class.
        local_row (torch.Tensor): Each stored entry's row position within its class.
        m (int): Rows in the class.

    Returns:
        torch.Tensor: The selected entries, int32 indices where they fit.
    """
    crow = torch.zeros(m + 1, dtype=torch.int64, device=matrix.device)
    crow[1:] = torch.cumsum(torch.bincount(local_row[keep], minlength=m), 0)
    # Rows of a valid CSR, filtered and kept in order, are valid; a check is O(nnz).
    rows = torch.sparse_csr_tensor(
        crow,
        matrix.col_indices()[keep].to(torch.int64),
        matrix.values()[keep],
        (m, matrix.shape[1]),
        check_invariants=False,
    )
    return compact_csr_indices(rows)


def _prepare_torch_multicolor(matrix: torch.Tensor) -> PreparedMulticolorGaussSeidel:
    """Colour ``matrix`` and split each class's rows by the colour of their columns.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix ``A``, shape ``(n, n)``.

    Returns:
        PreparedMulticolorGaussSeidel: Reusable sweeps over ``matrix``.
    """
    color = native.greedy_coloring(matrix).to(matrix.device)
    row_index = _expand_row_index(matrix)
    row_color, col_color = color[row_index], color[matrix.col_indices()]
    diagonal = sparse_diagonal(matrix)
    frozen = diagonal.abs() <= ZERO_PIVOT_TOL
    pivot = torch.where(frozen, torch.ones_like(diagonal), diagonal)
    position = torch.zeros_like(color)
    classes: list[_ColorClass] = []
    for c in range(int(color.max()) + 1 if color.numel() else 0):
        rows = torch.nonzero(color == c).squeeze(-1)
        position[rows] = torch.arange(rows.numel(), device=matrix.device)
        local_row = position[row_index]
        in_class = row_color == c
        classes.append(
            _ColorClass(
                rows=rows,
                before=_class_rows(matrix, in_class & (col_color < c), local_row, rows.numel()),
                after=_class_rows(matrix, in_class & (col_color > c), local_row, rows.numel()),
                pivot=pivot[rows],
                frozen=frozen[rows],
            )
        )
    return PreparedMulticolorGaussSeidel(compact_csr_indices(matrix), tuple(classes))


@dataclass(frozen=True, slots=True)
class NativeSymmetricGaussSeidel:
    """Symmetric Gauss-Seidel whose sweeps run in the extension on the host.

    Same sweeps as ``PreparedSymmetricGaussSeidel``, equal to rounding: each row reads
    its strict-triangle products off the previous sweep, so one iteration streams every
    stored entry once, and a call is one extension call however many steps it takes.
    ``products`` does not change the native sweep; it only selects the torch sweeps that
    ``torch_sweeps`` builds, on the first call with an operand the extension does not take:
    an operand off the host or not float64. A block of ``k > 1`` columns runs one native
    block sweep that reads each row's entries once for all columns, column ``j`` bitwise
    the one-column sweep; under a ``rows=`` mask it sweeps the columns one at a time.

    Cost:
        Apply, one symmetric iteration of ``k`` columns, ``z = nnz``, ``V = 8`` bytes per
        ``float64``, ``w`` the index width: ``W = k(2(z - n) + 4n)`` (each off-diagonal
        entry once per column, plus the row updates), plus ``k(z - n)`` once per
        ``smooth`` call for ``U x``; ``Q = zw + kzV`` per iteration (the structure once,
        the values per column) plus ``O(Vnk)`` copies in and out, ``D = 2n`` (the rows are
        a sequential recurrence), ``L = 1`` per call and ``S = 0``. Masking ``rows=`` adds
        one ``O(n)`` boolean scatter and reads the matrix once per column.
        Roofline: ``W/Q`` is about 0.17 flop per byte (memory-bound).
        Work-depth: ``W/D = (z - n) / n``, one row's dot per step.

    Attributes:
        matrix (torch.Tensor): The sparse CSR matrix ``A`` with int32 indices where it
            fits, for ``residual``.
        handle (native.GaussSeidel): The extension's validated copy of ``A``.
        products (SweepProducts): The products the torch sweeps were asked for, kept so a
            move prepares the same sweeps on its target.
        order (native.SweepOrder): The row order of each iteration; ``"multicolor"``
            updates each colour class's rows in parallel on ``torch.get_num_threads()``
            threads, and its torch sweeps are ``PreparedMulticolorGaussSeidel``.
        torch_sweeps (Callable[[], PreparedSymmetricGaussSeidel]): Builds, once, the torch
            sweeps for operands the extension does not take.
    """

    matrix: torch.Tensor
    handle: native.GaussSeidel
    products: SweepProducts
    order: native.SweepOrder
    torch_sweeps: Callable[[], TorchGaussSeidel]

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return ``rhs - A x`` with the bound level matrix.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape as ``rhs``.

        Returns:
            torch.Tensor: Residual, same shape as ``rhs``.
        """
        return rhs - self.matrix @ x

    def _takes(self, *operands: torch.Tensor) -> bool:
        # Every host float64 shape goes native: a sequential leaf (ruling 0036). A block of
        # several columns runs one block sweep, each entry read once for all columns.
        return all(native.host_operand(t) for t in operands)

    def _sweep(
        self,
        rhs: torch.Tensor,
        x: torch.Tensor | None,
        steps: int,
        rows: torch.Tensor | None,
    ) -> torch.Tensor:
        active = None
        if rows is not None:
            active = torch.zeros(self.matrix.shape[0], dtype=torch.bool)
            active[rows] = True
        if rhs.ndim == 2:
            return native.gauss_seidel_smooth(self.handle, rhs, x, steps, active)
        start = None if x is None else x.unsqueeze(-1)
        block = native.gauss_seidel_smooth(self.handle, rhs.unsqueeze(-1), start, steps, active)
        return block.squeeze(-1)

    def smooth(
        self,
        rhs: torch.Tensor,
        x: torch.Tensor,
        steps: int,
        *,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply ``steps`` symmetric Gauss-Seidel iterations from ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape; not modified.
            steps (int): Number of symmetric iterations.
            rows (torch.Tensor | None): If given, only these rows (indices) are updated;
                every other row keeps its value from ``x``.

        Returns:
            torch.Tensor: Updated iterate, same shape as ``x``.
        """
        if steps == 0:
            return x.clone()
        if not self._takes(rhs, x):
            return self.torch_sweeps().smooth(rhs, x, steps, rows=rows)
        return self._sweep(rhs, x, steps, rows)

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` symmetric iterations from the zero guess, skipping ``U @ 0``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            steps (int): Number of symmetric iterations.

        Returns:
            torch.Tensor: Iterate after ``steps`` iterations, same shape as ``rhs``.
        """
        if steps == 0:
            return torch.zeros_like(rhs)
        if not self._takes(rhs):
            return self.torch_sweeps().smooth_from_zero(rhs, steps)
        return self._sweep(rhs, None, steps, None)

    def moved_to(self, device: torch.device, dtype: torch.dtype) -> SymmetricGaussSeidel:
        """Prepare the matrix again on ``device`` in ``dtype`` (see ``_reprepared``).

        Args:
            device (torch.device): Target device.
            dtype (torch.dtype): Target floating dtype.

        Returns:
            SymmetricGaussSeidel: The sweeps registered for the target.
        """
        return _reprepared(self.matrix, self.products, device, dtype, self.order)

    def __reduce__(
        self,
    ) -> tuple[GaussSeidelFactory, tuple[torch.Tensor, SweepProducts, native.SweepOrder]]:
        """Pickle as the matrix, products and order: the extension's copy does not pickle.

        Returns:
            tuple[GaussSeidelFactory, tuple[torch.Tensor, SweepProducts, native.SweepOrder]]:
                A load prepares the matrix again through the registry, as a move does.
        """
        return (prepare_csr_gauss_seidel, (self.matrix, self.products, self.order))


TorchGaussSeidel = PreparedSymmetricGaussSeidel | PreparedMulticolorGaussSeidel
"""The torch sweeps of either order."""

SymmetricGaussSeidel = TorchGaussSeidel | NativeSymmetricGaussSeidel
"""Any prepared symmetric Gauss-Seidel: each exposes ``residual``, ``smooth`` and
``smooth_from_zero``; the implementations of one order agree to rounding."""

GaussSeidelFactory = Callable[
    [torch.Tensor, SweepProducts, native.SweepOrder], SymmetricGaussSeidel
]
"""Builds prepared symmetric Gauss-Seidel for ``(matrix, products, order)``."""


def _prepare_torch(
    matrix: torch.Tensor, products: SweepProducts, order: native.SweepOrder = "natural"
) -> TorchGaussSeidel:
    """Prepare the torch sweeps of ``order``.

    Natural order: split ``matrix`` into its strict triangles and prepare both vendor
    substitutions. Multicolour: ``_prepare_torch_multicolor``, which ignores ``products``.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix ``A``, shape ``(n, n)``.
        products (SweepProducts): How a natural sweep gets its strict-triangle products; a
            zero pivot forces ``EXPLICIT``.
        order (native.SweepOrder): The row order of each iteration.

    Returns:
        TorchGaussSeidel: Reusable sweeps over ``matrix``.
    """
    if order == "multicolor":
        return _prepare_torch_multicolor(matrix)
    # int32 triangles: the CPU library solve otherwise narrows int64 indices on every call.
    compact = compact_csr_indices(matrix)
    row_index = _expand_row_index(matrix)
    col = matrix.col_indices()
    diagonal = sparse_diagonal(matrix)
    zero_pivot = diagonal.abs() <= ZERO_PIVOT_TOL
    sweep_products: _ProductsFromSolves | _ExplicitProducts = _ExplicitProducts(zero_pivot)
    if products is SweepProducts.FROM_SOLVES and not bool(zero_pivot.any()):
        sweep_products = _ProductsFromSolves(diagonal)
    return PreparedSymmetricGaussSeidel(
        matrix=compact,
        upper=_strict_triangle(row_index, matrix, col > row_index),
        lower=_strict_triangle(row_index, matrix, col < row_index),
        forward=prepare_triangular_solve(compact, "forward"),
        backward=prepare_triangular_solve(compact, "backward"),
        products=sweep_products,
    )


# Float32 operands keep the torch sweeps: the extension is float64-only.
@native.unless_eligible(_prepare_torch)
def _prepare_native(
    matrix: torch.Tensor, products: SweepProducts, order: native.SweepOrder = "natural"
) -> SymmetricGaussSeidel:
    return NativeSymmetricGaussSeidel(
        matrix=compact_csr_indices(matrix),
        handle=native.gauss_seidel(matrix, ZERO_PIVOT_TOL, order),
        products=products,
        order=order,
        torch_sweeps=cache(partial(_prepare_torch, matrix, products, order)),
    )


GAUSS_SEIDEL_BY_DEVICE: Mapping[str, GaussSeidelFactory] = MappingProxyType(
    {"cpu": _prepare_native}
)
"""The one place that maps a device type to its symmetric Gauss-Seidel implementation.

Unlisted device types get the torch sweeps (``PreparedSymmetricGaussSeidel``) on the
registered triangular solves. ``"cpu"`` runs ``NativeSymmetricGaussSeidel`` for a float64
matrix: one extension call per ``smooth`` instead of about five torch
kernels per iteration, and a prepare that copies ``A`` once instead of extracting four
triangles. Callers never branch on the device; they call ``prepare_csr_gauss_seidel``."""


def _reprepared(
    matrix: torch.Tensor,
    products: SweepProducts,
    device: torch.device,
    dtype: torch.dtype,
    order: native.SweepOrder = "natural",
) -> SymmetricGaussSeidel:
    """Prepare ``matrix`` moved to ``device`` in ``dtype`` through ``GAUSS_SEIDEL_BY_DEVICE``.

    A move cannot carry the prepared state across: the extension's copy of ``A`` lives on
    the host in float64 only, and the target device may register the other implementation
    (a CPU float64 hierarchy moved to CUDA or to float32 gets the torch sweeps, and back).

    Args:
        matrix (torch.Tensor): Sparse CSR matrix ``A`` of the prepared sweeps.
        products (SweepProducts): How the torch sweeps get their strict-triangle products.
        device (torch.device): Target device.
        dtype (torch.dtype): Target floating dtype.
        order (native.SweepOrder): The row order of each iteration.

    Returns:
        SymmetricGaussSeidel: The sweeps registered for the target.
    """
    return prepare_csr_gauss_seidel(moved_tensor(matrix, device, dtype), products, order)


def prepare_csr_gauss_seidel(
    matrix: torch.Tensor, products: SweepProducts, order: native.SweepOrder = "natural"
) -> SymmetricGaussSeidel:
    """Prepare the symmetric Gauss-Seidel registered for ``matrix``'s device type.

    See ``GAUSS_SEIDEL_BY_DEVICE`` for the implementations.

    Cost:
        Once per matrix, ``z = nnz``, ``w`` the index width, ``V = 8`` bytes per
        ``float64``. Native (``"cpu"``, float64): one validation and
        copy of ``A`` in the extension plus the int32 compaction kept for ``residual``,
        ``W = 0``, ``Q = O(z(V + w))``, ``D = O(z)`` (one host pass), ``L = 3`` and ``S
        = 0``. Torch sweeps (other devices and operands): four triangle extractions
        (strict ``L`` and ``U`` here, ``D + L`` and ``D + U`` in
        ``prepare_triangular_solve``), each a comparison, a bincount, a cumulative sum
        and three masked selects over the stored entries, plus three masked diagonal
        scatters. ``W = 3z + O(n)`` (the split itself only moves entries; the library
        solve has no separate analysis to pay here), ``Q = O(z(V + w))``, ``D = O(log
        z)`` (a constant chain of maps, scans and compactions), ``L = 89`` and ``S =
        19`` with ``FROM_SOLVES``: per masked triangle extraction three boolean-mask
        selects and one bincount, whose output sizes are read back, one zero-pivot read
        per ``prepare_triangular_solve`` and one here (``L = 87``, ``S = 18`` for
        ``EXPLICIT``, which skips that read). A device without a registered library
        solve builds a level schedule per direction instead (``level_schedule``'s Cost,
        an ``O(n + nnz)`` host recurrence).

    Args:
        matrix (torch.Tensor): Sparse CSR matrix ``A``, shape ``(n, n)``.
        products (SweepProducts): How a torch sweep gets its strict-triangle products; a
            zero pivot forces ``EXPLICIT``.
        order (native.SweepOrder): The row order of each iteration: ``"natural"``, or
            ``"multicolor"`` (greedy colour classes, each updated in parallel; a different
            smoother, see ``PreparedMulticolorGaussSeidel``). A multicolour prepare also
            colours the pattern, an ``O(nnz)`` host pass over the indices, and its torch
            path builds two row slices per class (``L = O(colours)``).

    Returns:
        SymmetricGaussSeidel: Reusable sweeps over ``matrix``.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR.
    """
    _require_csr(matrix, "prepare_csr_gauss_seidel")
    factory = dispatch(GAUSS_SEIDEL_BY_DEVICE, matrix.device, _prepare_torch)
    return factory(matrix, products, order)


@dataclass(frozen=True, slots=True)
class PreparedForwardBackwardGaussSeidel:
    """Forward sweeps before the coarse correction, backward sweeps after it.

    TOMS 2018 Section 7's smoother (reference ``relax_type = 1``): one forward
    Gauss-Seidel sweep pre-smooths, one backward sweep post-smooths, so a cycle with
    equal step counts is symmetric at half the sweeps of symmetric Gauss-Seidel on both
    sides. A cycle pre-smooths from the zero iterate (``smooth_from_zero``) and
    post-smooths from the corrected one (``smooth``); this class binds the direction to
    that role. Called directly, the torch triangular solves run on every device; on the
    native contract a cycle compiles the level into the extension's directional sweeps
    (``_native_cycle``), equal to these solves to rounding.

    Cost:
        Apply, one sweep, ``k`` columns, ``z = nnz``, ``V = 8`` bytes per ``float64``,
        ``w`` the index width, ``lv`` the dependency levels of the solved triangle: one
        strict-triangle product, a subtraction and one triangular solve,
        ``W = (2z + 2n)k``, ``Q = (z + n)(V + w)`` plus ``O(Vnk)``, ``D = lv +
        ceil(log2 m) + 2``, ``L = 3`` and ``S = 0``; the first forward sweep from zero
        skips the product (``W = (z + n)k``, ``L = 1``).

    Attributes:
        matrix (torch.Tensor): The sparse CSR matrix ``A`` with int32 indices where it
            fits, for ``residual``.
        lower (torch.Tensor): Strict lower triangle ``L``, sparse CSR.
        upper (torch.Tensor): Strict upper triangle ``U``, sparse CSR.
        forward (TriangularSolver): ``(D + L)`` substitution.
        backward (TriangularSolver): ``(D + U)`` substitution.
    """

    matrix: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    forward: TriangularSolver
    backward: TriangularSolver

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return ``rhs - A x`` with the bound level matrix.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape as ``rhs``.

        Returns:
            torch.Tensor: Residual, same shape as ``rhs``.
        """
        return rhs - self.matrix @ x

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        """Pre-smooth: ``steps`` forward sweeps from the zero iterate.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            steps (int): Number of forward sweeps.

        Returns:
            torch.Tensor: Iterate after the sweeps, same shape as ``rhs``.
        """
        if steps == 0:
            return torch.zeros_like(rhs)
        x = self.forward.solve(rhs)
        for _ in range(steps - 1):
            x = self.forward.solve(rhs - self.upper @ x)
        return x

    def smooth(self, rhs: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
        """Post-smooth: ``steps`` backward sweeps from ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape; not modified.
            steps (int): Number of backward sweeps.

        Returns:
            torch.Tensor: Updated iterate, same shape as ``x``.
        """
        for _ in range(steps):
            x = self.backward.solve(rhs - self.lower @ x)
        return x


def prepare_forward_backward_gauss_seidel(
    matrix: torch.Tensor,
) -> PreparedForwardBackwardGaussSeidel:
    """Split ``matrix`` into its strict triangles and prepare both substitutions.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix ``A`` with a nonzero diagonal.

    Returns:
        PreparedForwardBackwardGaussSeidel: Directional sweeps over ``matrix``.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR.
    """
    _require_csr(matrix, "prepare_forward_backward_gauss_seidel")
    compact = compact_csr_indices(matrix)
    row_index = _expand_row_index(matrix)
    col = matrix.col_indices()
    return PreparedForwardBackwardGaussSeidel(
        matrix=compact,
        lower=_strict_triangle(row_index, matrix, col < row_index),
        upper=_strict_triangle(row_index, matrix, col > row_index),
        forward=prepare_triangular_solve(compact, "forward"),
        backward=prepare_triangular_solve(compact, "backward"),
    )
