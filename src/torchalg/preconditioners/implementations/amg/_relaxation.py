"""Prepared symmetric Gauss-Seidel relaxation, dense torch port of PyAMG's ``gauss_seidel``.

A forward sweep followed by a backward sweep, each equal to a single
triangular solve: ``(D + L) x_new = b - U x_old`` (forward) and
``(D + U) x_new = b - L x_old`` (backward). Rows with a zero diagonal - and,
for the indexed variant, rows outside the selected set - are left unchanged,
exactly as PyAMG's ``amg_core::gauss_seidel`` / ``gauss_seidel_indexed`` skip
them. PyAMG's block (BSR) Gauss-Seidel sweeps the dofs of each block
point-wise in the same direction, so it is identical to the scalar sweep on
the full matrix and needs no separate block implementation.

``prepare_symmetric_gauss_seidel`` does the matrix-dependent work once (the forward and
backward triangular systems); the returned ``PreparedSymmetricGaussSeidel`` then only
sweeps, so setup stages that relax the same level matrix many times (compatible
relaxation, adaptive candidate relaxation) and the solve-time smoother share one
preparation. Triangular solves read the relevant triangle of ``A`` in place; a
triangle is copied only when rows are frozen (zero diagonal, or outside ``rows``),
and the freezing mask is skipped entirely when nothing is frozen.

References:
    - PyAMG 5.3.0, ``pyamg/relaxation/relaxation.py`` and
      ``pyamg/amg_core/relaxation.h`` (``gauss_seidel``,
      ``bsr_gauss_seidel``, ``gauss_seidel_indexed``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from torchalg.multigrid.multicolor import level_residual


@dataclass(frozen=True, slots=True)
class _PreparedSweep:
    """A direction's fixed triangular system, reusable across every sweep.

    ``triangle``, ``other`` and ``frozen`` depend only on the matrix and the
    updatable row set, never on the iterate or the right-hand side, so they are
    built once per direction.

    Attributes:
        triangle (torch.Tensor): System matrix of the triangular solve. The matrix
            itself when no row is frozen (``solve_triangular`` reads only the
            ``upper`` triangle), otherwise a copy with frozen rows replaced by
            identity rows.
        other (torch.Tensor): Strict opposite triangle, applied to the old iterate.
        frozen (torch.Tensor | None): Boolean mask of rows kept at their old value,
            or ``None`` when every row is updated.
        upper (bool): Whether ``triangle`` is upper triangular (backward sweep).
    """

    triangle: torch.Tensor
    other: torch.Tensor
    frozen: torch.Tensor | None
    upper: bool


def _prepare_sweep(
    matrix: torch.Tensor, *, forward: bool, active: torch.Tensor | None
) -> _PreparedSweep:
    """Build one direction's fixed triangular system, freezing inactive/zero-diagonal rows.

    Args:
        matrix (torch.Tensor): Dense matrix ``A``, shape ``(n, n)``.
        forward (bool): Ascending (``True``) or descending row order.
        active (torch.Tensor | None): Boolean mask of rows allowed to change, or
            ``None`` for all rows.

    Returns:
        _PreparedSweep: Reusable triangular system for this direction.
    """
    frozen = torch.diagonal(matrix) == 0
    if active is not None:
        frozen = frozen | ~active
    other = torch.triu(matrix, 1) if forward else torch.tril(matrix, -1)
    if not bool(frozen.any()):
        return _PreparedSweep(triangle=matrix, other=other, frozen=None, upper=not forward)
    triangle = torch.tril(matrix) if forward else torch.triu(matrix)
    triangle = triangle * (~frozen).to(matrix.dtype).unsqueeze(1) + torch.diag(
        frozen.to(matrix.dtype)
    )
    return _PreparedSweep(triangle=triangle, other=other, frozen=frozen, upper=not forward)


def _solve_sweep(prepared: _PreparedSweep, target: torch.Tensor) -> torch.Tensor:
    return torch.linalg.solve_triangular(prepared.triangle, target, upper=prepared.upper)


def _apply_sweep(prepared: _PreparedSweep, x: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve one already-prepared triangular system for the current iterate.

    Args:
        prepared (_PreparedSweep): Direction's fixed triangular system.
        x (torch.Tensor): Current iterate, shape ``(n, k)``.
        rhs (torch.Tensor): Right-hand side, shape ``(n, k)``.

    Returns:
        torch.Tensor: Iterate after the sweep, shape ``(n, k)``.
    """
    target = rhs - prepared.other @ x
    if prepared.frozen is not None:
        target = torch.where(prepared.frozen.unsqueeze(-1), x, target)
    return _solve_sweep(prepared, target)


def _apply_first_sweep_from_zero(prepared: _PreparedSweep, rhs: torch.Tensor) -> torch.Tensor:
    """Solve one prepared triangular system starting from the zero iterate.

    The strict-triangle product vanishes for ``x = 0``, so the matmul is skipped.

    Args:
        prepared (_PreparedSweep): Direction's fixed triangular system.
        rhs (torch.Tensor): Right-hand side, shape ``(n, k)``.

    Returns:
        torch.Tensor: Iterate after the sweep, shape ``(n, k)``.
    """
    if prepared.frozen is None:
        return _solve_sweep(prepared, rhs)
    return _solve_sweep(prepared, rhs.masked_fill(prepared.frozen.unsqueeze(-1), 0.0))


def _as_columns(vector: torch.Tensor) -> torch.Tensor:
    return vector.unsqueeze(-1) if vector.ndim == 1 else vector


@dataclass(frozen=True, slots=True)
class PreparedSymmetricGaussSeidel:
    """Symmetric Gauss-Seidel bound to one matrix (``PreparedSmoother``).

    Cost:
        Apply, one symmetric iteration of ``smooth``, dense ``(n, n)`` matrix, ``k``
        columns, ``V = 8`` bytes per ``float64``: per direction one dense product with
        the stored strict triangle (``2n^2 k``, the zero half included), a subtraction
        and one triangular solve (``n^2 k``), so ``W = 6n^2 k + 2nk``,
        ``Q = V(3n^2 + 8nk)`` (each strict triangle is stored and read as a full
        ``n x n`` matrix, each solve reads half of its system),
        ``D = 2(n + ceil(log2 n) + 2)`` (each solve a substitution recurrence of ``n``
        steps after the product's row reduction), ``L = 6`` (8 with frozen rows, the
        ``where`` per direction) and ``S = 0``. The cost is independent of the
        sparsity of ``A``.
        ``smooth_from_zero`` with ``s`` iterations skips the first product:
        ``W = 4n^2 k + nk + (s - 1)(6n^2 k + 2nk)``, ``L = 4 + 6(s - 1)``.
        Roofline: ``W/Q`` is about 0.25 flop per byte for ``k = 1`` (memory-bound).
        Work-depth: ``W/D`` is about ``3nk``; the ``2n``-step depth keeps the sweep on
        the CPU (``Placement.SEQUENTIAL_SWEEP``). The setup is
        ``prepare_symmetric_gauss_seidel``'s cost.

    Attributes:
        matrix (torch.Tensor): The dense matrix ``A`` (for cycle residuals).
        forward (_PreparedSweep): Ascending sweep ``(D + L) x_new = b - U x_old``.
        backward (_PreparedSweep): Descending sweep ``(D + U) x_new = b - L x_old``.
    """

    matrix: torch.Tensor
    forward: _PreparedSweep
    backward: _PreparedSweep

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return ``rhs - A x`` with the bound level matrix.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape as ``rhs``.

        Returns:
            torch.Tensor: Residual, same shape as ``rhs``.
        """
        return level_residual(self.matrix, rhs, x)

    def smooth(self, rhs: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` symmetric iterations (forward then backward) from ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate (not modified), same shape as ``rhs``.
            steps (int): Number of symmetric iterations.

        Returns:
            torch.Tensor: Updated iterate, same shape as ``x``.
        """
        if steps == 0:
            return x
        current, target = _as_columns(x), _as_columns(rhs)
        for _ in range(steps):
            current = _apply_sweep(self.forward, current, target)
            current = _apply_sweep(self.backward, current, target)
        return current.reshape(x.shape)

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` symmetric iterations from the zero iterate.

        Equal to ``smooth(rhs, zeros_like(rhs), steps)`` without the first forward
        sweep's strict-triangle product.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            steps (int): Number of symmetric iterations.

        Returns:
            torch.Tensor: Iterate after smoothing, same shape as ``rhs``.
        """
        if steps == 0:
            return torch.zeros_like(rhs)
        target = _as_columns(rhs)
        current = _apply_sweep(
            self.backward, _apply_first_sweep_from_zero(self.forward, target), target
        )
        for _ in range(steps - 1):
            current = _apply_sweep(self.forward, current, target)
            current = _apply_sweep(self.backward, current, target)
        return current.reshape(rhs.shape)


def prepare_symmetric_gauss_seidel(
    matrix: torch.Tensor, *, rows: torch.Tensor | None = None
) -> PreparedSymmetricGaussSeidel:
    """Build the forward and backward triangular systems of ``matrix`` once.

    Cost:
        Dense ``(n, n)`` matrix, ``V = 8`` bytes per ``float64``. With every row
        updatable: per direction a zero-diagonal test and one strict-triangle copy,
        ``W = 0`` (no arithmetic beyond ``n`` comparisons), ``Q = 4Vn^2``,
        ``D = 3`` (the two directions are independent), ``L = 8`` (the two reads
        included) and ``S = 2`` (one
        ``any`` read per direction decides whether rows are frozen). With frozen rows
        (a zero diagonal, or ``rows`` given) each direction also builds its masked
        triangle: ``W = 2n^2`` more per direction (row mask multiply, identity add),
        ``Q`` about ``8Vn^2`` more per direction, ``D = 7`` and ``L = 20``; ``rows``
        adds two kernels for the active mask. Each sweep is
        ``PreparedSymmetricGaussSeidel``'s cost.

    Args:
        matrix (torch.Tensor): Dense matrix ``A``, shape ``(n, n)``.
        rows (torch.Tensor | None): If given, only these rows (ascending
            indices) are updated - PyAMG's ``gauss_seidel_indexed``.

    Returns:
        PreparedSymmetricGaussSeidel: Smoother bound to ``matrix``.
    """
    active = None
    if rows is not None:
        active = torch.zeros(matrix.shape[0], dtype=torch.bool, device=matrix.device)
        active[rows] = True
    return PreparedSymmetricGaussSeidel(
        matrix=matrix,
        forward=_prepare_sweep(matrix, forward=True, active=active),
        backward=_prepare_sweep(matrix, forward=False, active=active),
    )


@dataclass(frozen=True, slots=True)
class PreparedForwardBackwardGaussSeidel:
    """Forward sweeps before the coarse correction, backward sweeps after it.

    TOMS 2018 Section 7's smoother (reference ``relax_type = 1``): a cycle pre-smooths
    from the zero iterate (``smooth_from_zero``, forward sweeps) and post-smooths from
    the corrected one (``smooth``, backward sweeps), so equal step counts give a
    symmetric cycle at half the sweeps of symmetric Gauss-Seidel on both sides.

    Cost:
        Apply, one sweep of a dense ``(n, n)`` matrix, ``k`` columns: one strict-triangle
        product (``2n^2 k``), a subtraction and one triangular solve (``n^2 k``),
        ``W = 3n^2 k + nk``, ``Q = V(2n^2 + 4nk)``, ``D = n + ceil(log2 n) + 2``,
        ``L = 3`` and ``S = 0``; the first forward sweep from zero skips the product.

    Attributes:
        sweeps (PreparedSymmetricGaussSeidel): The matrix's two prepared directions.
    """

    sweeps: PreparedSymmetricGaussSeidel

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return ``rhs - A x`` with the bound level matrix.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape as ``rhs``.

        Returns:
            torch.Tensor: Residual, same shape as ``rhs``.
        """
        return self.sweeps.residual(rhs, x)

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
        target = _as_columns(rhs)
        current = _apply_first_sweep_from_zero(self.sweeps.forward, target)
        for _ in range(steps - 1):
            current = _apply_sweep(self.sweeps.forward, current, target)
        return current.reshape(rhs.shape)

    def smooth(self, rhs: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
        """Post-smooth: ``steps`` backward sweeps from ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate (not modified), same shape as ``rhs``.
            steps (int): Number of backward sweeps.

        Returns:
            torch.Tensor: Updated iterate, same shape as ``x``.
        """
        if steps == 0:
            return x
        current, target = _as_columns(x), _as_columns(rhs)
        for _ in range(steps):
            current = _apply_sweep(self.sweeps.backward, current, target)
        return current.reshape(x.shape)
