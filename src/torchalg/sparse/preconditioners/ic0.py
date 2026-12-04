"""Zero-level incomplete Cholesky (IC(0)) preconditioner, sparse-CSR sibling.

Sparse-CSR counterpart of
``preconditioners.implementations.ic0.IC0Preconditioner`` (dense; kept
unmodified for comparison).
Same algorithm, separate implementation, tested against the dense result: the
sparse tree never imports the dense tree (enforced by ``tach.toml``). Row-
oriented ("left-looking") level-scheduled factorization - not a sparse
transliteration of the dense column-oriented ("right-looking") Crout loop:
each row depends only on already-finished rows, so the rows of one dependency
level factor in one batch. Rows are processed in
``kernels.triangular.level_schedule``'s row order - not strict ``0..n-1``
order - since the recurrence's result is independent of visitation order as
long as every row's dependencies are visited first (same property
``triangular_solve`` already relies on).

``.item()``/``.tolist()`` are used only for Python-level control flow (loop bounds,
breakdown checks), never to compute a value that ends up in the returned factor.

Everything that depends only on the sparsity pattern (schedule, gather
positions, transpose permutation) is planned once by
``_ic0_pattern.analyze_ic0``; the numeric loop below consumes that
``IC0Pattern`` and is bounded by ``num_levels * max_row_degree_in_level``
(outer loop over levels, inner loop over degree-position ``d``), not by
``nnz`` - every row in a level that has a ``d``-th off-diagonal entry is
updated in one vectorized batch per ``d``.

References:
    - Meijerink, J. A., & van der Vorst, H. A. (1977). An iterative solution
      method for linear systems of which the coefficient matrix is a
      symmetric M-matrix. Math. Comp. 31(137), 148-162.
    - Anderson, E., & Saad, Y. (1989). Solving sparse triangular linear
      systems on parallel computers. Int. J. High Speed Comput. 1(1), 73-95
      (level scheduling of the factorization rows and of the triangular
      solves).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Self

import torch
from torch import nn

from torchalg.execution import dispatch
from torchalg.preconditioners.base import (
    MatrixSetupPreconditioner,
    Placement,
    PreconditionerContext,
)
from torchalg.sparse.kernels.triangular import _require_csr
from torchalg.sparse.preconditioners._ic0_pattern import IC0Pattern, analyze_ic0
from torchalg.sparse.preconditioners._pattern_index import structural_index
from torchalg.sparse.preconditioners._triangular import (
    Prepared,
    PreparedTriangularMixin,
    PreparedTriangularPair,
    transpose_cholesky_factor,
)
from torchalg.utils import native


def _factorize(matrix: torch.Tensor, pattern: IC0Pattern) -> torch.Tensor:
    """Run the IC(0) recurrence over ``pattern``'s precomputed gather positions.

    Cost:
        ``z_L`` lower pattern entries, ``c_ij`` the common earlier columns of rows ``i`` and ``j``,
        ``d_i`` the strictly-lower entries of row ``i``, ``lv_f`` the levels of the factorization's
        dependency DAG (rows of one level are independent; Anderson and Saad 1989), ``V = 8`` bytes
        per ``float64``: ``W = sum_{(i,j)} (2 c_ij + 1) + sum_i (2 d_i + 2)``, ``Q = 2V z_L``, ``D =
        lv_f``, ``L = 1`` and ``S = 1`` (the breakdown test after the last level, not one per level)
        for a fused kernel.

        Breakdown: Executed: one batch per (level, degree position), a row's entries being a
        dependent chain, so ``D = D_a`` (``D_a = sum_levels max_i d_i`` steps), ``L = 12 D_c + 6
        (D_a - D_c) + 6 lv_f`` (``D_c`` steps with common columns), and the gathers are padded and
        masked, so executed ``W`` and ``Q`` are a small multiple of these. Each step writes only its
        own positions (no whole-array copy).

        Complexity: O(sum_i d_i^2) time (O(z_L) for bounded-degree stencils), O(z_L)
        memory; the host loop is bounded by ``D_a``, not by ``z_L``.

        Roofline: W/Q = (2 c + 3) / (2V) flop per byte with ``c`` the mean ``c_ij``,
        about 0.2 for a stencil (memory-bound).

        Work-depth: W/D = W / lv_f, level-limited: the rows of one level are parallel.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix whose structure ``pattern`` matches.
        pattern (IC0Pattern): Plan from ``analyze_ic0``.

    Returns:
        torch.Tensor: Sparse CSR lower-triangular factor ``L``.

    Raises:
        ValueError: If elimination hits a non-positive pivot (IC(0) breakdown).
    """
    # An integer-index gather: ``values`` is already a private copy, safe to write in place.
    values = matrix.values()[pattern.lower_positions]
    level_pivots: list[torch.Tensor] = []

    for level in pattern.levels:
        dot_diag = torch.zeros(level.rows.numel(), dtype=values.dtype, device=values.device)

        for step in level.steps:
            numerator = values[step.flat_pos]
            if step.gather is not None:
                gather = step.gather
                # Unfound ``(j, k)`` positions point at storage index 0; masking the
                # gathered value (not multiplying the product by ``found``) keeps an
                # ``inf``/``nan`` stored there from leaking in as ``inf * 0 = nan``.
                l_jk = torch.where(gather.found, values[gather.pos_jk], 0.0)
                dot = (values[gather.pos_ik] * l_jk).sum(dim=1)
                numerator = numerator - dot

            new_val = numerator / values[step.diag_pos_of_j]
            values[step.flat_pos] = new_val
            dot_diag = dot_diag.scatter_add(0, step.level_local_idx, new_val**2)

        pivot = values[level.diag_pos] - dot_diag
        level_pivots.append(pivot)
        values[level.diag_pos] = torch.sqrt(pivot)

    _raise_on_breakdown(pattern, level_pivots)
    return torch.sparse_csr_tensor(
        pattern.lower_crow,
        pattern.lower_col,
        values,
        size=matrix.shape,
        check_invariants=False,
    )


def _raise_on_breakdown(pattern: IC0Pattern, level_pivots: list[torch.Tensor]) -> None:
    """Raise for the first non-positive pivot in level order, with one host sync.

    Elimination does not stop at a breakdown. After a zero pivot, later pivots
    that depend on it become ``-inf`` (the division by ``sqrt(0)`` feeds
    ``inf**2`` into their dot products) and so also compare non-positive;
    after a negative one they become ``nan``. Either way ``torch.cat`` keeps
    level order and a pivot depends only on earlier levels, so the first
    non-positive pivot found here is the first that occurred.

    Args:
        pattern (IC0Pattern): Plan whose levels produced ``level_pivots``.
        level_pivots (list[torch.Tensor]): One pivot vector per level, level order.

    Raises:
        ValueError: If any pivot is non-positive.
    """
    if not level_pivots:
        return
    pivots = torch.cat(level_pivots)
    non_positive = pivots <= 0
    if not bool(non_positive.any()):
        return
    first = int(non_positive.nonzero(as_tuple=True)[0][0])
    bad = int(torch.cat([level.rows for level in pattern.levels])[first])
    raise native.ic0_breakdown_error(bad, float(pivots[first]))


@dataclass(frozen=True, slots=True)
class IC0Factors:
    """The IC(0) factor pair of one matrix and the plan that produced it, if any.

    Attributes:
        lower (torch.Tensor): Sparse CSR lower triangular factor ``L``.
        upper (torch.Tensor): Sparse CSR ``L.T``.
        pattern (IC0Pattern | None): Plan the factorization used or was handed
            (``None`` when native ran with none held), so a later torch setup reuses it.
    """

    lower: torch.Tensor
    upper: torch.Tensor
    pattern: IC0Pattern | None


def _torch_factors(matrix: torch.Tensor, held: IC0Pattern | None) -> IC0Factors:
    """Level-scheduled torch factorization, reusing ``held`` when it matches ``matrix``.

    Cost:
        ``W = sum_{(i,j)} (2 c_ij + 1) + sum_i (2 d_i + 2)``, ``Q = 2V z_L + z_L (2V + w)``
        (the factorization, then one gather of ``L.T``'s values), ``D = lv_f``, ``L = 2`` and
        ``S = 1``, as ``_factorize`` plus the gather. When ``held`` is absent or stale it
        also pays ``analyze_ic0`` (see its ``Cost``); executed ``D``, ``L`` and ``S`` are
        those of ``_factorize`` plus one launch.

        Complexity: O(sum_i d_i^2) time, O(z_L) memory, plus ``analyze_ic0`` on a miss.

        Roofline: W/Q = (2 c + 3) / (4V + w) flop per byte, about 0.1 (memory-bound).

        Work-depth: W/D = W / lv_f, level-limited.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix.
        held (IC0Pattern | None): Plan kept from an earlier setup.

    Returns:
        IC0Factors: The pair and the plan used.
    """
    pattern = held if held is not None and held.matches(matrix) else analyze_ic0(matrix)
    lower = _factorize(matrix, pattern)
    return IC0Factors(lower, transpose_cholesky_factor(lower, pattern), pattern)


@native.unless_eligible(_torch_factors)
def _native_factors(matrix: torch.Tensor, held: IC0Pattern | None) -> IC0Factors:
    """Rust factorization for float64 values, else the torch path.

    The extension analyzes and factors in one pass, so ``held`` is only passed through:
    a later torch-path setup checks ``held.matches`` itself before reusing it.

    Cost:
        ``W = sum_{(i,j)} (2 c_ij + 1) + sum_i (2 d_i + 2)`` over the lower pattern, the
        algorithmic minimum, in one single-threaded pass with no padding (the extension
        runs no rayon): ``Q = 2V z_L`` (the discarded upper half of ``A`` and ``L.T``'s
        index arrays, written by a counting sort, add ``O(z (V + w) + 24 z_L)``),
        ``D = n`` (rows in order, the whole ``W`` is the depth, the ``lv_f`` levels are not
        used), ``L = 11`` (the extension call plus about 10 torch dispatches: two index
        casts each for ``L`` and ``L.T``, the ``L.T`` value gather, two CSR constructors)
        and ``S = 0``. The row recurrence also does ``I = sum_{(i,j)} d_j`` integer slot
        lookups.

        Complexity: O(sum_i d_i^2) time, O(z_L) memory (plus the ``L.T`` arrays).

        Roofline: W/Q = (2 c + 3) / (2V) flop per byte, about 0.2 (memory-bound).

        Work-depth: W/D = W / n, sequential: one core, no level parallelism.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix.
        held (IC0Pattern | None): Plan kept from an earlier setup, returned unchanged.

    Returns:
        IC0Factors: The pair and ``held``.

    Raises:
        ValueError: On a non-positive pivot (IC(0) breakdown).
    """
    n = matrix.shape[0]
    with native.ic0_breakdown():
        factor = native.ic0_factor(matrix.crow_indices(), matrix.col_indices(), matrix.values(), n)
    extent = max(n, matrix.col_indices().numel())  # the width the torch path's pattern picks
    lower = torch.sparse_csr_tensor(
        structural_index(factor.lower.crow, extent),
        structural_index(factor.lower.col, extent),
        factor.lower.values,
        size=matrix.shape,
        check_invariants=False,
    )
    upper = torch.sparse_csr_tensor(
        structural_index(factor.upper_crow, extent),
        structural_index(factor.upper_col, extent),
        factor.lower.values[factor.transpose_perm],
        size=matrix.shape,
        check_invariants=False,
    )
    return IC0Factors(lower, upper, held)


type IC0FactorBuilder = Callable[[torch.Tensor, IC0Pattern | None], IC0Factors]
"""Factors a sparse CSR matrix given the plan held from an earlier setup, if any."""

IC0_FACTORS_BY_DEVICE: Mapping[str, IC0FactorBuilder] = MappingProxyType({"cpu": _native_factors})
"""Device type to IC(0) factorization; unlisted devices run the torch path.

CPU runs the Rust extension for float64 values and the torch path
otherwise; an accelerator keeps the level-scheduled torch loop, whose batches suit it."""


def _factors(matrix: torch.Tensor, held: IC0Pattern | None) -> IC0Factors:
    return dispatch(IC0_FACTORS_BY_DEVICE, matrix.device, _torch_factors)(matrix, held)


def sparse_ic0(matrix: torch.Tensor, pattern: IC0Pattern | None = None) -> torch.Tensor:
    """Compute a sparse zero-fill incomplete Cholesky (IC(0)) factor ``L``.

    Row-oriented recurrence (see module docstring):
        ``L[i,j] = (A[i,j] - sum_{k<j, k in pattern(i) ∩ pattern(j)}
        L[i,k]*L[j,k]) / L[j,j]`` for ``j < i``, and
        ``L[i,i] = sqrt(A[i,i] - sum_{k<i, k in pattern(i)} L[i,k]^2)``.

    The sparsity pattern is the stored lower-triangle entries with a non-zero value.

    Cost:
        ``z_L`` lower pattern entries, ``c_ij`` the common earlier columns of rows ``i`` and ``j``,
        ``d_i`` the strictly-lower entries of row ``i``, ``lv_f`` the levels of the factorization's
        dependency DAG (Anderson and Saad 1989), ``V = 8`` bytes per ``float64``: ``W = sum_{(i,j)}
        (2 c_ij + 1) + sum_i (2 d_i + 2)``, ``Q = 2V z_L``, ``D = lv_f``, ``L = 1`` and ``S = 1``
        (the breakdown flag) for a fused kernel.

        Breakdown: Executed: float64 on the CPU runs the Rust pass (``D = n``, single-threaded, ``L
        = 11``, ``S = 0``); otherwise the level-scheduled torch loop (``D = D_a``, ``L = 12 D_c + 6
        (D_a - D_c) + 6 lv_f + O(1)``, ``S = 1``), preceded by ``analyze_ic0`` when ``pattern`` is
        ``None`` and the structure is new. Either path also builds ``L.T``'s values, which this
        function discards (one ``z_L`` gather).

        Complexity: O(sum_i d_i^2) time (O(z_L) for stencils), O(z_L) memory.

        Roofline: W/Q = (2 c + 3) / (2V) flop per byte, about 0.2 (memory-bound).

        Work-depth: W/D = W / lv_f, level-limited (the Rust path is sequential).

    Args:
        matrix (torch.Tensor): Symmetric positive-definite sparse CSR system
            matrix ``A``, shape ``(n, n)``.
        pattern (IC0Pattern | None): Plan from ``analyze_ic0`` for a matrix
            with the same structure; ``None`` analyzes ``matrix`` here, which
            suits one-off use.

    Returns:
        torch.Tensor: Sparse CSR lower-triangular incomplete Cholesky
            factor ``L``.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR, if ``pattern`` does not
            match ``matrix``, or if elimination hits a non-positive pivot
            (IC(0) breakdown).
    """
    _require_csr(matrix, "sparse_ic0")
    if pattern is not None and not pattern.matches(matrix):
        raise ValueError(
            "sparse_ic0: pattern does not match the matrix's structure or non-zero mask"
        )
    return _factors(matrix, pattern).lower


class IC0Preconditioner(PreparedTriangularMixin, MatrixSetupPreconditioner, nn.Module):
    """Zero-level incomplete Cholesky preconditioner for sparse CSR SPD systems.

    Sparse-CSR sibling of the dense
    ``preconditioners.implementations.ic0.IC0Preconditioner`` - same name,
    disambiguated by package (matches ``torch.mm`` vs. ``torch.sparse.mm``'s
    own convention), never imported by the dense class. Computes IC(0)
    factorization: ``L @ L.T ≈ A`` where ``L`` maintains the sparsity
    pattern of the lower triangle of ``A``.

    Follows the ``Preconditioner`` + ``nn.Module`` pattern established by
    the dense preconditioners: ``nn.Module.__init__()`` is called explicitly
    and the factor ``L`` is stored via ``register_buffer`` in ``Prepared`` (never
    ``register_parameter`` - it is never learned or autograd-tracked) so it
    participates in ``.to(device=..., dtype=...)`` propagation.

    Mathematical background:
        Preconditioner ``M = L @ L.T``. Solve ``M z = r`` via forward
        ``L y = r`` then backward ``L.T z = y``, both sparse triangular solves
        prepared by ``kernels.triangular.prepare_triangular_solve`` (the
        vendor solve on CPU and CUDA).

    Cost:
        Setup, once per matrix values:
            ``z_L`` lower pattern entries, ``c_ij`` the common earlier columns of rows ``i`` and
            ``j``, ``d_i`` the strictly-lower entries of row ``i``, ``lv_f`` the levels of the
            factorization's dependency DAG (rows of one level are independent; Anderson and Saad
            1989), ``w`` the index width, ``V = 8`` bytes per ``float64``: ``W = sum_{(i,j)} (2 c_ij
            + 1) + sum_i (2 d_i + 2)``, ``Q = O(z_L (V + w))`` (the factorization's ``2V z_L``, one
            gather of ``L.T``'s values and the two prepared solves' triangle extraction), ``D = lv_f
            + O(log z_L)``, ``L = O(1)`` and ``S = 10`` (the prepared solves read per direction one
            zero pivot and size the triangle extraction with three boolean-mask selects and one
            bincount).

            Breakdown: Executed, float64 on the CPU: one single-threaded Rust pass over the rows
            (``D = n``, ``L = 1`` call plus about 60 dispatches for the index casts, the transpose
            gather and the two prepared solves) with no padding, so executed ``W`` is the
            algorithmic count. Otherwise (float32, accelerator) the torch loop runs one batch per
            (level, degree position): ``D = D_a = sum_levels max_i d_i``, ``L = 12 D_c + 6 (D_a -
            D_c) + 6 lv_f + 60`` (twelve kernels per step with common earlier columns, ``D_c`` of
            them, six per step without, six per level, about 60 for the transpose gather and the two
            prepared solves) and ``S = 11`` (the breakdown test adds one). The first torch setup on
            a structure also pays ``analyze_ic0``: about ``L = 17.5 D_a`` and ``S = 2.6 D_a``; its
            padded gathers and found-mask make executed ``W`` several times the algorithmic count
            (about 7 on a 5-point stencil, first setup), and it is latency-bound (``L`` and ``D``
            dominate).

            Complexity: O(sum_i d_i^2) time, O(z_L) memory, a true sparse CSR structure,
            never a dense ``(n, n)`` buffer; O(z_L) time for bounded-degree stencils. The
            torch host loop is bounded by ``D_a``, not by ``z_L`` or the row count; the
            transpose and both prepared solves are built once, here.

            Roofline: ``sum W / sum Q`` over the phase is about 0.01 flop per byte on a first setup
            of a 5-point stencil (measured, analysis included; memory-bound): the factorization
            alone is (2 c + 3) / (2V), about 0.2 (``c`` the mean ``c_ij``), and the transpose gather
            and the two triangle extractions add traffic and no flops.

            Work-depth: W/D = W / lv_f, level-limited; the Rust path runs ``D = n``.
        Apply, per call with ``k`` columns:
            two sparse triangular solves against ``L`` and ``L.T``, ``lv_b`` the levels of ``L.T``:
            ``W = 4 z_L k``, ``Q = 2 [z_L (V + w) + (n + 1) w + 2Vnk]``, ``D = lv_f + lv_b`` (a
            recurrence per solve; Anderson and Saad 1989, Naumov 2011), ``L = 2`` through the vendor
            solve (CPU and CUDA; the level-scheduled solve launches ``O(lv)`` per solve) and ``S =
            0``.

            Complexity: O(z_L k) time, O(n k) workspace (the intermediate ``y``).

            Roofline: W/Q is about 0.11 flop per byte at ``k = 1``, ``w = 4`` and ``z_L = 3n``
            (5-point stencil), approaching ``2 / (V + w) = 0.17`` as ``z_L / n`` grows
            (memory-bound).

            Work-depth: W/D = 2 z_L k / lv(L), the lowest of the methods here (``lv_f``
            and ``lv_b`` are about equal): depth, not flops, limits parallel speed-up, so
            the solve stays on the CPU or a library kernel
            (``Placement.SEQUENTIAL_SWEEP``).

    Breakdown:
        IC(0) is not guaranteed to exist for every SPD matrix (it can
        require a square root of a non-positive diagonal value).
        Construction raises ``ValueError`` as soon as elimination hits a
        non-positive pivot, instead of letting ``nan``/``inf`` propagate
        silently through ``apply()``. Both factorization paths name the same row, the
        first in forward dependency-level order, with the same message.

    Pattern reuse:
        The torch path keeps the ``IC0Pattern`` of its last ``setup`` and reuses it
        for the next matrix whose stored structure and non-zero mask are
        unchanged (``IC0Pattern.matches``); otherwise it analyzes anew. Re-running
        ``setup`` after the values change therefore skips all structural work. The
        native path needs no plan: it keeps whatever pattern is held, possibly ``None``,
        for a later torch setup to check and reuse.

    Attributes:
        _prepared (Prepared | None): The sparse CSR lower triangular factor ``L``
            (``_prepared.operator``) and its substitution pair; ``None`` until ``setup``.
        _pattern (IC0Pattern | None): Plan held for the torch path; ``None`` until a
            torch-path ``setup`` has analyzed one.

    Example:
        >>> import torch
        >>> matrix = (torch.eye(3, dtype=torch.float64) * 2.0).to_sparse_csr()
        >>> precond = IC0Preconditioner()
        >>> precond.setup(matrix)
        >>> z = precond.apply(torch.ones(3, dtype=torch.float64))
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def __init__(self) -> None:
        """Configure IC(0) preconditioner; the factorization is built by ``setup()``."""
        nn.Module.__init__(self)
        self._pattern: IC0Pattern | None = None
        self._prepared: Prepared | None = None

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Compute and register the sparse IC(0) factorization of ``matrix``.

        State is assigned only after every step succeeded, so a failed setup
        keeps the previous complete factor, solve pair and pattern.

        Args:
            matrix (torch.Tensor): Symmetric positive-definite sparse CSR
                system matrix ``A``, shape ``(n, n)``.
            context (PreconditionerContext | None): Ignored.
        """
        _require_csr(matrix, "IC0Preconditioner.setup")
        factors = _factors(matrix, self._pattern)
        prepared = Prepared(factors.lower, PreparedTriangularPair(factors.lower, factors.upper))
        self._pattern = factors.pattern
        self._prepared = prepared
        return self

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: ``"IC0()"``.
        """
        return "IC0()"

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Solve ``(L @ L.T) z = r`` via forward/backward sparse triangular solves.

        Delegates to the setup-owned ``_triangular.PreparedTriangularPair``
        shared with ``ICholeskyPreconditioner``, which solves the identical
        ``(L @ L.T) z = r`` system for an externally supplied ``L`` rather
        than one computed by ``sparse_ic0``.

        Args:
            residual (torch.Tensor): Residual vector(s) ``r``, shape
                ``(n,)`` or ``(n, k)``.
            context (PreconditionerContext | None): Ignored (IC(0) doesn't
                need context).

        Returns:
            torch.Tensor: Preconditioned residual ``z = M^{-1}r``.
        """
        return self._state().solves.solve(residual)
