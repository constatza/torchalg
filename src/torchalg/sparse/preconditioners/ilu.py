"""Incomplete LU (ILU(0)) preconditioner, sparse-CSR sibling.

Sparse-CSR counterpart of ``preconditioners.implementations.ilu
.ILUPreconditioner`` (dense; kept unmodified for comparison).
Same algorithm, separate implementation, tested against the dense result: the
sparse tree never imports the dense tree (enforced by ``tach.toml``). Row-oriented ("left-looking")
level-scheduled factorization - see ``sparse.preconditioners.ic0``'s module
docstring for the shared design rationale.

Everything that depends only on the stored structure (schedule, gather
positions, the split into the two solve triangles) is planned once by
``_ilu0_pattern.analyze_ilu0``; the numeric loop below consumes that
``ILU0Pattern`` and is bounded by ``num_levels * max_row_degree_in_level``,
not ``nnz``, same as ``.ic0``'s batching - see that module's docstring. ILU0's
own wrinkle: a row's L-side entries (``j < row``) need exactly ``d`` of the
row's own earlier columns at degree-position ``d`` (uniform across a
batch, like IC0), but its U-side entries (``j >= row``) each need the
row's *entire* L-side count (``idx_diag``), which differs row-to-row - so
U-side batches are padded to the batch's max L-count at that step and the
padding is masked out of the sum, rather than forcing one unified,
non-uniform-batch formula.

References:
    - Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed.
      SIAM. Sec. 10.3.2, Algorithm 10.4 (ILU(0)).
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
from torchalg.sparse.preconditioners._ilu0_pattern import ILU0Pattern, analyze_ilu0
from torchalg.sparse.preconditioners._pattern_index import structural_index
from torchalg.sparse.preconditioners._triangular import (
    Prepared,
    PreparedTriangularMixin,
    PreparedTriangularPair,
    build_sparse_lu_solve_cache,
)
from torchalg.utils import native


def _factorize(matrix: torch.Tensor, pattern: ILU0Pattern) -> torch.Tensor:
    """Run the ILU(0) recurrence over ``pattern``'s precomputed gather positions.

    Cost:
        ``z = nnz(A)``, ``l_i`` and ``u_i`` the entries of row ``i`` left of and from the diagonal,
        ``lv_f`` the levels of the forward dependency DAG (rows of one level are independent;
        Anderson and Saad 1989), ``V = 8`` bytes per ``float64``: ``W = 2 sum_{(i,j)} |{k < min(i,
        j) : (i,k), (k,j) in pattern}| + nnz(L)``, ``Q = 2V z``, ``D = lv_f``, ``L = 1`` and ``S =
        0`` for a fused kernel.

        Breakdown: Executed: one batch per (level, degree position), a row's entries being a
        dependent chain, so ``D = D_a = sum_levels max_i (l_i + u_i)``, ``L = 11 D_a``, the
        upper-side products are padded to the step's widest lower count, and the gathers are masked,
        so executed ``W`` and ``Q`` are a small multiple of these. Each step writes only its own
        positions (no whole-array copy).

        Complexity: O(sum_i l_i (l_i + u_i)) time (O(z) for stencils), O(z) memory.

        Roofline: W/Q = (2 c + 1) / (2V) flop per byte with ``c`` the mean products per
        entry, about 0.1 to 0.2 for a stencil (memory-bound).

        Work-depth: W/D = W / lv_f, level-limited: the rows of one level are parallel.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix whose structure ``pattern`` matches.
        pattern (ILU0Pattern): Plan from ``analyze_ilu0``.

    Returns:
        torch.Tensor: Combined ``L``/``U`` sparse CSR factor.
    """
    # A private copy: ``matrix.values()`` aliases the caller's storage.
    values = matrix.values().clone()

    for step in pattern.steps:
        numerator = values[step.flat_pos]
        if step.gather is not None:
            gather = step.gather
            # Masking the gathered value (not the product) keeps an ``inf``/``nan``
            # at the unfound positions' index 0 from leaking in as ``inf * 0 = nan``.
            u_kj = torch.where(gather.found, values[gather.pos_kj], 0.0)
            dot = (values[gather.pos_ik] * u_kj).sum(dim=1)
            numerator = numerator - dot

        u_jj = values[step.diag_pos_of_j]
        new_val = torch.where(step.is_l_side, numerator / u_jj, numerator)
        values[step.flat_pos] = new_val

    return torch.sparse_csr_tensor(
        pattern.factor_crow,
        pattern.factor_col,
        values,
        size=matrix.shape,
        check_invariants=False,
    )


@dataclass(frozen=True, slots=True)
class ILU0Factors:
    """The ILU(0) combined factor, its prepared solve pair and the plan that produced it, if any.

    Attributes:
        operator (torch.Tensor): Combined ``L``/``U`` sparse CSR factor.
        solves (PreparedTriangularPair): The unit-lower and upper solves of ``(L U)^{-1}``.
        pattern (ILU0Pattern | None): Plan the factorization used or was handed
            (``None`` when native ran with none held), so a later torch setup reuses it.
    """

    operator: torch.Tensor
    solves: PreparedTriangularPair
    pattern: ILU0Pattern | None


def _torch_factors(matrix: torch.Tensor, held: ILU0Pattern | None) -> ILU0Factors:
    """Level-scheduled torch factorization, reusing ``held`` when it matches ``matrix``.

    Cost:
        ``W = 2 sum_{(i,j)} |{k < min(i, j) : (i,k), (k,j) in pattern}| + nnz(L)``,
        ``Q = 2V z + (z + n)(2V + w) + 2Vz`` (the factorization, then the two triangle
        gathers and the unit append of ``build_sparse_lu_solve_cache``), ``D = lv_f``,
        ``L = 5`` and ``S = 0``, as ``_factorize`` plus the gathers. When ``held`` is absent
        or stale it also pays ``analyze_ilu0`` (see its ``Cost``); executed ``D`` and ``L``
        are those of ``_factorize`` plus four launches. The pair's own setup is separate.

        Complexity: O(sum_i l_i (l_i + u_i)) time, O(z) memory, plus ``analyze_ilu0``
        on a miss.

        Roofline: W/Q is about 0.05 to 0.1 flop per byte (memory-bound).

        Work-depth: W/D = W / lv_f, level-limited.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix.
        held (ILU0Pattern | None): Plan kept from an earlier setup.

    Returns:
        ILU0Factors: The factor, its solves and the plan used.
    """
    pattern = held if held is not None and held.matches(matrix) else analyze_ilu0(matrix)
    operator = _factorize(matrix, pattern)
    return ILU0Factors(operator, build_sparse_lu_solve_cache(operator, pattern), pattern)


@native.unless_eligible(_torch_factors)
def _native_factors(matrix: torch.Tensor, held: ILU0Pattern | None) -> ILU0Factors:
    """Rust factorization for float64 values, else the torch path.

    The extension analyzes and factors in one pass, so ``held`` is only passed through:
    a later torch-path setup checks ``held.matches`` itself before reusing it.

    Cost:
        ``W = 2 sum_{(i,j)} |{k < min(i, j) : (i,k), (k,j) in pattern}| + nnz(L)``, the
        algorithmic minimum, in one single-threaded pass with no padding (the extension
        runs no rayon): ``Q = 2V z`` (the extension also writes the two triangles,
        ``(z + n)(V + w)``), ``D = n`` (rows in order, the whole ``W`` is the depth, the
        ``lv_f`` levels are not used), ``L = 13`` (the extension call plus about 12 torch
        dispatches: the index casts of the three CSR tensors and their constructors) and
        ``S = 0``.

        Complexity: O(sum_i l_i (l_i + u_i)) time, O(z) memory (the combined factor and
        both triangles).

        Roofline: W/Q = (2 c + 1) / (2V) flop per byte, about 0.1 to 0.2 (memory-bound).

        Work-depth: W/D = W / n, sequential: one core, no level parallelism.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix.
        held (ILU0Pattern | None): Plan kept from an earlier setup, returned unchanged.

    Returns:
        ILU0Factors: The factor, its solves and ``held``.

    Raises:
        ValueError: If a row stores no diagonal entry.
    """
    n = matrix.shape[0]
    crow, col = matrix.crow_indices(), matrix.col_indices()
    factor = native.ilu0_factor(crow, col, matrix.values(), n)
    extent = max(n, col.numel())  # the width the torch path's pattern picks

    def csr(c: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.sparse_csr_tensor(
            structural_index(c, extent),
            structural_index(k, extent),
            v,
            size=matrix.shape,
            check_invariants=False,
        )

    operator = csr(crow.to(torch.int64), col.to(torch.int64), factor.values)
    solves = PreparedTriangularPair(
        csr(factor.lower.crow, factor.lower.col, factor.lower.values),
        csr(factor.upper.crow, factor.upper.col, factor.upper.values),
    )
    return ILU0Factors(operator, solves, held)


type ILU0FactorBuilder = Callable[[torch.Tensor, ILU0Pattern | None], ILU0Factors]
"""Factors a sparse CSR matrix given the plan held from an earlier setup, if any."""

ILU0_FACTORS_BY_DEVICE: Mapping[str, ILU0FactorBuilder] = MappingProxyType({"cpu": _native_factors})
"""Device type to ILU(0) factorization; unlisted devices run the torch path.

CPU runs the Rust extension for float64 values and the torch path
otherwise; an accelerator keeps the level-scheduled torch loop, whose batches suit it."""


def _factors(matrix: torch.Tensor, held: ILU0Pattern | None) -> ILU0Factors:
    return dispatch(ILU0_FACTORS_BY_DEVICE, matrix.device, _torch_factors)(matrix, held)


def sparse_ilu0(matrix: torch.Tensor, pattern: ILU0Pattern | None = None) -> torch.Tensor:
    """Compute a sparse zero-fill incomplete LU (ILU(0)) combined factor.

    Row-oriented recurrence (see ``.ic0``'s module docstring), general (not
    necessarily symmetric):

        ``L[i,j] = (A[i,j] - sum_{k<j, k in pattern(i)} L[i,k]*U[k,j]) /
        U[j,j]`` for ``j < i``;
        ``U[i,j] = A[i,j] - sum_{k<i, k in pattern(i)} L[i,k]*U[k,j]`` for
        ``j >= i``.

    Packs both factors into one combined sparse CSR tensor, same convention
    as the dense sibling: the strictly-lower part is ``L`` (implicit unit
    diagonal, never stored); the diagonal-and-upper part is ``U``.

    Unlike ``sparse_ic0``, no breakdown check: the dense equivalence target
    divides unconditionally, so this does too.

    Cost:
        ``z = nnz(A)``, ``l_i`` and ``u_i`` the entries of row ``i`` left of and from the diagonal,
        ``lv_f`` the levels of the forward dependency DAG (Anderson and Saad 1989), ``V = 8`` bytes
        per ``float64``: ``W = 2 sum_{(i,j)} |{k < min(i, j) : (i,k), (k,j) in pattern}| + nnz(L)``,
        ``Q = 2V z``, ``D = lv_f``, ``L = 1`` and ``S = 0`` for a fused kernel.

        Breakdown: Executed: float64 on the CPU runs the Rust pass (``D = n``, single-threaded, ``L
        = 13``); otherwise the level-scheduled torch loop (``D = D_a``, ``L = 11 D_a + O(1)``),
        preceded by ``analyze_ilu0`` when ``pattern`` is ``None`` and the structure is new. Either
        path also splits the factor into its two solve triangles and prepares both solves, which
        this function discards.

        Complexity: O(sum_i l_i (l_i + u_i)) time (O(z) for stencils), O(z) memory.

        Roofline: W/Q = (2 c + 1) / (2V) flop per byte, about 0.1 to 0.2 (memory-bound).

        Work-depth: W/D = W / lv_f, level-limited (the Rust path is sequential).

    Args:
        matrix (torch.Tensor): Sparse CSR system matrix ``A``, shape
            ``(n, n)``. Uses ``A``'s own full pattern - no threshold, no
            lower-only filtering.
        pattern (ILU0Pattern | None): Plan from ``analyze_ilu0`` for a matrix
            with the same stored structure; ``None`` analyzes ``matrix`` here,
            which suits one-off use.

    Returns:
        torch.Tensor: Combined ``L``/``U`` sparse CSR factor tensor.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR, ``pattern`` does not
            match ``matrix``, or a row stores no diagonal entry.
    """
    _require_csr(matrix, "sparse_ilu0")
    if pattern is not None and not pattern.matches(matrix):
        raise ValueError("sparse_ilu0: pattern does not match the matrix's stored structure")
    return _factors(matrix, pattern).operator


class ILUPreconditioner(PreparedTriangularMixin, MatrixSetupPreconditioner, nn.Module):
    """Incomplete LU preconditioner for sparse CSR systems: ``z = (LU)^{-1}r``.

    Sparse-CSR sibling of the dense
    ``preconditioners.implementations.ilu.ILUPreconditioner`` - same name,
    disambiguated by package. More effective than Jacobi, but more
    expensive to apply.

    Follows the ``Preconditioner`` + ``nn.Module`` pattern established by
    the dense preconditioners: ``nn.Module.__init__()`` is called explicitly
    and the combined ``L``/``U`` factor is stored via ``register_buffer`` in
    ``Prepared`` (never ``register_parameter`` - it is never learned or
    autograd-tracked) so it participates in ``.to(device=..., dtype=...)``
    propagation.

    Pattern reuse:
        The torch path keeps the ``ILU0Pattern`` of its last ``setup`` and reuses it
        for the next matrix with the same stored structure
        (``ILU0Pattern.matches``); otherwise it analyzes anew. Re-running
        ``setup`` after the values change therefore skips all structural work. The
        native path (float64 on the CPU) needs no plan: it keeps
        whatever pattern is held, possibly ``None``, for a later torch setup to check.

    Cost:
        Setup, once per matrix values:
            (the pattern analysis, ``O(n + nnz)`` host index work, is reused for later matrices of
            the same structure), ``z = nnz(A)``, ``l_i`` and ``u_i`` the entries of row ``i`` left
            of and from the diagonal, ``lv_f`` the levels of the forward dependency DAG (rows of one
            level are independent; Anderson and Saad 1989), ``w`` the index width, ``V = 8`` bytes
            per ``float64``: ``W = 2 sum_{(i,j)} |{k < min(i, j) : (i,k), (k,j) in pattern}| +
            nnz(L)`` (the multiply-adds of the row recurrence plus the divisions), ``Q = O(z (V +
            w))`` (the factorization's ``2V z``, the two triangle gathers and the prepared solves'
            triangle extraction), ``D = lv_f + O(log z)``, ``L = O(1)`` and ``S = 10`` (the prepared
            solves read per direction one zero pivot, and size the triangle extraction with three
            boolean-mask selects and one bincount).

            Breakdown: Executed, float64 on the CPU: one single-threaded Rust pass over the rows
            (``D = n``, ``L = 13`` plus the pair's setup) with no padding. Otherwise (float32,
            accelerator) the torch loop runs one batch per (level, degree position), the upper side
            padded to the batch's widest lower count: ``D = D_a = sum_levels max_i (l_i + u_i)``,
            ``L = 11 D_a + 50`` (eleven kernels per step, about 50 for the two triangle gathers and
            the two prepared solves) and ``S = 10``; the recurrence itself reads nothing back. The
            padded upper side and ``analyze_ilu0``'s gathers make executed ``W`` an order of
            magnitude above the algorithmic count (about 19 times on a 5-point stencil, first
            setup). The first setup on a structure also pays ``analyze_ilu0``: about ``L = 28 D_a``
            and ``S = 2.2 D_a`` (per step the masked selects and size reads of its plan). Setup is
            latency-bound, not flop-bound.

            Complexity: O(sum_i l_i (l_i + u_i)) time (O(z) for stencils), O(z) memory (the
            combined factor and the two triangles).

            Roofline: ``sum W / sum Q`` over the phase is below 0.1 flop per byte
            (memory-bound): the factorization alone is (2 c + 1) / (2V), and the triangle
            gathers and extractions add traffic and no flops.

            Work-depth: W/D = W / lv_f, level-limited; the Rust path runs ``D = n``.
        Apply, per call with ``k`` columns:
            two sparse triangular solves against ``L`` (unit diagonal stored explicitly) and ``U``,
            ``lv_b`` the levels of ``U``: ``W = 2 (z + n) k``, ``Q = (z + n)(V + w) + 2 (n + 1) w +
            4Vnk``, ``D = lv_f + lv_b`` (a recurrence per solve; Anderson and Saad 1989, Naumov
            2011), ``L = 2`` through the vendor solve (CPU and CUDA; ``O(lv)`` per solve when
            level-scheduled) and ``S = 0``.

            Complexity: O((z + n) k) time, O(n k) workspace (the intermediate ``y``).

            Roofline: W/Q is about 0.11 flop per byte at ``k = 1``, ``w = 4`` and ``z = 5n``
            (5-point stencil), approaching ``2 / (V + w) = 0.17`` as ``z / n`` grows (memory-bound).

            Work-depth: W/D = (z + n) 2k / (lv_f + lv_b), low: depth, not flops, limits
            parallel speed-up (``Placement.SEQUENTIAL_SWEEP``).

    Mathematical Properties:
        - ``M ≈ A`` via incomplete LU factorization (no fill-in beyond
          ``A``'s original non-zero pattern - natural ordering, no
          pivoting).
        - ``z = (LU)^{-1}r`` via forward/backward sparse triangular solves.
        - Not guaranteed SPD even if ``A`` is SPD.

    Example:
        >>> import torch
        >>> matrix = (torch.eye(3, dtype=torch.float64) * 2.0).to_sparse_csr()
        >>> precond = ILUPreconditioner()
        >>> precond.setup(matrix)
        >>> z = precond.apply(torch.ones(3, dtype=torch.float64))
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def __init__(self) -> None:
        """Register the (not yet computed) combined LU-factor buffer."""
        nn.Module.__init__(self)
        self._pattern: ILU0Pattern | None = None
        self._prepared: Prepared | None = None

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Compute and register the sparse ILU(0) factorization of ``matrix``.

        State is assigned only after every step succeeded, so a failed setup
        keeps the previous complete factor, solve pair and pattern.

        Args:
            matrix (torch.Tensor): Sparse CSR system matrix ``A``, shape
                ``(n, n)``.
            context (PreconditionerContext | None): Ignored.
        """
        _require_csr(matrix, "ILUPreconditioner.setup")
        factors = _factors(matrix, self._pattern)
        prepared = Prepared(factors.operator, factors.solves)
        self._pattern = factors.pattern
        self._prepared = prepared
        return self

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Solve ``(LU) z = r`` via sparse forward/backward triangular solves.

        ``L``'s implicit unit diagonal (never stored in the combined
        factor) is materialized explicitly by ``build_sparse_lu_solve_cache``
        before being handed to ``triangular_solve`` - which has no
        unit-diagonal convention of its own and would otherwise divide by
        a structurally-zero diagonal (frozen to ``target``, per
        ``triangular_solve``'s own zero-diagonal handling - silently wrong
        here, not just inefficient). ``U`` is the combined factor's own
        diagonal-and-upper part, used as-is.

        Args:
            residual (torch.Tensor): Residual vector(s) ``r``, shape
                ``(n,)`` or ``(n, k)``.
            context (PreconditionerContext | None): Ignored (ILU doesn't
                need context).

        Returns:
            torch.Tensor: Preconditioned residual ``z = (LU)^{-1}r``.
        """
        return self._state().solves.solve(residual)
