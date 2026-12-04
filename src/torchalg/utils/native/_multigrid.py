"""Multigrid hierarchy and cycle bindings, with the Galerkin and prolongation kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
from numpy.typing import NDArray

from torchalg import _rust
from torchalg.utils.native._arrays import _csr, _CsrArg, _view
from torchalg.utils.native.kernels import SweepOrder

if TYPE_CHECKING:
    from collections.abc import Sequence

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


def _csr_tensor(
    arrays: tuple[NDArray[Any], NDArray[Any], NDArray[Any]], shape: tuple[int, int]
) -> torch.Tensor:
    crow, col, values = (torch.from_numpy(a) for a in arrays)
    return torch.sparse_csr_tensor(crow, col, values, shape, check_invariants=False)


def galerkin(prolongation: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """The Galerkin operator ``P^T A P``, summed in the torch product's order.

    Cost:
        ``W = 2 Σ_{a_ik ≠ 0} nnz(P_k:) + 2 Σ_{p_ji ≠ 0} nnz((AP)_i:)``,
        ``Q = V (z + z_P + z_c) + w (z + z_P + z_c + 3 n) + 8 z_c``, ``D = W``, ``L = 1``,
        ``S = 0``: two SpGEMMs by Gustavson's row method, ``AP`` then ``P^T (AP)``, with
        ``z_P = nnz(P)`` and ``z_c`` the coarse operator's entries; faer runs sequentially
        (``Par::Seq``), rows sorted afterwards.

        Complexity: ``O(z m_P + z_P m_AP)`` time, ``O(z + z_P + z_AP + z_c)`` memory.

        Roofline: ``W/Q`` is about 0.5 flop per byte (memory-bound).

        Work-depth: ``W/D = 1`` (sequential).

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

    Cost:
        ``W = 2 Σ_{a_ik ≠ 0} nnz(P0_k:) + 2 z_P``,
        ``Q = V (z + z_0 + z_P) + w (z + z_0 + z_P + 3 n) + 8 z_P``, ``D = W``, ``L = 1``,
        ``S = 0``, with ``z_0 = nnz(P0)`` and ``z_P`` the entries of the union pattern: the
        SpGEMM ``A P0`` by Gustavson's row method, then per entry one scaling by the row's
        inverse diagonal and one subtraction. Sequential.

        Complexity: ``O(z m_P0 + z_P)`` time, ``O(z + z_0 + z_P)`` memory.

        Roofline: ``W/Q`` is about 0.3 flop per byte (memory-bound).

        Work-depth: ``W/D = 1`` (sequential).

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

    Cost:
        ``W = 0``, ``I = O(Σ_l z_l)``, ``Q = 2 Σ_l (z_l + z_T,l)(V + w) + 2 V c^2``,
        ``D = Σ_l z_l``, ``L = 1``, ``S = 0``, for hierarchy levels ``l`` with
        ``z_l = nnz(A_l)``, ``z_T,l = nnz(P_l)`` (``R_l`` the same) and coarse order ``c``: one
        sequential pass validates each level's CSR, checks that the dimensions chain and copies
        every operand. Smoother preparation (colouring, level schedules) is counted by
        ``gauss_seidel`` on the same matrices.

        Complexity: ``O(C_op z_0)`` time, ``O(C_op z_0 + c^2)`` memory, with
        ``C_op = Σ z_l / z_0``.

        Roofline: integer-bound (``W = 0``, ``I = O(Σ z_l)``); not a flop roofline.

        Work-depth: ``I/D = 1`` (sequential).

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

    Cost:
        ``W = 0``, ``I = O(Σ_l z_l)``, ``Q = 2 Σ_l (z_l + z_T,l)(V + w) + 2 V c^2``,
        ``D = Σ_l z_l``, ``L = 1``, ``S = 0``: identical to ``multigrid``; the K-cycle differs
        only in how the compiled hierarchy is applied (``multigrid_apply``).

        Complexity: ``O(C_op z_0)`` time, ``O(C_op z_0 + c^2)`` memory, with
        ``C_op = Σ z_l / z_0``.

        Roofline: integer-bound (``W = 0``, ``I = O(Σ z_l)``); not a flop roofline.

        Work-depth: ``I/D = 1`` (sequential).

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

    Cost:
        ``W = 0``, ``I = O(z_0)``, ``Q = 2 z_0 (V + w)``, ``D = z_0``, ``L = 1``, ``S = 0``: one
        pass validates and copies the shared finest matrix; the components are shared, not
        copied.

        Complexity: ``O(z_0)`` time, ``O(z_0)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(z_0)``); not a flop roofline.

        Work-depth: ``I/D = 1`` (sequential).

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

    Cost:
        ``W = k (Σ_l γ^l W_l + 2 γ^{L_l} c^2)``, with ``W_l = ν (2 z_l + 7 n_l) + 2 z_l + 4 z_T,l``
        ``+ 2 n_l``,
        ``Q = Σ_l γ^l (z_l (V + w) (ν + 1) + 2 z_T,l (V + w)) + O(V k Σ_l γ^l n_l)``,
        ``D = Σ_l γ^l (ν D_gs,l + 3 (ceil(log2 m_l) + 1) + 4) + γ^{L_l} (ceil(log2 c) + 1)``,
        ``L = 1``, ``S = 0``, for one cycle of ``L_l`` levels with visit factor ``γ = 1`` (V),
        ``2`` (W) and, for the K-cycle, up to two corrections per intermediate level plus three
        dots and a product per inner step (unverified), ``ν = ν_pre + ν_post`` symmetric
        Gauss-Seidel iterations (the solve-time smoother of ``cost-model.md``),
        ``z_T,l = nnz(P_l)``, ``k`` columns and ``D_gs,l`` the smoother's depth: ``2 n_l``
        natural, ``lv_f + lv_b`` on wide levels, ``2 c_g`` multicolour. Per level: the residual
        ``2 z_l k``, restriction and prolongation ``4 z_T,l k``, the correction ``n_l k``. In
        work units (``1 WU = 2 z_0 k``) the cycle is about ``C_op (ν + 1 + 2 z_T,0 / z_0)`` WU
        for a V-cycle, with ``C_op = Σ z_l / z_0``. A composite applies its components in
        sequence, each on the residual left by the previous ones, adding one residual SpMV per
        component; a block of columns runs column by column for the K-cycle only.

        Complexity: ``O(C_op z_0 ν k)`` time, ``O(k Σ_l n_l)`` workspace.

        Roofline: ``W/Q`` is about 0.17 flop per byte (memory-bound, the SpMV regime).

        Work-depth: ``W/D`` is level-limited in natural order (sequential Gauss-Seidel dominates
        the depth) and parallel for multicolour or Jacobi smoothing.

    Args:
        handle: Handle from ``multigrid`` or ``multigrid_composite``.
        rhs: float64 right-hand side, shape ``(n,)``, or a block of ``k`` columns,
            shape ``(n, k)``, each column bitwise its own one-column cycle.

    Returns:
        torch.Tensor: The cycle's result, same shape as ``rhs``.
    """
    return torch.from_numpy(handle.apply(_view(rhs), torch.get_num_threads()))
