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
