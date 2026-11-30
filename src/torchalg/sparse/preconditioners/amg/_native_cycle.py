"""Whole multigrid cycles compiled into one extension call, resolved per device.

``export_cycle`` is the ``CycleExport`` the sparse presets give their ``VCycle`` or
``WCycle``. It looks the finest matrix's device type up in ``CYCLE_EXPORT_BY_DEVICE``;
on the CPU, ``export_native_cycle`` copies a smoothed-aggregation hierarchy into the
extension when every level exports: float64 CSR matrices and transfers with int32
indices outside autograd, the native symmetric Gauss-Seidel smoother
(``NativeSymmetricGaussSeidel``), and the dense LU coarse solve. One level that does not
export keeps the torch cycle for the whole hierarchy.

Weighted-Jacobi levels do not export. Their sweeps are products, which torch runs on
several threads and the extension on one: the compiled V-cycle measured 0.85-0.92x the
torch cycle on the 2-d Laplacian at n = 10 000 and the 27-point box at n = 2744, while
the Gauss-Seidel levels, a sequential recurrence on either path, gain the launches the
torch cycle spends around them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch

from torchalg.multigrid.coarse_solve import LUCoarseSolve
from torchalg.sparse.kernels.triangular import ZERO_PIVOT_TOL
from torchalg.utils import native

from ._gauss_seidel import NativeSymmetricGaussSeidel
from .transfer import SparseTransferOperator

if TYPE_CHECKING:
    from torchalg.multigrid import CompiledCycle, CycleExport, CycleShape, PreparedHierarchy
    from torchalg.multigrid.hierarchy import PreparedFineLevel


@dataclass(frozen=True, slots=True)
class NativeCycle:
    """A V- or W-cycle whose every level runs in the extension, one call per apply.

    Equal to the torch cycle to rounding: the same sweeps (the very core
    ``NativeSymmetricGaussSeidel`` calls, bitwise), then residuals, transfers and LU
    substitutions in the same order, with the products summed in another order.

    Cost:
        Apply, one column, in ``VCycle``'s notation with ``NativeSymmetricGaussSeidel``'s
        sweeps: ``W = sum_l [(a + b)(2z_l + 2n_l) + (z_l - n_l) + 2z_l + n_l + 4p_l + n_l]
        + 2c^2`` (sweeps, ``U x`` once for the post-smoothing, residual, both transfers,
        correction, LU substitutions), ``Q`` one read of each stored entry per use,
        ``L = 1`` and ``S = 0`` per apply instead of the torch cycle's per-level
        launches. Single-threaded, so ``D = W``.

    Attributes:
        shape (CycleShape): The cycle compiled.
        handle (native.Multigrid): The extension's copy of every level.
    """

    shape: CycleShape
    handle: native.Multigrid

    def takes(self, rhs: torch.Tensor) -> bool:
        """Whether ``rhs`` is one float64 CPU column outside autograd.

        Blocks keep the torch cycle, whose library products load each entry once for
        all columns.

        Args:
            rhs (torch.Tensor): Right-hand side about to be applied.

        Returns:
            bool: ``True`` when ``__call__`` accepts ``rhs``.
        """
        column = rhs.ndim == 1 or (rhs.ndim == 2 and rhs.shape[-1] == 1)
        return column and rhs.device.type == "cpu" and native.eligible(rhs)

    def __call__(self, rhs: torch.Tensor) -> torch.Tensor:
        """One cycle from the zero guess.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, 1)``.

        Returns:
            torch.Tensor: The cycle's result, same shape as ``rhs``.
        """
        if rhs.ndim == 1:
            return native.multigrid_apply(self.handle, rhs)
        return native.multigrid_apply(self.handle, rhs[:, 0]).unsqueeze(-1)

    def moved_to(self, device: torch.device, dtype: torch.dtype) -> None:
        """Drop the copy on a move: the moved hierarchy applies the torch cycle.

        Args:
            device (torch.device): Target device.
            dtype (torch.dtype): Target floating dtype.
        """
        del device, dtype


def _exportable_csr(matrix: torch.Tensor) -> bool:
    return (
        matrix.is_sparse_csr
        and matrix.crow_indices().dtype == torch.int32
        and native.eligible(matrix.values())
        and not matrix.requires_grad
    )


def _exportable_dense(values: torch.Tensor) -> bool:
    return native.eligible(values) and not values.requires_grad


def _native_level(level: PreparedFineLevel) -> native.MultigridLevel | None:
    transfer = level.transfer
    if not isinstance(transfer, SparseTransferOperator):
        return None
    smoother = level.smoother
    if not isinstance(smoother, NativeSymmetricGaussSeidel):
        return None
    prolongation, restriction = transfer.prolongation, transfer.restriction
    if not all(_exportable_csr(t) for t in (smoother.matrix, prolongation, restriction)):
        return None
    # The tolerance ``_prepare_native`` gave the standalone sweeps.
    return native.MultigridLevel(smoother.matrix, ZERO_PIVOT_TOL, prolongation, restriction)


def export_native_cycle(hierarchy: PreparedHierarchy, shape: CycleShape) -> NativeCycle | None:
    """Copy ``hierarchy`` into the extension, or ``None`` when some level does not export.

    Args:
        hierarchy (PreparedHierarchy): Prepared hierarchy on the CPU.
        shape (CycleShape): Gamma and smoothing steps of the cycle to compile.

    Returns:
        NativeCycle | None: The compiled cycle, or ``None`` to keep the torch cycle.
    """
    coarse = hierarchy.coarsest.coarse_solve
    if not isinstance(coarse, LUCoarseSolve) or coarse.pivots.dtype != torch.int32:
        return None
    if not _exportable_dense(coarse.lu):
        return None
    levels = [_native_level(level) for level in hierarchy.fine]
    exported = [level for level in levels if level is not None]
    if len(exported) != len(levels):
        return None
    handle = native.multigrid(
        exported, coarse.lu, coarse.pivots, shape.gamma, shape.n_pre, shape.n_post
    )
    return NativeCycle(shape, handle)


CYCLE_EXPORT_BY_DEVICE: Mapping[str, CycleExport] = MappingProxyType({"cpu": export_native_cycle})
"""The one place that maps a device type to its whole-cycle export.

Unlisted device types keep the torch cycle. ``"cpu"`` compiles a Gauss-Seidel smoothed
hierarchy into ``NativeCycle``: one extension call per apply instead of the torch cycle's
launches around every sweep. Callers never branch on the device; the sparse presets pass
``export_cycle`` to their cycle."""


def export_cycle(hierarchy: PreparedHierarchy, shape: CycleShape) -> CompiledCycle | None:
    """The ``CycleExport`` registered for the device of ``hierarchy``'s finest matrix.

    Args:
        hierarchy (PreparedHierarchy): Freshly prepared hierarchy.
        shape (CycleShape): Gamma and smoothing steps of the cycle to compile.

    Returns:
        CompiledCycle | None: The compiled cycle, or ``None`` to keep the torch cycle.
    """
    export = CYCLE_EXPORT_BY_DEVICE.get(hierarchy.levels[0].matrix.device.type)
    return None if export is None else export(hierarchy, shape)
