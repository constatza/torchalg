"""Whole multigrid cycles compiled into one extension call, resolved per device.

``export_cycle`` is the ``CycleExport`` the sparse presets give their ``VCycle`` or
``WCycle`` (``vcycle_amg``, ``wcycle_amg``, and the adaptive SA, bootstrap AMG and
BootCMatch presets through ``_presets.prebuilt_cycle``). It looks the finest matrix's
device type up in ``CYCLE_EXPORT_BY_DEVICE``; on the CPU, ``export_native_cycle`` copies
a hierarchy into the extension when every level exports: float64 CSR matrices and
transfers whose indices fit 32 bits (``native.csr_operand``) outside autograd, the native symmetric Gauss-Seidel
smoother (``NativeSymmetricGaussSeidel``), and the dense LU or (pseudo-)inverse coarse
solve. One level that does not export keeps the torch cycle for the whole hierarchy.
BootCMatch exports each hierarchy of its composite; the products between them stay torch.

Weighted-Jacobi levels do not export. Their sweeps are products, which torch runs in
MKL, whose single-threaded CSR product is about 1.5x faster than the extension's (2-d
Laplacian n = 40 000: 100 against 150 us); compiling the cycle saves only launches. Even
with the products row-parallel at torch's thread count, measured in-process against the
torch cycle over 1-4 threads, every preset loses from n = 10 000 on (0.57-0.90x at the
27-point box n = 27 000 and the 2-d Laplacian n = 40 000; BootCMatch 0.72-0.79x at
n = 10 000) and wins only at the box n = 2744 on one or two threads. The Gauss-Seidel levels, a sequential recurrence on either
path, gain the launches the torch cycle spends around them: 1.09-1.19x aggregation,
1.22-1.28x adaptive SA and bootstrap AMG, 1.07-1.25x BootCMatch.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import torch

from torchalg.execution import FallbackReason, dispatch, emit
from torchalg.multigrid.coarse_solve import LUCoarseSolve, PseudoInverseCoarseSolve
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

    Equal to the torch cycle to rounding: the same sweeps in each level's order
    (``NativeSymmetricGaussSeidel.order``, natural or multicolour; the very core
    ``NativeSymmetricGaussSeidel`` calls, bitwise), then residuals, transfers and the
    coarse LU substitutions or inverse product in the same order, with the products
    summed in another order. An ``(n, k)`` block runs one k-wide cycle: every level
    matrix, sweep, transfer and coarse factor is read once for all ``k`` columns, and
    column ``j`` is bitwise the one-column cycle of ``rhs[:, j]``.

    Cost:
        Apply, per column, in ``VCycle``'s notation with ``NativeSymmetricGaussSeidel``'s
        sweeps: ``W = sum_l [(a + b)(2z_l + 2n_l) + (z_l - n_l) + 2z_l + n_l + 4p_l + n_l]
        + 2c^2`` (sweeps, ``U x`` once for the post-smoothing, residual, both transfers,
        correction, LU substitutions or the inverse product), ``Q`` one read of each stored entry per use,
        ``L = 1`` and ``S = 0`` per apply instead of the torch cycle's per-level
        launches. A ``k``-column block reads each stored entry once for all columns, so
        ``Q`` keeps one matrix read per use plus ``k`` times the vector traffic. The products run on one thread; a sweep splits its rows over
        ``torch.get_num_threads()`` threads only when both of its triangles' dependency
        levels are wide (``LEVEL_WIDTH_MIN`` rows on average), so otherwise ``D = W``.

    Attributes:
        shape (CycleShape): The cycle compiled.
        handle (native.Multigrid): The extension's copy of every level.
    """

    shape: CycleShape
    handle: native.Multigrid

    def takes(self, rhs: torch.Tensor) -> bool:
        """Whether ``rhs`` is a float64 CPU column ``(n,)`` or block ``(n, k)`` outside autograd.

        Args:
            rhs (torch.Tensor): Right-hand side about to be applied.

        Returns:
            bool: ``True`` when ``__call__`` accepts ``rhs``.
        """
        return rhs.ndim in (1, 2) and native.host_operand(rhs)

    def __call__(self, rhs: torch.Tensor) -> torch.Tensor:
        """One cycle from the zero guess.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.

        Returns:
            torch.Tensor: The cycle's result, same shape as ``rhs``.
        """
        return native.multigrid_apply(self.handle, rhs)

    def native_pcg_preconditioner(self) -> native.PcgMultigrid:
        """The handle as a preconditioner the native PCG loop applies itself.

        Returns:
            native.PcgMultigrid: This cycle, one apply per PCG iteration.
        """
        return native.PcgMultigrid(self.handle)

    def moved_to(self, device: torch.device, dtype: torch.dtype) -> None:
        """Drop the copy on a move: the moved hierarchy applies the torch cycle.

        Args:
            device (torch.device): Target device.
            dtype (torch.dtype): Target floating dtype.
        """
        del device, dtype
        emit("native_cycle", FallbackReason.NATIVE_CYCLE_DROPPED_ON_MOVE)

    def __reduce__(self) -> tuple[type[None], tuple[()]]:
        """Pickle as ``None``: the extension's copy does not pickle and cannot be rebuilt here.

        A loaded hierarchy applies the torch cycle until the next ``setup`` compiles it
        again, as after a move.

        Returns:
            tuple[type[None], tuple[()]]: A load calls ``NoneType()``, which is ``None``.
        """
        return (type(None), ())


def _exportable_csr(matrix: torch.Tensor) -> torch.Tensor | None:
    # The copy outlives this call, so a grad-tracked matrix stays torch even under no_grad.
    return None if matrix.requires_grad else native.csr_operand(matrix)


def _exportable_dense(values: torch.Tensor) -> bool:
    return native.eligible(values) and not values.requires_grad


def _native_level(level: PreparedFineLevel) -> native.MultigridLevel | None:
    transfer = level.transfer
    if not isinstance(transfer, SparseTransferOperator):
        return None
    smoother = level.smoother
    if not isinstance(smoother, NativeSymmetricGaussSeidel):
        return None
    matrix = _exportable_csr(smoother.matrix)
    prolongation = _exportable_csr(transfer.prolongation)
    restriction = _exportable_csr(transfer.restriction)
    if matrix is None or prolongation is None or restriction is None:
        return None
    # The tolerance ``_prepare_native`` gave the standalone sweeps.
    return native.MultigridLevel(matrix, ZERO_PIVOT_TOL, prolongation, restriction, smoother.order)


def _native_coarse(coarse: object) -> native.CoarseLu | native.CoarseInverse | None:
    match coarse:
        case LUCoarseSolve(lu=lu, pivots=pivots) if (
            pivots.dtype == torch.int32 and _exportable_dense(lu)
        ):
            return native.CoarseLu(lu, pivots)
        case PseudoInverseCoarseSolve(inverse=inverse) if _exportable_dense(inverse):
            return native.CoarseInverse(inverse)
        case _:
            return None


def export_native_cycle(hierarchy: PreparedHierarchy, shape: CycleShape) -> NativeCycle | None:
    """Copy ``hierarchy`` into the extension, or ``None`` when some level does not export.

    Args:
        hierarchy (PreparedHierarchy): Prepared hierarchy on the CPU.
        shape (CycleShape): Gamma and smoothing steps of the cycle to compile.

    Returns:
        NativeCycle | None: The compiled cycle, or ``None`` to keep the torch cycle.
    """
    coarse = _native_coarse(hierarchy.coarsest.coarse_solve)
    if coarse is None:
        return None
    levels: list[native.MultigridLevel] = []
    for level in hierarchy.fine:
        exported = _native_level(level)
        if exported is None:
            return None
        levels.append(exported)
    handle = native.multigrid(levels, coarse, shape.gamma, shape.n_pre, shape.n_post)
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
    export = dispatch(
        CYCLE_EXPORT_BY_DEVICE, hierarchy.levels[0].matrix.device, "cycle_export", None
    )
    return None if export is None else export(hierarchy, shape)
