"""Whole multigrid cycles compiled into one extension call on the CPU.

The sparse AMG package ``__init__`` registers ``compile_native_cycle`` as the ``"cpu"`` compiler
of ``multigrid.cycle.CYCLE_EXPORT_BY_DEVICE``, which every ``VCycle``, ``WCycle`` and ``KCycle``'s default
export (``export_registered``) calls once it has decided that the finest matrix is on the
native contract; importing this module imports the package, and so does importing any smoother it
compiles (``NativeSymmetricGaussSeidel``, ``PreparedForwardBackwardGaussSeidel``,
``PreparedJacobi``), since all live in the package. It copies the hierarchy into the
extension when every level exports: float64 CSR matrices and transfers whose indices fit
32 bits (``native.csr_operand``) or a float64 dense basis (``DenseTransferOperator``,
POD2G), the native symmetric Gauss-Seidel smoother (``NativeSymmetricGaussSeidel``), the
forward/backward Gauss-Seidel (``PreparedForwardBackwardGaussSeidel``: forward sweeps from
zero before the coarse correction, backward sweeps after it, the direction bound to the
cycle's pre/post role as the torch smoother binds it) or weighted Jacobi
(``PreparedJacobi``), or block Gauss-Seidel (``PreparedBlockGaussSeidel`` over native
sweeps on ``M``: the right-hand side scaled by the node blocks' pseudo-inverses in the
extension, the residual on the level matrix), and the dense LU or (pseudo-)inverse coarse solve (``Compiled``).
Each piece's exporter sits in a read-only registry keyed on its exact prepared type
(``NATIVE_SMOOTHER_BY_TYPE``, ``NATIVE_TRANSFER_BY_TYPE``, ``NATIVE_COARSE_BY_TYPE``); a type
outside one has no native form. One
level that does not export makes the whole hierarchy ``Refused``, checked before anything
is narrowed or copied: a solve on the native contract refuses the native loop and an apply
on a float64 CPU right-hand side raises. BootCMatch compiles each hierarchy of its
composite, then the composite itself over them (``compile_native_composite``,
a ``NativeCycle`` over the composite handle): its residual products and corrections run in the
same call.

Weighted-Jacobi levels export so that every AMG runs inside the native PCG loop like
IC(0). Their sweeps are products, and MKL's single-threaded CSR product is about 1.5x
faster than the extension's, so the gain is the torch cycle's launches and the torch PCG
loop's 45-60 us per iteration. The 3-D 7-point Laplacian at 4 threads (contended
machine): ms per PCG iteration 1.8-3.1x faster at n = 900 for aggregation, POD2G,
adaptive SA and bootstrap AMG, 0.96-1.8x at n = 2940; at n = 10 648 POD2G 1.7-2.0x,
adaptive SA and bootstrap AMG 0.83-1.16x, two-level aggregation 0.64-0.80x (its 1309-row
coarse LU substitution is slower natively, 349 against 242 us). No size threshold: no
method lost by more than 1.3x on the median. The Gauss-Seidel levels, a sequential
recurrence on either path, gain the launches the torch cycle spends around them:
1.09-1.19x aggregation, 1.22-1.28x adaptive SA and bootstrap AMG, 1.07-1.25x BootCMatch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Concatenate, assert_never

import torch

from torchalg.multigrid.block_relaxation import PreparedBlockGaussSeidel
from torchalg.multigrid.coarse_solve import LUCoarseSolve, PseudoInverseCoarseSolve
from torchalg.multigrid.hierarchy import Compiled, KCycleGamma, Refused, VGamma, WGamma
from torchalg.multigrid.jacobi import PreparedJacobi
from torchalg.utils import native
from torchalg.utils.dense_transfer import DenseTransferOperator
from torchalg.utils.numerics import ZERO_PIVOT_TOL

from ._gauss_seidel import NativeSymmetricGaussSeidel, PreparedForwardBackwardGaussSeidel
from .transfer import SparseTransferOperator

if TYPE_CHECKING:
    from torchalg.multigrid import CycleShape
    from torchalg.multigrid.hierarchy import PreparedLevels
    from torchalg.multigrid.protocols import CompiledCycle


@dataclass(frozen=True, slots=True)
class NativeCycle:
    """A V-, W- or K-cycle, or BootCMatch's composite of them, run in the extension, one call per apply.

    ``handle`` is a ``Multigrid`` (every level of one hierarchy) or the ``MultigridComposite``
    over several hierarchies' handles: from ``x = 0`` each cycle of the application order adds
    its cycle of ``rhs - A x`` (the first visit's product is on the zero iterate, so it
    cycles ``rhs`` itself: the same values), the residuals and corrections in the same call.

    Equal to the torch cycle to rounding: the same sweeps in each level's order
    (``NativeSymmetricGaussSeidel.order``, natural or multicolour; the very core
    ``NativeSymmetricGaussSeidel`` calls, bitwise; ``PreparedForwardBackwardGaussSeidel``'s
    triangular solves row by row; ``PreparedJacobi``'s expressions), then
    residuals, transfers and the
    coarse LU substitutions or inverse product in the same order, with the products
    summed in another order. An ``(n, k)`` block runs one k-wide cycle: every level
    matrix, sweep, transfer and coarse factor is read once for all ``k`` columns, and
    column ``j`` is bitwise the one-column cycle of ``rhs[:, j]``; a K-cycle, nonlinear in
    its input, runs a block column by column. The K-cycle's inner flexible-CG steps keep
    the torch ``KCycle``'s scalar expressions and early-stop test, with the dots and norms
    summed in another order.

    Cost:
        Setup, ``compile_native_cycle``:
            ``compile_native_cycle`` (``compile_native_composite`` for the composite handle): the
            hierarchy's setup is already paid; this only copies it. ``W = 0``, ``Q = Σ_l [z_l (V +
            w) + n_l w] + stored smoother and transfer data`` (one read and one write of the
            hierarchy, indices narrowed to 32 bits), ``D = O(Σ_l z_l)`` (sequential copies), ``L =
            0`` and ``S = 0`` (no torch dispatch, only extension calls).

            Complexity: O(Σ_l z_l) = O(C_op z_0) time and memory (a second copy of
            the hierarchy, ``C_op = Σ z_l / z_0`` the operator complexity).

            Roofline: integer-bound (W = 0, I = O(Σ_l z_l)); not a flop roofline.

            Work-depth: W/D = 0, sequential (a copy).
        Apply, per call with ``k`` columns:
            in ``VCycle``'s notation (``a`` pre and ``b`` post sweeps, ``p_l`` the stored entries of
            ``P_l``, ``c`` the coarse order) with ``NativeSymmetricGaussSeidel``'s sweeps, for a
            V-cycle: ``W = k {sum_l [(a + b)(2z_l + 2n_l) + (z_l - n_l) + 2z_l + n_l + 4p_l + n_l] +
            2c^2}`` (sweeps, ``U x`` once for the post-smoothing, residual, both transfers,
            correction, LU substitutions or the inverse product), in work units (``1 WU = 2 z_0 k``)
            about ``(a + b) C_op + 2 sum_l nnz(P_l) / z_0`` WU plus the transfers (``4 p_l`` per
            level, unverified as a closed form). ``Q = u Σ_l z_l (V + w) + O(V n_0 k)`` (one read of
            each stored entry per use, ``u`` the uses of a level matrix per apply; unverified), ``L
            = 1`` and ``S = 0`` per apply instead of the torch cycle's per-level launches. A
            ``k``-column block reads each stored entry once for all columns, so ``Q`` keeps one
            matrix read per use plus ``k`` times the vector traffic. The products run on one thread;
            a sweep splits its rows over ``torch.get_num_threads()`` threads only when both of its
            triangles' dependency levels are wide (``LEVEL_WIDTH_MIN`` rows on average), so
            otherwise ``D = W``.

            Complexity: O(C_op z_0 k) time, O(n_0 k) memory (workspace), the same
            for a W-cycle up to its visit counts.

            Roofline: W/Q = about 0.15 flops per byte at ``k = 1``
            (``2 / (V + w)`` per stored entry use; memory-bound), rising with ``k``.

            Work-depth: W/D = 1 when ``D = W`` (sequential), up to ``min(threads,
            level width)`` when the sweeps split their rows.

        Composite handle: the ``s`` cycles' Cost above plus ``s - 1`` residuals
        ``rhs - A x`` (``2z`` each) and corrections (``n`` each), ``L = 1`` and
        ``S = 0`` per apply instead of the torch composite's ``s`` products and
        launches per cycle.

    Attributes:
        shape (CycleShape): The cycle compiled.
        handle (native.Multigrid | native.MultigridComposite): The extension's copy of every
            level, or the composite over the components' handles and its copy of ``A``.
    """

    shape: CycleShape
    handle: native.Multigrid | native.MultigridComposite

    def takes(self, rhs: torch.Tensor) -> bool:
        """Whether ``rhs`` is a float64 CPU column ``(n,)`` or block ``(n, k)``.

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


type _Narrow = Callable[[torch.Tensor], torch.Tensor | None]
"""A level CSR as the extension takes it, or ``None`` when it does not export."""


def _fits(matrix: torch.Tensor) -> torch.Tensor | None:
    """The check pass's ``_Narrow``: ``matrix`` itself when it exports, nothing narrowed."""
    return matrix if native.csr_fits(matrix) else None


type _NativeSmoother = (
    native.LevelGaussSeidel
    | native.LevelForwardBackwardGaussSeidel
    | native.LevelJacobi
    | native.LevelBlockGaussSeidel
)
type _NativeTransfer = native.LevelSparseTransfer | native.LevelDenseTransfer
type _NativeCoarse = native.CoarseLu | native.CoarseInverse


def _export_symmetric_gauss_seidel(
    smoother: NativeSymmetricGaussSeidel, narrow: _Narrow
) -> native.LevelGaussSeidel | None:
    matrix = narrow(smoother.matrix)
    # The tolerance ``_prepare_native`` gave the standalone sweeps.
    return (
        None if matrix is None else native.LevelGaussSeidel(matrix, ZERO_PIVOT_TOL, smoother.order)
    )


def _export_forward_backward_gauss_seidel(
    smoother: PreparedForwardBackwardGaussSeidel, narrow: _Narrow
) -> native.LevelForwardBackwardGaussSeidel | None:
    exported = narrow(smoother.matrix)
    # The tolerance ``prepare_triangular_solve`` froze the torch sweeps' rows at.
    return (
        None
        if exported is None
        else native.LevelForwardBackwardGaussSeidel(exported, ZERO_PIVOT_TOL)
    )


def _export_block_gauss_seidel(
    smoother: PreparedBlockGaussSeidel, narrow: _Narrow
) -> native.LevelBlockGaussSeidel | None:
    sweeps = smoother.sweeps
    if not isinstance(sweeps, NativeSymmetricGaussSeidel) or not native.eligible(
        smoother.inverse_blocks
    ):
        return None
    exported, scaled = narrow(smoother.matrix), narrow(sweeps.matrix)
    # The tolerance ``_prepare_native`` gave the sweeps on ``M``.
    return (
        None
        if exported is None or scaled is None
        else native.LevelBlockGaussSeidel(
            exported, smoother.inverse_blocks, scaled, ZERO_PIVOT_TOL, sweeps.order
        )
    )


def _export_jacobi(smoother: PreparedJacobi, narrow: _Narrow) -> native.LevelJacobi | None:
    if not native.eligible(smoother.diag_inv):
        return None
    exported = narrow(smoother.matrix)
    return None if exported is None else native.LevelJacobi(exported, smoother.diag_inv)


def _export_sparse_transfer(
    transfer: SparseTransferOperator, narrow: _Narrow
) -> native.LevelSparseTransfer | None:
    p, r = narrow(transfer.prolongation), narrow(transfer.restriction)
    return None if p is None or r is None else native.LevelSparseTransfer(p, r)


def _export_dense_transfer(
    transfer: DenseTransferOperator, narrow: _Narrow
) -> native.LevelDenseTransfer | None:
    basis = transfer.prolongation
    if basis.layout != torch.strided or not native.eligible(basis):
        return None
    return native.LevelDenseTransfer(basis)


def _export_lu_coarse(coarse: LUCoarseSolve) -> native.CoarseLu | None:
    if coarse.pivots.dtype != torch.int32 or not native.eligible(coarse.lu):
        return None
    return native.CoarseLu(coarse.lu, coarse.pivots)


def _export_inverse_coarse(coarse: PseudoInverseCoarseSolve) -> native.CoarseInverse | None:
    return native.CoarseInverse(coarse.inverse) if native.eligible(coarse.inverse) else None


# Keyed on the exact prepared type, read at prepare time only: a type outside a registry has
# no native form and refuses the cycle, as an unknown level piece always has. No prepared
# type is subclassed, so the exact-type lookup accepts what the class patterns did.
def _entry[T, **P, X](
    key: type[T], exporter: Callable[Concatenate[T, P], X]
) -> tuple[type, Callable[Concatenate[object, P], X]]:
    """A registry row whose exporter is checked against its key type.

    The lookup holds an ``object`` whose exact type is the key, so the row's callable takes
    ``object`` and narrows by ``isinstance`` before calling the typed exporter.
    """

    def run(obj: object, /, *args: P.args, **kwargs: P.kwargs) -> X:
        if not isinstance(obj, key):
            raise TypeError(f"{type(obj).__name__} is not a {key.__name__}")
        return exporter(obj, *args, **kwargs)

    return key, run


_SMOOTHER_EXPORTERS: dict[type, Callable[[object, _Narrow], _NativeSmoother | None]] = dict(
    (
        _entry(NativeSymmetricGaussSeidel, _export_symmetric_gauss_seidel),
        _entry(PreparedForwardBackwardGaussSeidel, _export_forward_backward_gauss_seidel),
        _entry(PreparedBlockGaussSeidel, _export_block_gauss_seidel),
        _entry(PreparedJacobi, _export_jacobi),
    )
)
_TRANSFER_EXPORTERS: dict[type, Callable[[object, _Narrow], _NativeTransfer | None]] = dict(
    (
        _entry(SparseTransferOperator, _export_sparse_transfer),
        _entry(DenseTransferOperator, _export_dense_transfer),
    )
)
_COARSE_EXPORTERS: dict[type, Callable[[object], _NativeCoarse | None]] = dict(
    (
        _entry(LUCoarseSolve, _export_lu_coarse),
        _entry(PseudoInverseCoarseSolve, _export_inverse_coarse),
    )
)
NATIVE_SMOOTHER_BY_TYPE = MappingProxyType(_SMOOTHER_EXPORTERS)
NATIVE_TRANSFER_BY_TYPE = MappingProxyType(_TRANSFER_EXPORTERS)
NATIVE_COARSE_BY_TYPE = MappingProxyType(_COARSE_EXPORTERS)


def _native_smoother(smoother: object, narrow: _Narrow) -> _NativeSmoother | None:
    exporter = NATIVE_SMOOTHER_BY_TYPE.get(type(smoother))
    return None if exporter is None else exporter(smoother, narrow)


def _native_transfer(transfer: object, narrow: _Narrow) -> _NativeTransfer | None:
    exporter = NATIVE_TRANSFER_BY_TYPE.get(type(transfer))
    return None if exporter is None else exporter(transfer, narrow)


def _native_levels(levels: PreparedLevels, narrow: _Narrow) -> list[native.MultigridLevel] | None:
    """Every non-coarsest level's native form, or ``None`` at the first that has none."""
    exported: list[native.MultigridLevel] = []
    for level in levels.fine:
        smoother = _native_smoother(level.smoother, narrow)
        transfer = _native_transfer(level.transfer, narrow)
        if smoother is None or transfer is None:
            return None
        exported.append(native.MultigridLevel(smoother, transfer))
    return exported


def _native_coarse(coarse: object) -> _NativeCoarse | None:
    exporter = NATIVE_COARSE_BY_TYPE.get(type(coarse))
    return None if exporter is None else exporter(coarse)


def compile_native_cycle(levels: PreparedLevels, shape: CycleShape) -> Compiled | Refused:
    """Compile ``shape`` over on-contract ``levels`` into the extension, or refuse it.

    Every level is checked before any index is narrowed or any extension copy is made, so
    a refusal costs one pass over the level kinds.

    Cost:
        ``W = 0``, ``Q = Σ_l [z_l (V + w) + n_l w]`` for the copy (indices narrowed to 32 bits) plus
        one registry lookup per level piece, ``D = O(Σ_l z_l)``, ``L = 0`` and ``S = 0`` (a refusal
        reads only the level kinds and moves no bytes).

        Complexity: O(Σ_l z_l) time and memory, ``Σ_l z_l = C_op z_0``.

        Roofline: integer-bound (W = 0, I = O(Σ_l z_l)); not a flop roofline.

        Work-depth: W/D = 0, sequential (a copy).

    Args:
        levels (PreparedLevels): Prepared levels whose finest matrix is on the native
            contract (``multigrid.cycle.export_registered`` decided it).
        shape (CycleShape): Gamma and smoothing steps of the cycle to compile.

    Returns:
        Compiled | Refused: ``Compiled`` with the ``NativeCycle``, or ``Refused`` when the
            coarse solve or a level has no native form.
    """
    coarse = _native_coarse(levels.coarsest.coarse_solve)
    if coarse is None or _native_levels(levels, _fits) is None:
        return Refused()
    exported = _native_levels(levels, native.csr_operand)
    if exported is None:
        return Refused()
    match shape.gamma:
        case KCycleGamma(threshold=threshold):
            handle = native.k_cycle_multigrid(
                exported, coarse, threshold, shape.n_pre, shape.n_post
            )
        case VGamma():
            handle = native.multigrid(
                exported, coarse, VGamma.corrections, shape.n_pre, shape.n_post
            )
        case WGamma():
            handle = native.multigrid(
                exported, coarse, WGamma.corrections, shape.n_pre, shape.n_post
            )
        case unreachable:
            assert_never(unreachable)
    return Compiled(NativeCycle(shape, handle))


def compile_native_composite(
    matrix: torch.Tensor, cycles: Sequence[CompiledCycle], order: Sequence[int]
) -> Compiled | Refused:
    """Compile the composite of ``cycles`` over ``matrix`` in ``order``, or refuse it.

    Cost:
        ``W = 0``, ``Q = z_0 (V + w) + n_0 w`` (one copy of the finest matrix; the
        component handles are shared, not copied), ``D = O(z_0)``, ``L = 0`` and
        ``S = 0``.

        Complexity: O(z_0) time and memory.

        Roofline: integer-bound (W = 0, I = O(z_0)); not a flop roofline.

        Work-depth: W/D = 0, sequential (a copy).

    Args:
        matrix (torch.Tensor): The finest matrix every cycle was compiled over.
        cycles (Sequence[CompiledCycle]): Each hierarchy's compiled cycle, ``B_0 .. B_{r-1}``.
        order (Sequence[int]): Application order, indices into ``cycles``.

    Returns:
        Compiled | Refused: ``Compiled`` with the composite ``NativeCycle``; ``Refused`` when a
            cycle is not a one-hierarchy ``NativeCycle`` (another backend compiled it) or ``matrix``
            does not export.
    """
    natives: list[NativeCycle] = []
    handles: list[native.Multigrid] = []
    for cycle in cycles:
        if isinstance(cycle, NativeCycle) and isinstance(cycle.handle, native.Multigrid):
            natives.append(cycle)
            handles.append(cycle.handle)
    exported = native.csr_operand(matrix)
    if not natives or len(natives) < len(cycles) or exported is None:
        return Refused()
    handle = native.multigrid_composite(exported, handles, order)
    return Compiled(NativeCycle(natives[0].shape, handle))
