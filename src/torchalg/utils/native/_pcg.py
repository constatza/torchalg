"""Native PCG loop bindings: the preconditioner plans, ``PcgRun`` and its status."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, runtime_checkable

import torch
from numpy.typing import NDArray

from torchalg import _rust
from torchalg.models.execution import RefusalReason
from torchalg.utils.native._arrays import _csr, _view
from torchalg.utils.native._multigrid import Multigrid, MultigridComposite
from torchalg.utils.native.kernels import TriangularSolver


@dataclass(frozen=True, slots=True)
class PcgIdentity:
    """The unpreconditioned loop: ``w = r``."""


@dataclass(frozen=True, slots=True)
class PcgJacobi:
    """Sparse Jacobi: ``w = inv_diag * r`` with a float64 ``(n,)`` inverse diagonal."""

    inv_diag: torch.Tensor


@dataclass(frozen=True, slots=True)
class PcgTriangularPair:
    """``w = backward(forward(r))``: the substitutions of an incomplete factorization."""

    forward: TriangularSolver
    backward: TriangularSolver


@dataclass(frozen=True, slots=True)
class PcgMultigrid:
    """``w = cycle(r)``: one cycle of a compiled hierarchy or composite from the zero guess."""

    handle: Multigrid | MultigridComposite


type PcgPreconditioner = PcgIdentity | PcgJacobi | PcgTriangularPair | PcgMultigrid
"""A preconditioner the native PCG loop applies without returning to Python."""

type PcgExport = PcgPreconditioner | RefusalReason
"""The native loop's form of a preconditioner, or why the loop does not apply it."""


@runtime_checkable
class ExportsPcgPreconditioner(Protocol):
    """A preconditioner the native PCG loop can apply itself."""

    def native_pcg_preconditioner(self) -> PcgExport:
        """The loop's copy of this preconditioner, or why it has none.

        Returns:
            PcgExport: The export, or the ``RefusalReason`` that names why there is none
                (``NO_EXPORT`` when the preconditioner has no native form).
        """
        ...


def pcg_export(candidate: object) -> PcgExport:
    """The native loop's form of ``candidate``, or why the loop cannot apply it.

    Args:
        candidate (object): A preconditioner or a compiled cycle.

    Returns:
        PcgExport: Its export; ``NO_EXPORT`` when it does not implement
            ``ExportsPcgPreconditioner``.
    """
    if not isinstance(candidate, ExportsPcgPreconditioner):
        return RefusalReason.NO_EXPORT
    return candidate.native_pcg_preconditioner()


class PcgStatus(Enum):
    """Why the native PCG loop stopped."""

    CONVERGED = "converged"
    MAX_ITERATIONS = "max_iterations"
    NON_FINITE = "non_finite"
    """``(r, w)`` or ``(d, q)`` was not finite; the caller refuses the run
    (``RefusalReason.NATIVE_NON_FINITE``) and nothing is logged."""


@dataclass(frozen=True, slots=True)
class PcgRun:
    """The native PCG loop's final vectors, per-iteration telemetry and outcome.

    ``residual_norms`` holds iteration 0 and every iteration after it;
    ``energy_decrements`` one ``alpha * (r, w)`` per iteration; ``error_norms`` one
    ``||x_exact - x||_A`` per residual norm, empty without ``x_exact``; ``rw`` the last
    ``(r, w)`` (0 before any iteration).
    """

    x: torch.Tensor
    r: torch.Tensor
    w: torch.Tensor
    d: torch.Tensor
    q: torch.Tensor
    residual_norms: torch.Tensor
    energy_decrements: torch.Tensor
    error_norms: torch.Tensor
    rw: float
    iterations: int
    status: PcgStatus

    @property
    def is_non_finite(self) -> bool:
        """Whether the run met a non-finite value, which the native loop does not rescale.

        Returns:
            bool: ``True`` when the loop met a non-finite ``(r, w)`` or ``(d, q)``, or an
                error norm is not finite.
        """
        return self.status is PcgStatus.NON_FINITE or not bool(self.error_norms.isfinite().all())


def _pcg_preconditioner_arg(
    preconditioner: PcgPreconditioner,
) -> (
    NDArray[Any] | tuple[TriangularSolver, TriangularSolver] | Multigrid | MultigridComposite | None
):
    match preconditioner:
        case PcgIdentity():
            return None
        case PcgJacobi(inv_diag=inv_diag):
            return _view(inv_diag)
        case PcgTriangularPair(forward=forward, backward=backward):
            return forward, backward
        case PcgMultigrid(handle=handle):
            return handle


type DeflationOperands = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
"""``(A Z, Z, factor)`` of a DEF1 deflation, as ``pcg`` takes them."""


def _deflation_arg(deflation: DeflationOperands) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    az, z, factor = deflation
    return _view(az), _view(z), _view(factor)


def pcg(
    matrix: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor | None,
    preconditioner: PcgPreconditioner,
    rhs_norm: float,
    rtol: float,
    atol: float,
    maxiter: int,
    x_exact: torch.Tensor | None = None,
    deflation: DeflationOperands | None = None,
) -> PcgRun:
    """Fletcher-Reeves PCG with the combined-tolerance Euclidean stopping test, whole.

    Runs on the extension's pool of ``torch.get_num_threads()`` threads; the result is
    bitwise the same on any thread count. With ``x_exact`` it also records
    ``sqrt(max((x_exact - x, r), 0))`` after every residual norm, the torch history's
    ``||x - x_exact||_A``; tracking it leaves every other output bitwise unchanged.

    Cost:
        ``W = T (2 z + 12 n + W_M)``, ``Q = T (z (V + w) + (n + 1) w + 11 V n + Q_M)``,
        ``D = T (ceil(log2 m) + 3 (ceil(log2 n) + 1) + D_M + 4)``, ``L = 1``, ``S = 0``, for
        ``T <= maxiter`` iterations (the run ends on the stopping test), ``z = nnz(A)``, ``m``
        the longest row and ``W_M``, ``Q_M``, ``D_M`` the cost of one preconditioner apply. Per
        iteration: the product ``q = A d`` (``2 z``), the dots ``(r, w)``, ``(d, q)``,
        ``(r, r)`` (``6 n``), the updates of ``x``, ``r`` and ``d`` (``6 n``). Three or four
        passes over fixed-size chunks run on ``torch.get_num_threads()`` threads, each finishing
        with its dot partial; a Jacobi or identity preconditioner runs inside the update pass, a
        triangular or multigrid one keeps its own pass. A deflation adds per iteration
        ``4 n r_d + 2 r_d^2`` flops and ``2 V n r_d`` bytes for ``r_d`` deflation vectors. The
        loop never leaves the extension, so no launches or host syncs occur.

        Complexity: ``O(T (z + n))`` time plus the preconditioner, ``O(n)`` workspace.

        Roofline: ``W/Q`` is about ``(2 z + 12 n) / (z (V + w) + 11 V n)``, 0.1 to 0.15 flop per
        byte (memory-bound).

        Work-depth: ``W/D`` is parallel within an iteration (chunks) and the ``T`` iterations
        are the chain; a sequential preconditioner (natural-order Gauss-Seidel, triangular
        solve) dominates ``D_M``.

    Args:
        matrix: float64 CPU CSR system matrix with int32 or int64 indices.
        b: float64 right-hand side, shape ``(n,)``.
        x0: float64 initial guess, or ``None`` for zero.
        preconditioner: The preconditioner the loop applies.
        rhs_norm: ``||b||`` as the stopping test measures it.
        rtol: Relative tolerance of ``||r|| <= max(rtol * rhs_norm, atol)``.
        atol: Absolute tolerance of that test.
        maxiter: Iteration limit.
        x_exact: float64 exact solution, shape ``(n,)``, or ``None`` for no error history.
        deflation: ``(A Z, Z, factor)``, float64 with shapes ``(n, k)``, ``(n, k)`` and
            ``(k, k)`` (the lower Cholesky factor of ``E = Z^T A Z``), or ``None``. The loop
            then runs on ``P A``, ``P = I - A Z E^-1 Z^T``, and ``b`` and ``x0`` are the
            caller's ``P b`` and ``x_hat``.

    Returns:
        PcgRun: The final state and telemetry.

    Raises:
        ValueError: If the CSR is invalid, an operand has the wrong length or shape, or
            ``rtol`` or ``atol`` is negative or not finite.
    """
    run = _rust.pcg(
        _csr(matrix),
        _view(b),
        None if x0 is None else _view(x0),
        _pcg_preconditioner_arg(preconditioner),
        (rhs_norm, rtol, atol, maxiter),
        None if x_exact is None else _view(x_exact),
        None if deflation is None else _deflation_arg(deflation),
        torch.get_num_threads(),
    )
    return PcgRun(
        x=torch.from_numpy(run.x),
        r=torch.from_numpy(run.r),
        w=torch.from_numpy(run.w),
        d=torch.from_numpy(run.d),
        q=torch.from_numpy(run.q),
        residual_norms=torch.from_numpy(run.residual_norms),
        energy_decrements=torch.from_numpy(run.energy_decrements),
        error_norms=torch.from_numpy(run.error_norms),
        rw=run.rw,
        iterations=run.iterations,
        status=PcgStatus(run.status),
    )


PcgScratch = _rust.PcgScratch
"""The working blocks of ``pcg_block``: one per solver, reused across its solves."""


def pcg_block(
    matrix: torch.Tensor,
    b: torch.Tensor,
    preconditioner: PcgPreconditioner,
    iterations: int,
    scratch: PcgScratch,
) -> torch.Tensor:
    """Batched PCG on the columns of ``b``: exactly ``iterations`` steps from zero, whole.

    ``BatchedPCGSolver`` semantics: no stopping test, unguarded step lengths, so a column
    that breaks down turns non-finite in that column only. Each product and preconditioner
    apply reads its matrices once for the block, and column ``j`` is bitwise ``pcg`` on
    ``b[:, j]`` run for ``iterations`` steps without a stopping test. Runs on the
    extension's pool of ``torch.get_num_threads()`` threads, bitwise the same on any count.

    Cost:
        ``W = T (2 z k + 12 n k + W_M k)``, ``Q = T (z (V + w) + (n + 1) w + 11 V n k + Q_M)``,
        ``D = T (ceil(log2 m) + 3 (ceil(log2 n) + 1) + D_M + 4)``, ``L = 1``, ``S = 0``, for
        exactly ``T = iterations`` steps and ``k`` columns (no stopping test). The matrix and
        the preconditioner's matrices are read once per iteration for the whole block, so the
        block raises the intensity: ``W/Q`` tends to ``(2 z + 12 n) / (11 V n)`` as ``k`` grows.
        Per-column dots keep the chunk order of ``pcg``.

        Complexity: ``O(T (z + n) k)`` time plus the preconditioner, ``O(n k)`` workspace.

        Roofline: ``W/Q`` rises from about 0.12 flop per byte at ``k = 1`` toward
        ``(2 z + 12 n) k / (z (V + w) + 11 V n k)``, so it leaves the memory-bound regime as
        ``k`` grows.

        Work-depth: as ``pcg``; the ``k`` columns add parallelism within each pass.

    Args:
        matrix: float64 CPU CSR system matrix with int32 or int64 indices.
        b: float64 right-hand sides, shape ``(n, k)``.
        preconditioner: The preconditioner the loop applies.
        iterations: Exact number of iterations, ``>= 0``.
        scratch: Working blocks to reuse and refill; held for the call, so it is not
            shared between threads.

    Returns:
        torch.Tensor: The iterate after ``iterations`` steps, shape ``(n, k)``.

    Raises:
        ValueError: If the CSR is invalid, an operand has the wrong length or ``b`` is
            not finite.
        RuntimeError: If another call is using ``scratch``.
    """
    return torch.from_numpy(
        _rust.pcg_block(
            _csr(matrix),
            _view(b),
            _pcg_preconditioner_arg(preconditioner),
            iterations,
            scratch,
            torch.get_num_threads(),
        )
    )


def pcg_block_trace(
    matrix: torch.Tensor, b: torch.Tensor, preconditioner: PcgPreconditioner, iterations: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``pcg_block`` recording the residual and iterate block of every step.

    Cost:
        ``W = T (2 z k + 12 n k + W_M k)``, ``Q = T (z (V + w) + (n + 1) w + 13 V n k + Q_M)``,
        ``D = T (ceil(log2 m) + 3 (ceil(log2 n) + 1) + D_M + 4)``, ``L = 1``, ``S = 0``:
        ``pcg_block`` plus the residual and iterate blocks of every step written out
        (``2 V n k`` per iteration).

        Complexity: ``O(T (z + n) k)`` time plus the preconditioner, ``O(T n k)`` memory (the
        histories).

        Roofline: as ``pcg_block``, with the history writes adding to ``Q``.

        Work-depth: as ``pcg_block``.

    Args:
        matrix: float64 CPU CSR system matrix with int32 or int64 indices.
        b: float64 right-hand sides, shape ``(n, k)``.
        preconditioner: The preconditioner the loop applies.
        iterations: Exact number of iterations, ``>= 0``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Residuals and iterates, each of shape
            ``(iterations + 1, n, k)``; row 0 is ``b`` and zero.

    Raises:
        ValueError: If the CSR is invalid, an operand has the wrong length or ``b`` is
            not finite.
        MemoryError: If the histories cannot be allocated.
    """
    residuals, iterates = _rust.pcg_block_trace(
        _csr(matrix),
        _view(b),
        _pcg_preconditioner_arg(preconditioner),
        iterations,
        torch.get_num_threads(),
    )
    return torch.from_numpy(residuals), torch.from_numpy(iterates)


def damped_block(
    matrix: torch.Tensor,
    start: torch.Tensor,
    preconditioner: PcgPreconditioner,
    sweeps: int,
    qr_every: int,
) -> torch.Tensor:
    """Damped block subspace iteration ``E <- E - M (A E)`` with a thin QR between chunks, whole.

    Runs ``sweeps`` sweeps on ``start``, re-orthonormalising by a thin QR after every
    ``qr_every`` sweeps (the last chunk may be shorter) and once at the end. The product and
    the preconditioner apply are those of ``pcg_block``; the QR is faer's Householder QR, so
    the columns equal LAPACK's up to sign. Runs on the extension's pool of
    ``torch.get_num_threads()`` threads.

    Cost:
        ``W = T (2 z w + n w + W_M w) + ceil(T / qr_every) 4 n w^2``,
        ``Q = T (z (V + w) + 4 V n w + Q_M) + ceil(T / qr_every) 4 V n w``,
        ``D = T (ceil(log2 m) + 2 + D_M) + ceil(T / qr_every) 4 n w^2``, ``L = 1``,
        ``S = 0``, for ``T = sweeps`` sweeps, ``w`` columns, ``z = nnz(A)``, ``m`` the longest
        row and ``W_M``, ``Q_M``, ``D_M`` the cost of one preconditioner apply to one column.
        Per sweep: the product ``Y = A E`` (``2 z w``), the apply ``M Y`` and the update
        ``E -= M Y`` (``n w``); per QR the Householder factorisation and the explicit thin
        ``Q`` (about ``4 n w^2``). The sweeps read ``A`` and the preconditioner's matrices
        once per block, as ``pcg_block`` does.

        Complexity: ``O(T (z + n) w + (T / qr_every) n w^2)`` time plus the preconditioner,
        ``O(n w)`` workspace (three blocks, allocated once; each QR allocates inside faer).

        Roofline: the sweeps are as memory-bound as ``pcg_block`` and rise with ``w``; the
        QR is compute-bound for ``w`` of a few dozen.

        Work-depth: as ``pcg_block`` within a sweep, the ``T`` sweeps are the chain. Each QR
        runs sequentially (faer ``Par::Seq``, built without rayon), so its depth equals its
        work, about ``4 n w^2``, not ``w`` steps.

    Args:
        matrix: float64 CPU CSR system matrix with int32 or int64 indices.
        start: float64 C-contiguous start block, shape ``(n, w)``, ``w <= n``.
        preconditioner: The preconditioner ``M``.
        sweeps: Damping sweeps, ``>= 1``.
        qr_every: Sweeps between QR passes, ``>= 1``.

    Returns:
        torch.Tensor: The orthonormal ``(n, w)`` block.

    Raises:
        ValueError: If the CSR is invalid, ``w`` or a count is below 1, ``w > n``, or an
            operand has the wrong length.
    """
    return torch.from_numpy(
        _rust.damped_block(
            _csr(matrix),
            _view(start),
            _pcg_preconditioner_arg(preconditioner),
            sweeps,
            qr_every,
            torch.get_num_threads(),
        )
    )
