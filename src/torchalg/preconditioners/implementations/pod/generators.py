"""Snapshot generators for the POD and Ritz pipeline.

The generators take a sequence of problems of one size and dtype and pool what they produce
over the problems. A problem is a ``SmoothedOperator`` (a matrix with the preconditioner set
up on it), or the matrix alone for the generator that uses no preconditioner:

- ``damped_subspace_iteration``: a block of random vectors damped by ``E <- E - M (A E)``,
  re-orthonormalised by a thin QR, returned as a ``TrialSpan`` for a Ritz selection.
- ``pcg_error_snapshots``: the error ``z - x_k`` of a batched PCG solve of ``A x = A z`` for
  random ``z``, returned as ``Snapshots`` for ``fit_pod``.
- ``cg_error_snapshots``: the same error under plain CG, which is the CG iterate on
  ``A y = 0`` started at ``y_0 = z``; it reads the matrix only.

``SnapshotSource`` is the closed set of these three as parameter records
(``DampedSubspace``, ``PreconditionedCGErrors``, ``PlainCGErrors``) and ``trial_span`` draws
one problem's trial span from any of them, so a fit names its source instead of hard-wiring
one.

Problem ``i`` draws its Gaussian block from ``torch.Generator().manual_seed(seed + i)`` on the
CPU, then moves it to the matrix device, so one seed reproduces the same vectors on any device.

The damped iteration runs in the native extension (``native.damped_block``: the block CSR
product, the preconditioner's native apply and faer's thin QR) whenever ``BatchedPCGSolver``
would run its native loop (a float64 CPU CSR matrix, a preconditioner that exports one); a
preconditioner without a native export raises ``NativeLoopUnavailable`` instead of dropping
to the torch loop, which runs only for operators off that contract (dense, non-CPU, float32).
The two loops agree to rounding on the span (the QR columns differ in sign). The caveat is a
rank-deficient ``E`` (for example ``M ~ A^-1`` annihilates the damped columns): Householder
QR then returns an arbitrary orthonormal completion of the lost directions, which faer and
LAPACK need not choose alike, so the paths can differ; the SVD floor cannot see it because
the blocks are orthonormal either way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import assert_never

import torch

from torchalg._native_pcg import batched_pcg_plan
from torchalg.batched_cg import BatchedPCGSolver
from torchalg.models.execution import DesignatedReason, LoopPolicy, resolve_attempt
from torchalg.preconditioners.base import Preconditioner
from torchalg.utils import native
from torchalg.utils.grad_mode import reject_autograd
from torchalg.utils.pod_basis import RouteFloor, TrialRoute, span_of
from torchalg.utils.spans import Snapshots, TrialSpan

_MINIMUM_COUNT = 1
"""Smallest width, sweep count, QR period, vector count or step count."""


@dataclass(frozen=True, slots=True, eq=False)
class SmoothedOperator:
    """A square matrix and the preconditioner ``M`` that was set up on it.

    The invariant "``M`` was set up on this matrix" is not checkable cheaply (a preconditioner
    keeps no reference to its matrix); only readiness is verified, so passing a ``M`` set up on
    another matrix of the same size is the caller's error.

    Attributes:
        matrix: Square strided or CSR matrix ``A``.
        preconditioner: ``M``, ready, whose ``apply`` accepts an ``(n, k)`` block.

    Raises:
        ValueError: If ``matrix`` is not square 2-D or ``preconditioner`` is not ready.
    """

    matrix: torch.Tensor
    preconditioner: Preconditioner

    def __post_init__(self) -> None:
        """Validate the shape and the readiness once."""
        if self.matrix.ndim != 2 or self.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError(f"matrix must be square, got shape {tuple(self.matrix.shape)}")
        if not self.preconditioner.is_ready:
            raise ValueError("preconditioner must be set up before it is paired with a matrix")


def _require_at_least_one(name: str, value: int) -> None:
    if value < _MINIMUM_COUNT:
        raise ValueError(f"{name} must be >= {_MINIMUM_COUNT}, got {value}")


def _require_compatible(problems: Sequence[SmoothedOperator]) -> None:
    """Refuse an empty sequence or problems that differ in size or dtype."""
    _require_same_size([problem.matrix for problem in problems])


def _require_same_size(matrices: Sequence[torch.Tensor]) -> None:
    """Refuse an empty sequence, a non-square matrix or matrices that differ in size or dtype."""
    if not matrices:
        raise ValueError("problems must be non-empty")
    first = matrices[0]
    if first.ndim != 2 or first.shape[0] != first.shape[1]:
        raise ValueError(f"matrix must be square, got shape {tuple(first.shape)}")
    for index, matrix in enumerate(matrices):
        if matrix.shape != first.shape or matrix.dtype != first.dtype:
            raise ValueError(
                f"problem {index} has shape {tuple(matrix.shape)} and dtype "
                f"{matrix.dtype}; expected {tuple(first.shape)} and {first.dtype}"
            )


def _gaussian(matrix: torch.Tensor, columns: int, seed: int) -> torch.Tensor:
    """Seeded ``(n, columns)`` Gaussian block in the matrix dtype and device."""
    generator = torch.Generator().manual_seed(seed)
    block = torch.randn(matrix.shape[0], columns, dtype=matrix.dtype, generator=generator)
    return block.to(matrix.device)


def _torch_damped_block(
    operator: SmoothedOperator, block: torch.Tensor, sweeps: int, qr_every: int
) -> torch.Tensor:
    """The torch damped loop from ``block``.

    It is the oracle of the native loop and the path of every operator off the native
    contract (dense, non-CPU, float32).
    """
    matrix, preconditioner = operator.matrix, operator.preconditioner
    done = 0
    while done < sweeps:
        chunk = min(qr_every, sweeps - done)
        for _ in range(chunk):
            block = block - preconditioner.apply(matrix @ block)
        done += chunk
        block, _ = torch.linalg.qr(block)
    return block


def _damped_block(
    operator: SmoothedOperator, width: int, sweeps: int, qr_every: int, seed: int
) -> torch.Tensor:
    """One problem's damped, orthonormal ``(n, width)`` block.

    Raises:
        NativeLoopUnavailable: The operator is on the native contract but its preconditioner
            has no native export (or its indices do not fit 32 bits).
    """
    block = _gaussian(operator.matrix, width, seed)
    # The batched-PCG plan and registry decide native for this different kernel. That is safe
    # because ``parse_contract`` accepts CPU tensors only, and a CPU float64 CSR matrix with an
    # exportable preconditioner is exactly what the native damped loop needs too.
    plan = resolve_attempt(
        LoopPolicy.AUTO,
        batched_pcg_plan(matrix=operator.matrix, b=block, preconditioner=operator.preconditioner),
    )
    if isinstance(plan, DesignatedReason):
        return _torch_damped_block(operator, block, sweeps, qr_every)
    return native.damped_block(plan.matrix, block, plan.preconditioner, sweeps, qr_every)


def damped_subspace_iteration(
    problems: Sequence[SmoothedOperator], width: int, sweeps: int, qr_every: int, seed: int
) -> TrialSpan:
    """Trial span of damped random blocks: ``E <- E - M (A E)`` for ``sweeps`` sweeps.

    Per problem a seeded ``(n, width)`` Gaussian ``E`` is damped, with a thin QR after every
    ``qr_every`` sweeps and once at the end. The blocks are pooled column-wise and reduced by
    the SVD route at the route's own floor. Problem ``i`` uses seed ``seed + i``. A float64
    CPU CSR problem runs natively (see the module docstring), so ``width`` must not exceed its
    size there; ``width > n`` raises on every path. If ``E`` becomes rank-deficient (for
    example ``M ~ A^-1``), Householder QR returns an arbitrary orthonormal completion on both
    paths and they can differ; the SVD floor cannot see it because the blocks are orthonormal.

    Args:
        problems: Non-empty problems of one size and dtype.
        width: Columns per problem, ``>= 1``.
        sweeps: Damping sweeps, ``>= 1``.
        qr_every: Sweeps between QR passes, ``>= 1``; it only affects rounding.
        seed: Base seed.

    Returns:
        TrialSpan: Basis of shape ``(n, width * len(problems))`` before the floor cut.

    Raises:
        AutogradUnsupported: Grad mode is on and a problem matrix requires grad.
        ValueError: If ``problems`` is empty or mixed in size or dtype, an integer is ``< 1`` or
            ``width`` exceeds the matrix size.
        NativeLoopUnavailable: A CSR problem's preconditioner has no native export.
    """
    _require_compatible(problems)
    _require_at_least_one("width", width)
    _require_at_least_one("sweeps", sweeps)
    _require_at_least_one("qr_every", qr_every)
    size = problems[0].matrix.shape[0]
    if width > size:
        raise ValueError(f"width must be <= the matrix size {size}, got {width}")
    reject_autograd(*(problem.matrix for problem in problems))
    # Guards run before inference_mode, which switches grad mode off.
    with torch.inference_mode():
        blocks = [
            _damped_block(problem, width, sweeps, qr_every, seed + index)
            for index, problem in enumerate(problems)
        ]
        pooled = torch.cat(blocks, dim=1)
    # Outside inference_mode, so the returned span is an ordinary tensor that accepts in-place writes and autograd.
    return span_of(Snapshots(pooled.T.contiguous().clone()), TrialRoute.SVD, RouteFloor())


def _cg_errors(
    matrices: Sequence[torch.Tensor],
    solvers: Sequence[BatchedPCGSolver],
    count: int,
    steps: int,
    seed: int,
) -> Snapshots:
    """Errors ``z - x_steps`` of each matrix under its solver, ``count`` rows per matrix."""
    _require_at_least_one("count", count)
    _require_at_least_one("steps", steps)
    reject_autograd(*matrices)
    # Guards run before inference_mode, which switches grad mode off.
    with torch.inference_mode():
        rows: list[torch.Tensor] = []
        for index, (matrix, solver) in enumerate(zip(matrices, solvers, strict=True)):
            z = _gaussian(matrix, count, seed + index)
            x = solver.solve(matrix, matrix @ z, iterations=steps)
            rows.append((z - x).T)
        pooled = torch.cat(rows, dim=0).contiguous()
    # Cloned outside inference_mode: the snapshots are an ordinary tensor, not an inference tensor.
    return Snapshots(pooled.clone())


def pcg_error_snapshots(
    problems: Sequence[SmoothedOperator], count: int, steps: int, seed: int
) -> Snapshots:
    """Errors ``z - x_steps`` of batched PCG solves of ``A x = A z`` for seeded Gaussian ``z``.

    The solve uses the default ``LoopPolicy.AUTO`` of ``BatchedPCGSolver``; a refusal of the
    native loop propagates. Rows are pooled over the problems, ``count`` per problem; problem
    ``i`` uses seed ``seed + i``.

    Args:
        problems: Non-empty problems of one size and dtype.
        count: Random vectors ``z`` per problem, ``>= 1``.
        steps: PCG iterations, ``>= 1``.
        seed: Base seed.

    Returns:
        Snapshots: Shape ``(count * len(problems), n)``.

    Raises:
        AutogradUnsupported: Grad mode is on and a problem matrix requires grad.
        ValueError: If ``problems`` is empty or mixed in size or dtype, or an integer is ``< 1``.
    """
    _require_compatible(problems)
    return _cg_errors(
        [problem.matrix for problem in problems],
        [BatchedPCGSolver(problem.preconditioner) for problem in problems],
        count,
        steps,
        seed,
    )


def cg_error_snapshots(
    matrices: Sequence[torch.Tensor], count: int, steps: int, seed: int
) -> Snapshots:
    """Errors ``z - x_steps`` of batched plain CG solves of ``A x = A z`` for seeded Gaussian ``z``.

    CG from ``x_0 = 0`` on ``A x = A z`` has the error ``z - x_k``, and that error is the
    iterate ``y_k`` of CG on the homogeneous system ``A y = 0`` started at ``y_0 = z``: both
    recurrences share the residual ``A (z - x_k) = -A y_k`` and so every step length. A row is
    therefore what ``steps`` CG iterations leave of a Gaussian start, computed from the matrix
    alone. Rows are pooled over the matrices, ``count`` per matrix; matrix ``i`` uses seed
    ``seed + i``.

    Args:
        matrices: Non-empty square matrices of one size and dtype, symmetric positive definite.
        count: Random vectors ``z`` per matrix, ``>= 1``.
        steps: CG iterations, ``>= 1``.
        seed: Base seed.

    Returns:
        Snapshots: Shape ``(count * len(matrices), n)``.

    Raises:
        AutogradUnsupported: Grad mode is on and a matrix requires grad.
        ValueError: If ``matrices`` is empty, not square or mixed in size or dtype, or an
            integer is ``< 1``.
    """
    _require_same_size(matrices)
    return _cg_errors(matrices, [BatchedPCGSolver() for _ in matrices], count, steps, seed)


@dataclass(frozen=True, slots=True)
class PlainCGErrors:
    """Trial span of plain CG errors: what ``steps`` CG iterations leave of Gaussian starts.

    The source reads the matrix only (``cg_error_snapshots``).

    Attributes:
        steps: CG iterations of each snapshot, ``>= 1``.
        snapshots_per_member: Error vectors drawn per problem, ``>= 1``; the trial dimension.

    Raises:
        ValueError: If an integer is ``< 1``.
    """

    steps: int
    snapshots_per_member: int

    def __post_init__(self) -> None:
        """Validate the counts once."""
        _require_at_least_one("steps", self.steps)
        _require_at_least_one("snapshots_per_member", self.snapshots_per_member)


@dataclass(frozen=True, slots=True)
class PreconditionedCGErrors:
    """Trial span of PCG errors under the problem's preconditioner (``pcg_error_snapshots``).

    Attributes:
        steps: PCG iterations of each snapshot, ``>= 1``.
        snapshots_per_member: Error vectors drawn per problem, ``>= 1``; the trial dimension.

    Raises:
        ValueError: If an integer is ``< 1``.
    """

    steps: int
    snapshots_per_member: int

    def __post_init__(self) -> None:
        """Validate the counts once."""
        _require_at_least_one("steps", self.steps)
        _require_at_least_one("snapshots_per_member", self.snapshots_per_member)


@dataclass(frozen=True, slots=True)
class DampedSubspace:
    """Trial span of a Gaussian block damped by the problem's preconditioner.

    ``E <- E - M (A E)`` for ``sweeps`` sweeps (``damped_subspace_iteration``).

    Attributes:
        width: Columns of the block, ``>= 1`` and at most the matrix size; the trial dimension.
        sweeps: Damping sweeps, ``>= 1``.
        qr_every: Sweeps between two QR passes, ``>= 1``; it only affects rounding.

    Raises:
        ValueError: If an integer is ``< 1``.
    """

    width: int
    sweeps: int
    qr_every: int

    def __post_init__(self) -> None:
        """Validate the counts once."""
        _require_at_least_one("width", self.width)
        _require_at_least_one("sweeps", self.sweeps)
        _require_at_least_one("qr_every", self.qr_every)


type SnapshotSource = PlainCGErrors | PreconditionedCGErrors | DampedSubspace
"""Where one problem's trial span comes from: a closed set, handled exhaustively."""


def trial_span(operator: SmoothedOperator, source: SnapshotSource, seed: int) -> TrialSpan:
    """One problem's trial span from ``source``, reduced by the SVD route at its own floor.

    Args:
        operator: The problem. ``PlainCGErrors`` reads its matrix only.
        source: The snapshot source and its parameters.
        seed: Seed of the Gaussian draw.

    Returns:
        TrialSpan: Orthonormal basis of at most the source's trial dimension.

    Raises:
        AutogradUnsupported: Grad mode is on and the matrix requires grad.
        ValueError: If a ``DampedSubspace`` is wider than the matrix.
        NativeLoopUnavailable: A CSR problem's preconditioner has no native export and the
            source applies it.
    """
    match source:
        case PlainCGErrors(steps=steps, snapshots_per_member=count):
            snapshots = cg_error_snapshots([operator.matrix], count, steps, seed)
        case PreconditionedCGErrors(steps=steps, snapshots_per_member=count):
            snapshots = pcg_error_snapshots([operator], count, steps, seed)
        case DampedSubspace(width=width, sweeps=sweeps, qr_every=qr_every):
            return damped_subspace_iteration([operator], width, sweeps, qr_every, seed)
        case _:
            assert_never(source)
    return span_of(snapshots, TrialRoute.SVD, RouteFloor())
