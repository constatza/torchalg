"""Snapshot generators for the POD and Ritz pipeline.

Both generators take a sequence of ``SmoothedOperator`` problems (a matrix with the
preconditioner set up on it) of one size and dtype, and pool what they produce over the
problems:

- ``damped_subspace_iteration``: a block of random vectors damped by ``E <- E - M (A E)``,
  re-orthonormalised by a thin QR, returned as a ``TrialSpan`` for a Ritz selection.
- ``pcg_error_snapshots``: the error ``z - x_k`` of a batched PCG solve of ``A x = A z`` for
  random ``z``, returned as ``Snapshots`` for ``fit_pod``.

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
    if not problems:
        raise ValueError("problems must be non-empty")
    first = problems[0].matrix
    for index, problem in enumerate(problems):
        if problem.matrix.shape != first.shape or problem.matrix.dtype != first.dtype:
            raise ValueError(
                f"problem {index} has shape {tuple(problem.matrix.shape)} and dtype "
                f"{problem.matrix.dtype}; expected {tuple(first.shape)} and {first.dtype}"
            )


def _gaussian(operator: SmoothedOperator, columns: int, seed: int) -> torch.Tensor:
    """Seeded ``(n, columns)`` Gaussian block in the matrix dtype and device."""
    matrix = operator.matrix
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
    block = _gaussian(operator, width, seed)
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
    _require_at_least_one("count", count)
    _require_at_least_one("steps", steps)
    reject_autograd(*(problem.matrix for problem in problems))
    # Guards run before inference_mode, which switches grad mode off.
    with torch.inference_mode():
        rows: list[torch.Tensor] = []
        for index, problem in enumerate(problems):
            z = _gaussian(problem, count, seed + index)
            x = BatchedPCGSolver(problem.preconditioner).solve(
                problem.matrix, problem.matrix @ z, iterations=steps
            )
            rows.append((z - x).T)
        pooled = torch.cat(rows, dim=0).contiguous()
    # Cloned outside inference_mode: the snapshots are an ordinary tensor, not an inference tensor.
    return Snapshots(pooled.clone())
