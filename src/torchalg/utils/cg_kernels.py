"""Shape-neutral CG kernels shared by the single-RHS and batched solvers.

Each kernel takes either one vector of shape ``(n,)`` or a block of ``k`` independent
column vectors of shape ``(n, k)``; the matching per-column scalars are then 0-d or
``(k,)``. ``torch.addcmul`` broadcasts a ``(k,)`` scalar over the last dimension of an
``(n, k)`` block, so column ``j`` is scaled by scalar ``j`` and the columns never mix:
batched CG (independent recurrences), not block CG (O'Leary 1980, one shared block
Krylov space with ``k x k`` coefficients).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def inner(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Per-column inner product ``(u, v)``.

    A vector keeps ``torch.dot`` so the single-RHS solver stays bitwise unchanged; a
    block reduces each column with ``torch.linalg.vecdot``, whose summation order can
    differ from ``torch.dot`` by rounding.

    Cost:
        ``W = 2 n k``, ``Q = 2 V n k + V k``, ``D = ceil(log2 n) + 1``, ``L = 1``, ``S = 0``,
        for ``k`` columns of length ``n`` (``k = 1`` for a vector) and ``V = 8`` bytes per
        ``float64``.

        Complexity: ``O(n k)`` time, ``O(k)`` memory.

        Roofline: ``W/Q`` is about 0.125 flop per byte (memory-bound).

        Work-depth: ``W/D = 2 n k / (ceil(log2 n) + 1)`` (parallel reduction per column).

    Args:
        u: Vector ``(n,)`` or block ``(n, k)``.
        v: Same shape as ``u``.

    Returns:
        0-d tensor for vectors, shape ``(k,)`` for blocks.
    """
    if u.ndim == 1:
        return torch.dot(u, v)
    return torch.linalg.vecdot(u, v, dim=0)


def two_term_direction(
    w: torch.Tensor, d_prev: torch.Tensor, rw: torch.Tensor, rw_prev: torch.Tensor | float
) -> torch.Tensor:
    """Fletcher-Reeves direction ``d = w + (rw / rw_prev) d_prev``, one fused ``addcmul``.

    Cost:
        ``W = 2 n k + k``, ``Q = 3 V n k + 2 V k``, ``D = 2``, ``L = 2`` (the ratio, the fused
        ``addcmul``), ``S = 0``, for ``k`` columns of length ``n`` and ``V = 8`` bytes per
        ``float64``.

        Complexity: ``O(n k)`` time, ``O(n k)`` memory (the new direction).

        Roofline: ``W/Q`` is about 0.08 flop per byte (memory-bound).

        Work-depth: ``W/D = (2 n k + k) / 2`` (fully parallel: elementwise).

    Args:
        w: Preconditioned residual, vector or block.
        d_prev: Previous direction, same shape as ``w``.
        rw: ``(r_k, w_k)`` per column.
        rw_prev: ``(r_{k-1}, w_{k-1})`` per column.

    Returns:
        The new direction, same shape as ``w``.
    """
    return torch.addcmul(w, rw / rw_prev, d_prev)


@dataclass(frozen=True, slots=True)
class CGUpdate:
    """Step length and the updated iterate and residual of one CG step."""

    alpha: torch.Tensor
    u: torch.Tensor
    r: torch.Tensor


def cg_update(
    u: torch.Tensor,
    r: torch.Tensor,
    d: torch.Tensor,
    q: torch.Tensor,
    rw: torch.Tensor,
    curvature: torch.Tensor,
) -> CGUpdate:
    """``alpha = rw / curvature``, ``u + alpha d``, ``r - alpha q`` (two fused ``addcmul``).

    ``alpha`` is computed unconditionally, as in the published algorithm: a zero
    curvature surfaces as a non-finite column, not as an error.

    Cost:
        ``W = 4 n k + k``, ``Q = 6 V n k + 3 V k``, ``D = 2``, ``L = 3`` (the step length and
        two fused ``addcmul``), ``S = 0``, for ``k`` columns of length ``n`` and ``V = 8``
        bytes per ``float64``.

        Complexity: ``O(n k)`` time, ``O(n k)`` memory (the new iterate and residual).

        Roofline: ``W/Q`` is about 0.08 flop per byte (memory-bound).

        Work-depth: ``W/D = (4 n k + k) / 2`` (fully parallel: elementwise).

    Args:
        u: Iterate, vector or block.
        r: Residual, same shape as ``u``.
        d: Search direction, same shape as ``u``.
        q: ``A d``, same shape as ``u``.
        rw: ``(r, w)`` per column.
        curvature: ``(d, q)`` per column.

    Returns:
        The step length per column and the updated iterate and residual.
    """
    alpha = rw / curvature
    return CGUpdate(
        alpha=alpha,
        u=torch.addcmul(u, alpha, d),
        r=torch.addcmul(r, alpha, q, value=-1),
    )
