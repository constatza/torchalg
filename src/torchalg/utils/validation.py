"""Solution and system validation utilities for iterative solvers.

Ported from ``neuralls.domain.solver.utils.validation``
with ``numpy`` operations translated to ``torch``
equivalents. ``record_breakdown_event`` is not ported as-is: its only job in
the reference is constructing and appending an ``EventLog``/``EventType``
entry, a system this migration deliberately drops (replaced by a ``TerminationDiagnostics``
frozen dataclass landing in Stage 2, wired up in Stage 9). The one piece of
real, reusable logic inside it — classifying *why* a solution broke down
(NaN vs. Inf) into a reason string — is kept below as
``describe_breakdown_reason``, with the ``EventLog`` side effect dropped
entirely rather than stubbed against a type that doesn't exist yet.

Design:
    - Pure functions (no state).
    - Reusable across solver types.
"""

from __future__ import annotations

import math

import numpy as np
import torch

_NUMPY_SCANNED = frozenset({torch.float32, torch.float64})


def _all_finite(values: torch.Tensor) -> bool:
    """Return whether every entry of ``values`` is finite, in one read-only pass.

    ``torch.isfinite(values).all()`` allocates an ``n^2`` boolean mask and then
    reads it again (about 4x the memory traffic of the matrix itself). The
    infinity norm ``max |v_i|`` is a single fused reduction without any
    temporary and propagates ``nan``, so it is finite exactly when no entry
    is ``nan`` or ``+-inf``. Integer and boolean tensors cannot hold either,
    so they pass without a scan.

    A CPU ``float32``/``float64`` tensor is scanned as ``max`` and ``min`` on
    its numpy view instead. ATen splits any reduction over 32 768 or more entries
    across the OpenMP pool, whose threads then spin for milliseconds and compete
    with the extension's rayon workers for the same cores, which doubled a 4 ms
    native PCG solve at 49 600 stored entries on 4 cores. The numpy scan is single
    threaded and 4x faster at that size, equal at 16.8 M entries.
    """
    if values.numel() == 0 or not (values.is_floating_point() or values.is_complex()):
        return True
    if values.device.type == "cpu" and values.dtype in _NUMPY_SCANNED:
        view = values.detach().numpy()
        return bool(np.isfinite(view.max()) and np.isfinite(view.min()))
    return bool(torch.isfinite(torch.linalg.vector_norm(values.detach(), ord=math.inf)))


def validate_matrix(A: torch.Tensor) -> None:
    """Validate system matrix is square, 2-D, and finite.

    The finiteness check inspects every stored entry, so a ``nan``/``inf``
    anywhere in ``A`` raises here rather than surfacing as a ``nan`` residual
    later. That scan is inherently ``O(n^2)`` memory reads for a dense matrix
    (the matvec reads the same data every iteration), so it is done as one
    fused infinity-norm reduction without temporaries; shape checks stay
    ``O(1)``. Skipping the scan would make a poisoned matrix undetectable
    until breakdown, so it is deliberately kept.

    Args:
        A (torch.Tensor): Input matrix.

    Raises:
        ValueError: If matrix is not 2-D, not square, or contains
            non-finite values.
    """
    if A.ndim != 2:
        raise ValueError(f"Matrix must be 2D, got {A.ndim}D")
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"Matrix must be square, got shape {tuple(A.shape)}")
    # Regression: PCG rejected CSR inputs before its first iteration because
    # PyTorch has no ``torch.isfinite`` CSR overload. Implicit sparse entries
    # are mathematically zero (and finite), so validate just stored values.
    values = A if A.layout == torch.strided else A.values()
    if not _all_finite(values):
        raise ValueError("Matrix contains non-finite values")


def validate_rhs_vector(b: torch.Tensor | None, A: torch.Tensor | None = None) -> None:
    """Validate RHS vector dimensions and finiteness.

    Args:
        b (torch.Tensor | None): RHS vector.
        A (torch.Tensor | None): Optional system matrix for size checking.

    Raises:
        ValueError: If RHS is invalid.
    """
    if b is None:
        return
    if b.ndim > 2:
        raise ValueError(f"RHS must be 1D or 2D, got {b.ndim}D")
    if b.ndim == 2 and b.shape[1] != 1:
        raise ValueError(f"RHS must be a column vector, got shape {tuple(b.shape)}")
    if not torch.isfinite(b).all():
        raise ValueError("RHS contains non-finite values")
    if A is not None and len(b.flatten()) != A.shape[0]:
        raise ValueError(f"RHS length {len(b.flatten())} doesn't match matrix size {A.shape[0]}")


def validate_ax_equals_b(matrix: torch.Tensor, rhs: torch.Tensor, lhs: torch.Tensor) -> None:
    """Verify ``matrix @ lhs`` and ``rhs`` are consistent up to a positive scalar.

    Scale-agnostic (doesn't assume any particular multiplier baked into rhs):
    checks the two vectors are parallel via cosine similarity. Intended as a
    direct runtime proof that a loaded/normalized linear system is internally
    consistent whenever a known true solution (``lhs``) is available — a
    structural safety net against double-normalization or mismatched-scale
    bugs, not just careful-by-construction code.

    Args:
        matrix (torch.Tensor): System matrix A.
        rhs (torch.Tensor): Right-hand side vector b.
        lhs (torch.Tensor): Known true solution x.

    Raises:
        ValueError: If the Ax=b invariant is violated beyond floating
            tolerance.
    """
    predicted = matrix @ lhs
    predicted_norm = float(torch.linalg.norm(predicted))
    rhs_norm = float(torch.linalg.norm(rhs))
    if predicted_norm == 0.0 or rhs_norm == 0.0:
        return
    cosine = float(torch.dot(predicted, rhs) / (predicted_norm * rhs_norm))
    if cosine < 1.0 - 1e-6:
        raise ValueError(
            "Ax=b invariant violated: cosine similarity between (matrix @ lhs) "
            f"and rhs is {cosine:.10f} (expected ~1.0). This indicates a "
            "double-normalization or mismatched-scale bug in the linear system."
        )


def check_solution_validity(solution: torch.Tensor) -> bool:
    """Check if solution contains only finite values.

    Args:
        solution (torch.Tensor): Solution vector to validate.

    Returns:
        bool: ``True`` if solution is valid (all finite), ``False``
            otherwise.

    Example:
        >>> import torch
        >>> check_solution_validity(torch.tensor([1.0, 2.0, 3.0]))
        True
        >>> check_solution_validity(torch.tensor([1.0, float("nan"), 3.0]))
        False
        >>> check_solution_validity(torch.tensor([1.0, float("inf"), 3.0]))
        False
    """
    return bool(torch.isfinite(solution).all())


def describe_breakdown_reason(solution: torch.Tensor) -> str:
    """Classify why ``solution`` contains non-finite values.

    Pure extraction of the breakdown-classification logic from the
    reference's ``record_breakdown_event``, with its ``EventLog`` side effect
    dropped (see module docstring). Not wired to anything yet: Stage 9
    attaches this reason to
    ``models.diagnostics.TerminationDiagnostics.breakdown_reason`` when the
    solver loop that detects breakdown is ported.

    Args:
        solution (torch.Tensor): Solution vector suspected of breakdown.

    Returns:
        str: Comma-separated reason describing the non-finite values found,
            e.g. ``"nan_in_solution, inf_in_solution"``. Empty string if
            ``solution`` is actually finite everywhere.

    Example:
        >>> import torch
        >>> describe_breakdown_reason(torch.tensor([1.0, float("nan"), 3.0]))
        'nan_in_solution'
    """
    has_nan = bool(torch.isnan(solution).any())
    has_inf = bool(torch.isinf(solution).any())

    reason_parts = []
    if has_nan:
        reason_parts.append("nan_in_solution")
    if has_inf:
        reason_parts.append("inf_in_solution")

    return ", ".join(reason_parts)


SYMMETRY_TOLERANCE_EPS = 16.0
"""Largest asymmetry, in units of ``eps * scale``, still treated as symmetric.

A product such as ``Z^T A Z`` is symmetric only up to summation-order rounding, so the bound is
relative to a scale of the matrix (by default its own largest entry): multiplying ``A`` by any
factor leaves the verdict unchanged.
"""


def projection_rounding_scale(matrix: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Scale of the rounding in ``Z^T (A Z)``: ``||A||_inf * max_j ||z_j||_2^2``.

    Each entry ``z_i^T (A z_j)`` carries rounding proportional to ``|z_i|^T |A| |z_j|``, which
    is at most ``|| |A| ||_2 ||z_i|| ||z_j||`` and, for a symmetric ``A``, at most this scale.
    The projection's own largest entry is no such bound: when ``Z`` holds the lowest modes,
    ``Z^T A Z`` holds only the smallest eigenvalues while ``A z_j`` still rounds at ``||A||``.

    Cost:
        ``z = nnz(A)`` (``n^2`` dense), ``k`` basis columns: ``W = z + 2nk`` (absolute row sums
        and the column norms), ``Q = O(V (z + nk))``, ``D = O(log n)``, ``L = O(1)``,
        ``S = 0`` (the scale stays on the device). Memory: the dense row sums are a reduction
        with no ``|A|`` copy; a CSR matrix copies its ``nnz`` values once for ``|A|``.

    Args:
        matrix (torch.Tensor): ``A``, strided or sparse CSR, shape ``(n, n)``.
        basis (torch.Tensor): ``Z``, shape ``(n, k)``.

    Returns:
        torch.Tensor: The scale, a 0-dim tensor on ``basis``'s device.
    """
    if matrix.layout == torch.sparse_csr:
        ones = torch.ones(matrix.shape[1], dtype=matrix.dtype, device=matrix.device)
        row_sums = matrix.abs() @ ones
    else:
        row_sums = torch.linalg.vector_norm(matrix, ord=1, dim=1)
    return row_sums.amax() * torch.linalg.vector_norm(basis, dim=0).amax().square()


def is_symmetric_within_rounding(matrix: torch.Tensor, scale: torch.Tensor | None = None) -> bool:
    """Whether ``matrix`` equals its transpose to rounding, relative to ``scale``.

    Cost:
        ``W = O(n^2)`` for the transpose difference and its maximum; ``S = 1`` host read.

    Args:
        matrix (torch.Tensor): Square matrix.
        scale (torch.Tensor | None): Magnitude its rounding is relative to; ``None`` uses
            ``max|matrix|``. A projection ``Z^T A Z`` passes ``projection_rounding_scale``.

    Returns:
        bool: True when ``max|A - A^T| <= SYMMETRY_TOLERANCE_EPS * eps * scale``. A non-finite
        entry makes the comparison False.
    """
    eps = torch.finfo(matrix.dtype).eps
    asymmetry = (matrix - matrix.mT).abs().amax()
    reference = matrix.abs().amax() if scale is None else scale
    return bool(asymmetry <= SYMMETRY_TOLERANCE_EPS * eps * reference)
