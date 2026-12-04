"""Private reusable state for sparse pairs of triangular solves.

Shared by ``icholesky.py``, ``ic0.py`` and ``ilu.py``: each preconditioner holds one
``Prepared`` (its sparse CSR factor and the substitution pair for it) and solves with
that pair - the only difference between them is how the factor is obtained (externally
supplied, ``sparse_ic0`` or ``sparse_ilu0``). Mirrors the dense sibling's
``preconditioners.implementations._triangular.cholesky_factor_solve`` - same
shared-helper precedent. Factor transposition and the preparation of both
substitutions (``prepare_triangular_solve``) happen during preconditioner setup;
repeated application performs only the two numerical triangular solves.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Self

import torch
from torch import nn

from torchalg.models.execution import RefusalReason
from torchalg.preconditioners.base import PreconditionerNotReadyError
from torchalg.sparse.kernels.triangular import (
    LibraryTriangularSolve,
    TriangularSolver,
    prepare_triangular_solve,
)
from torchalg.sparse.preconditioners._ic0_pattern import IC0Pattern
from torchalg.sparse.preconditioners._ilu0_pattern import ILU0Pattern
from torchalg.utils import native


class PreparedTriangularPair(nn.Module):
    """Setup-owned prepared forward and backward solves for a triangular pair.

    Each half comes from ``prepare_triangular_solve``, which picks the implementation
    registered for the factors' device type (``TRIANGULAR_SOLVER_BY_DEVICE``). The
    factors are kept as the canonical state; when ``.to()`` moves the pair to another
    device type, both halves are re-resolved for the new device instead of carrying the
    old device's implementation along (the CPU library solve faults on ROCm). ``apply``
    never branches on the device.

    Cost:
        Setup:
            ``z_T = nnz(lower) + nnz(upper)``, ``w`` the index width, ``V = 8`` bytes per
            ``float64``: ``W = 0``, ``Q = O(z_T (V + w))`` (each ``prepare_triangular_solve``
            extracts its triangle and tests its pivots), ``D = O(log z_T)``, ``L = O(1)`` (a
            constant per direction) and ``S = 10`` (per direction one zero-pivot read, and three
            boolean-mask selects and one bincount sizing the triangle extraction).

            Complexity: O(z_T) time, O(z_T) memory (the two triangles).

            Roofline: integer-bound (W = 0, I = O(z_T)); not a flop roofline.

            Work-depth: I/D = z_T / log2 z_T, parallel; the host reads set the latency.
        Apply, per call with ``k`` columns:
            ``lv_f`` and ``lv_b`` the dependency levels of ``lower`` and ``upper``: ``W = 2 z_T k``
            (two solves, ``2 nnz(T) k`` each), ``Q = z_T (V + w) + 2 (n + 1) w + 4Vnk``, ``D = lv_f
            + lv_b`` (one recurrence per solve, Anderson and Saad 1989), ``L = 2`` through the
            vendor solve (``O(lv)`` per solve when level-scheduled) and ``S = 0``.

            Complexity: O(z_T k) time, O(n k) memory (the intermediate ``y``).

            Roofline: W/Q is about 0.11 flop per byte at ``k = 1``, ``w = 4`` and ``z_T = 3n``
            (5-point stencil), approaching ``2 / (V + w) = 0.17`` as ``z_T / n`` grows
            (memory-bound).

            Work-depth: W/D = 2 z_T k / (lv_f + lv_b), level-limited: depth, not flops,
            limits parallel speed-up.

    Args:
        lower: Explicit sparse CSR lower factor.
        upper: Explicit sparse CSR upper factor.
    """

    def __init__(self, lower: torch.Tensor, upper: torch.Tensor) -> None:
        """Prepare both substitutions for a fixed lower/upper factor pair."""
        super().__init__()
        self.lower: torch.Tensor
        self.upper: torch.Tensor
        self.register_buffer("lower", lower, persistent=False)
        self.register_buffer("upper", upper, persistent=False)
        self._resolve_solvers()

    def _resolve_solvers(self) -> None:
        self.forward_solve: TriangularSolver = prepare_triangular_solve(self.lower, "forward")
        self.backward_solve: TriangularSolver = prepare_triangular_solve(self.upper, "backward")

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        device_type = self.lower.device.type
        super()._apply(fn, recurse)
        if self.lower.device.type != device_type:
            self._resolve_solvers()
        return self

    def solve(self, residual: torch.Tensor) -> torch.Tensor:
        """Apply the cached lower/upper triangular solve pair.

        Args:
            residual: Vector or matrix right-hand side.

        Returns:
            Preconditioned residual with the same shape as ``residual``.
        """
        return self.backward_solve.solve(self.forward_solve.solve(residual))

    def native_pcg_preconditioner(self) -> native.PcgTriangularPair | RefusalReason:
        """Both substitutions' extension copies, when both halves hold one.

        Returns:
            native.PcgTriangularPair | RefusalReason: The pair the native PCG loop applies
                as ``solve`` does, or ``NO_EXPORT`` when either half runs another implementation.
        """
        forward, backward = self.forward_solve, self.backward_solve
        if not (
            isinstance(forward, LibraryTriangularSolve)
            and isinstance(backward, LibraryTriangularSolve)
        ):
            return RefusalReason.NO_EXPORT
        forward_copy, backward_copy = forward.export_copy(), backward.export_copy()
        if forward_copy is None or backward_copy is None:
            return RefusalReason.NO_EXPORT
        return native.PcgTriangularPair(forward_copy, backward_copy)


class Prepared(nn.Module):
    """The state ``setup`` builds: the operator and the substitution pair applying it.

    One object, so the operator and its solves are assigned, moved and dropped
    together; a preconditioner holds ``Prepared | None`` and is ready exactly when it
    holds one. ``operator`` is the persistent buffer (state-dict key
    ``_prepared.operator``); the solve pair's triangles are derived, non-persistent.

    Args:
        operator: The factor the preconditioner exposes (``L`` for IC(0) and
            ICholesky, the combined ``L``/``U`` factor for ILU(0)).
        solves: The prepared substitution pair for ``operator``.
    """

    def __init__(self, operator: torch.Tensor, solves: PreparedTriangularPair) -> None:
        """Hold ``operator`` as a buffer beside its prepared ``solves``."""
        super().__init__()
        self.operator: torch.Tensor
        self.register_buffer("operator", operator)
        self.solves = solves


class PreparedTriangularMixin:
    """Readiness, ``apply``'s solve pair and the native PCG export of a ``Prepared`` holder.

    Shared by the sparse IC(0), ILU(0) and ICholesky preconditioners, which differ only
    in how ``setup`` builds the ``Prepared`` it assigns to ``_prepared``.
    """

    _prepared: Prepared | None

    @property
    def is_ready(self) -> bool:
        """Whether ``setup`` has stored its ``Prepared`` state.

        Returns:
            bool: ``True`` once ``setup()`` has replaced the ``None`` placeholder.
        """
        return self._prepared is not None

    def _state(self) -> Prepared:
        """The ``Prepared`` state, narrowed from ``None``.

        Returns:
            Prepared: What the last successful ``setup`` stored.

        Raises:
            PreconditionerNotReadyError: Before ``setup``.
        """
        if self._prepared is None:
            raise PreconditionerNotReadyError(
                f"{type(self).__name__}.setup() must be called before apply()."
            )
        return self._prepared

    def native_pcg_preconditioner(self) -> native.PcgTriangularPair | RefusalReason:
        """The native PCG loop's copy of the substitution pair ``apply`` runs.

        Returns:
            native.PcgTriangularPair | RefusalReason: ``NO_EXPORT`` before ``setup`` or when either
                substitution runs another implementation.
        """
        if self._prepared is None:
            return RefusalReason.NO_EXPORT
        return self._prepared.solves.native_pcg_preconditioner()


def transpose_cholesky_factor(factor: torch.Tensor, pattern: IC0Pattern | None) -> torch.Tensor:
    """Materialize ``factor.T`` as sparse CSR.

    Cost:
        ``z_L = nnz(factor)``, ``w`` the index width, ``V = 8`` bytes per ``float64``. With
        ``pattern``: one gather of the values by the precomputed permutation, ``W = 0``, ``Q = z_L
        (2V + w)``, ``D = 1``, ``L = 1``, ``S = 0``.

        Breakdown: Without it, a COO round trip: a sort of the stored entries, ``Q = O(z_L (V +
        w))``, ``D = O(log z_L)``, ``L = O(1)`` and ``S = O(1)``.

        Complexity: O(z_L) time with ``pattern``, O(z_L log z_L) without; O(z_L) memory.

        Roofline: integer-bound (W = 0, I = z_L); not a flop roofline.

        Work-depth: I/D = z_L with ``pattern`` (a gather, fully parallel).

    Args:
        factor: Sparse CSR lower triangular Cholesky-style factor.
        pattern: IC(0) plan whose lower structure ``factor`` has; its precomputed
            transpose permutation replaces the COO round trip. ``None`` transposes
            ``factor`` generically.

    Returns:
        Sparse CSR upper triangular ``factor.T``.
    """
    if pattern is None:
        return factor.to_sparse_coo().t().to_sparse_csr()
    return torch.sparse_csr_tensor(
        pattern.upper_crow,
        pattern.upper_col,
        factor.values()[pattern.transpose_perm],
        size=factor.shape,
        check_invariants=False,
    )


def build_sparse_cholesky_solve_cache(
    factor: torch.Tensor, pattern: IC0Pattern | None = None
) -> PreparedTriangularPair:
    """Materialize ``factor.T`` and prepare both substitutions for repeated application.

    Cost:
        The transpose (``transpose_cholesky_factor``) then ``PreparedTriangularPair.__init__``,
        ``z_L = nnz(factor)``, ``w`` the index width: ``W = 0``,
        ``Q = O(z_L (V + w))``, ``D = O(log z_L)``, ``L = L_T + L_P`` and ``S = 10`` (the
        pair's reads; the transpose adds none). ``L_T`` and ``L_P`` are the launches of the
        transpose and of the pair's setup, a constant each (52 in all for the generic
        transpose).

        Complexity: O(z_L) time with ``pattern``, O(z_L log z_L) without; O(z_L) memory.

        Roofline: integer-bound (W = 0, I = O(z_L)); not a flop roofline.

        Work-depth: I/D = z_L / log2 z_L, parallel; the host reads set the latency.

    Args:
        factor: Sparse CSR lower triangular Cholesky-style factor.
        pattern: IC(0) plan whose lower structure ``factor`` has (see
            ``transpose_cholesky_factor``); ``None`` transposes generically.

    Returns:
        Reusable solve pair for ``factor @ factor.T``.
    """
    return PreparedTriangularPair(factor, transpose_cholesky_factor(factor, pattern))


def build_sparse_lu_solve_cache(
    factor: torch.Tensor, pattern: ILU0Pattern
) -> PreparedTriangularPair:
    """Split a combined ILU(0) factor into its two triangles for repeated application.

    ``L`` keeps its implicit unit diagonal out of the combined factor, but the
    triangular solve divides by whatever diagonal is stored, so the lower
    triangle gets an explicit ``1.0`` diagonal. ``U`` is the combined factor's
    own diagonal-and-upper part. Both are gathered by the pattern's
    precomputed positions.

    Cost:
        ``z = nnz(factor)``, ``w`` the index width, ``V = 8`` bytes per ``float64``: the unit
        append and the two gathers move ``z + n`` entries, ``W = 0``,
        ``Q = 2Vz + (z + n)(2V + w)``, ``D = 1``, ``L = 4 + L_P`` (append, ones, two gathers,
        plus ``L_P`` of ``PreparedTriangularPair``'s setup) and ``S = 10`` (the pair's reads).

        Complexity: O(z) time, O(z) memory (the two triangles).

        Roofline: integer-bound (W = 0, I = z + n); not a flop roofline.

        Work-depth: I/D = z + n for the gathers (fully parallel); the pair's setup adds
        ``D = O(log z)`` and its host reads.

    Args:
        factor: Combined ``L``/``U`` sparse CSR factor from ``sparse_ilu0``.
        pattern: ILU(0) plan whose stored structure ``factor`` has.

    Returns:
        Reusable solve pair for ``(L @ U)^{-1}``.
    """
    values = factor.values()
    with_unit = torch.cat([values, values.new_ones(1)])
    lower = torch.sparse_csr_tensor(
        pattern.lower_crow,
        pattern.lower_col,
        with_unit[pattern.lower_source],
        size=factor.shape,
        check_invariants=False,
    )
    upper = torch.sparse_csr_tensor(
        pattern.upper_crow,
        pattern.upper_col,
        values[pattern.upper_source],
        size=factor.shape,
        check_invariants=False,
    )
    return PreparedTriangularPair(lower, upper)
