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

    def native_pcg_preconditioner(self) -> native.PcgTriangularPair | None:
        """Both substitutions' extension copies, when both halves hold one.

        Returns:
            native.PcgTriangularPair | None: The pair the native PCG loop applies as
                ``solve`` does, or ``None`` when either half runs another implementation.
        """
        forward, backward = self.forward_solve, self.backward_solve
        if not (
            isinstance(forward, LibraryTriangularSolve)
            and isinstance(backward, LibraryTriangularSolve)
        ):
            return None
        forward_copy, backward_copy = forward.export_copy(), backward.export_copy()
        if forward_copy is None or backward_copy is None:
            return None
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

    def native_pcg_preconditioner(self) -> native.PcgTriangularPair | None:
        """The native PCG loop's copy of the substitution pair ``apply`` runs.

        Returns:
            native.PcgTriangularPair | None: ``None`` before ``setup`` or when either
                substitution runs another implementation.
        """
        if self._prepared is None:
            return None
        return self._prepared.solves.native_pcg_preconditioner()


def transpose_cholesky_factor(factor: torch.Tensor, pattern: IC0Pattern | None) -> torch.Tensor:
    """Materialize ``factor.T`` as sparse CSR.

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


def write_positions(
    values: torch.Tensor, positions: torch.Tensor, new_values: torch.Tensor, *, in_place: bool
) -> torch.Tensor:
    """Write ``new_values`` at ``positions`` of ``values``, in place or into a copy.

    Cost:
        W: ``len(positions)`` in place; ``len(values)`` out of place (the whole
        array is copied). Out of place is needed only when autograd tracks
        ``values``.

    Args:
        values (torch.Tensor): Factor value buffer.
        positions (torch.Tensor): Distinct flat indices into ``values``.
        new_values (torch.Tensor): Values to store, one per position.
        in_place (bool): ``True`` mutates and returns ``values``; ``False``
            returns a fresh tensor and leaves ``values`` untouched.

    Returns:
        torch.Tensor: Buffer holding the written values.
    """
    if in_place:
        values[positions] = new_values
        return values
    return values.scatter(0, positions, new_values)
