"""Scheduled preconditioner for iteration-based switching."""

from __future__ import annotations

from typing import Self

import torch
from torch import nn

from ..base import (
    BindableInputs,
    MatrixSetupPreconditioner,
    NonLinearPreconditioner,
    Placement,
    Preconditioner,
    PreconditionerContext,
    StaticSetupPreconditioner,
)
from .identity import Identity


def _setup_sub(
    precond: Preconditioner, matrix: torch.Tensor, context: PreconditionerContext | None
) -> None:
    """Set up one wrapped sub-preconditioner, dispatching on its role interface.

    ``ScheduledPreconditioner`` cannot assume both ``primary`` and
    ``fallback`` need the matrix - one might be a cheap ``StaticSetupPreconditioner``
    (e.g. ``Identity``) wrapped around an expensive ``MatrixSetupPreconditioner``.

    Args:
        precond (Preconditioner): The sub-preconditioner to set up.
        matrix (torch.Tensor): System matrix A, forwarded only if ``precond`` needs it.
        context (PreconditionerContext | None): Forwarded either way.

    Raises:
        TypeError: If ``precond`` satisfies neither role interface.
    """
    match precond:
        case StaticSetupPreconditioner():
            precond.setup(context)
        case MatrixSetupPreconditioner():
            precond.setup(matrix, context)
        case _:
            raise TypeError(
                f"{type(precond).__name__} is neither a MatrixSetupPreconditioner "
                "nor a StaticSetupPreconditioner; ScheduledPreconditioner cannot set it up."
            )


class ScheduledPreconditioner(
    NonLinearPreconditioner, MatrixSetupPreconditioner, BindableInputs, nn.Module
):
    """Preconditioner that switches between primary and fallback by iteration.

    Uses the fallback before ``start_iter``, the primary while the schedule
    is active, then the fallback again after ``limit_iters`` if a limit is
    configured. Useful for expensive preconditioners that should be
    delayed, bounded, or both.

    Composes two other ``Preconditioner`` instances via constructor
    injection and holds no tensors of its own. It is an ``nn.Module`` so the
    wrapped ``primary``/``fallback``, when they are modules (e.g.
    ``JacobiPreconditioner``), register as submodules and follow ``.to()`` -
    including the placement ``solve()`` performs.

    Declares itself a ``MatrixSetupPreconditioner`` conservatively: it can't
    promise matrix-agnosticism unless both ``primary`` and ``fallback`` are,
    so it always accepts a matrix and forwards it only to whichever
    sub-preconditioner actually needs it (see ``_setup_sub``).

    Cost:
        Setup:
            both branches are set up, ``W = W_setup(primary) + W_setup(fallback)``, ``D =
            D_setup(primary) + D_setup(fallback)`` (run one after the other), ``L = L_setup(primary)
            + L_setup(fallback)``, ``Q = Q_setup(primary) + Q_setup(fallback)`` and ``S =
            S_setup(primary) + S_setup(fallback)``.

            Complexity: the sum of the two branches' setups.

            Roofline: sum W / sum Q over the two setups, never the mean of their ratios.

            Work-depth: sum W / sum D over the two setups; the branches run sequentially.
        Apply, per call:
            exactly one branch, chosen on the host from ``context.iteration`` (no tensor read): ``W
            = W_apply(branch)``, ``D = D_apply(branch)``, ``L = L_apply(branch)``, ``Q =
            Q_apply(branch)`` and ``S = S_apply(branch)``. With the default ``Identity`` fallback,
            an inactive iteration costs nothing.

            Complexity: that of the active branch, plus O(1) for the host test.

            Roofline: that of the active branch.

            Work-depth: that of the active branch.

    Args:
        primary (Preconditioner): Main preconditioner to apply.
        fallback (Preconditioner | None): Fallback preconditioner (default:
            ``Identity``).
        limit_iters (int | None): Iterations to apply primary after
            ``start_iter`` (``None`` = unlimited).
        start_iter (int): Iteration at which primary becomes active.

    Example:
        >>> # Use Jacobi from iterations 5 through 14, then Identity
        >>> from .identity import Identity
        >>> from .jacobi import JacobiPreconditioner
        >>> scheduled = ScheduledPreconditioner(
        ...     primary=JacobiPreconditioner(),
        ...     fallback=Identity(),
        ...     limit_iters=10,
        ...     start_iter=5,
        ... )
        >>> scheduled.setup(matrix)
    """

    def __init__(
        self,
        primary: Preconditioner,
        fallback: Preconditioner | None = None,
        limit_iters: int | None = None,
        start_iter: int = 0,
    ) -> None:
        """Initialize scheduled preconditioner.

        Args:
            primary (Preconditioner): Main preconditioner to apply.
            fallback (Preconditioner | None): Fallback preconditioner
                (default: ``Identity``).
            limit_iters (int | None): Iterations to apply primary after
                ``start_iter``.
            start_iter (int): Iteration at which primary becomes active.

        Raises:
            ValueError: If ``start_iter`` or ``limit_iters`` is negative.
        """
        if start_iter < 0:
            raise ValueError("start_iter must be non-negative")
        if limit_iters is not None and limit_iters < 0:
            raise ValueError("limit_iters must be non-negative")
        nn.Module.__init__(self)
        self._primary = primary
        self._fallback: Preconditioner = Identity() if fallback is None else fallback
        self._limit_iters = limit_iters
        self._start_iter = start_iter

    @property
    def placement(self) -> Placement:
        """A sequential branch pins the schedule to the CPU; otherwise the primary decides.

        The class default (``SPMV_BOUND``) would send a delayed IC(0) or ILU to an
        accelerator, where its triangular sweeps pay a launch per dependency level on every
        iteration the primary is active. Anything without a ``placement`` counts as
        ``SPMV_BOUND``, as in ``placement_problem``.
        """
        branches = (self._primary, self._fallback)
        placements = [getattr(p, "placement", Placement.SPMV_BOUND) for p in branches]
        if Placement.SEQUENTIAL_SWEEP in placements:
            return Placement.SEQUENTIAL_SWEEP
        return placements[0]

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Set up both the primary and fallback preconditioners.

        Both branches must be ready before ``apply()`` can dispatch to either
        of them.

        Args:
            matrix (torch.Tensor): System matrix A, forwarded to both.
            context (PreconditionerContext | None): Forwarded to both.

        Returns:
            Self: This preconditioner, now ready for ``apply()``.
        """
        _setup_sub(self._primary, matrix, context)
        _setup_sub(self._fallback, matrix, context)
        return self

    @property
    def is_ready(self) -> bool:
        """Whether both wrapped preconditioners are ready.

        Holds no state of its own, so readiness is exactly that of the two
        branches ``apply()`` dispatches between.

        Returns:
            bool: ``True`` when primary and fallback are both ready.
        """
        return self._primary.is_ready and self._fallback.is_ready

    @property
    def primary(self) -> Preconditioner:
        """The main preconditioner applied while the schedule is active.

        Returns:
            Preconditioner: The value passed at construction.
        """
        return self._primary

    @property
    def extra_input_names(self) -> tuple[str, ...]:
        """Aggregate extra input names from primary (and fallback if bindable).

        Returns:
            tuple[str, ...]: Union of ``extra_input_names`` from primary and
                fallback, de-duplicated.
        """
        names: list[str] = []
        if isinstance(self._primary, BindableInputs):
            names.extend(self._primary.extra_input_names)
        if isinstance(self._fallback, BindableInputs):
            names.extend(self._fallback.extra_input_names)
        return tuple(dict.fromkeys(names))

    def bind_inputs(self, **inputs: torch.Tensor) -> None:
        """Propagate extra inputs to primary and fallback preconditioners.

        Args:
            **inputs (torch.Tensor): Named tensors to forward.
        """
        if isinstance(self._primary, BindableInputs):
            self._primary.bind_inputs(**inputs)
        if isinstance(self._fallback, BindableInputs):
            self._fallback.bind_inputs(**inputs)

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Apply primary or fallback based on the schedule.

        Args:
            residual (torch.Tensor): Current residual vector r_k.
            context (PreconditionerContext | None): Iteration state
                (required for scheduling).

        Returns:
            torch.Tensor: Preconditioned residual z_k.

        Raises:
            ValueError: If ``context`` is ``None``.
        """
        if context is None:
            raise ValueError("ScheduledPreconditioner requires context for iteration tracking")

        if self._uses_primary(context.iteration):
            return self._primary.apply(residual, context)
        return self._fallback.apply(residual, context)

    def _uses_primary(self, iteration: int) -> bool:
        """Return whether primary is active for the given zero-based iteration.

        Args:
            iteration (int): Zero-based solver iteration number.

        Returns:
            bool: ``True`` if the primary preconditioner is active at
                ``iteration``.
        """
        if iteration < self._start_iter:
            return False
        if self._limit_iters is None:
            return True
        return iteration < self._start_iter + self._limit_iters
