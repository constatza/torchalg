"""Callable preconditioner wrapper for custom functions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Self, assert_never

import torch

from ..base import Linearity, PreconditionerContext, StaticSetupPreconditioner


class CallablePreconditioner(StaticSetupPreconditioner):
    """Wrap an arbitrary function as a preconditioner.

    For custom/experimental preconditioners provided as plain functions.

    Stateless wrapper: holds a Python callable, not a tensor buffer, so it
    is a plain class - no ``nn.Module`` needed.

    Cost:
        Setup:
            none, ``W = 0``, ``Q = 0``, ``D = 0``, ``L = 0``, ``S = 0``.

            Complexity: O(1) time and memory (the callable is held by reference).

            Roofline: none; no kernel runs.

            Work-depth: none; nothing to parallelise.
        Apply, per call:
            exactly the wrapped function's, ``W = W_f``, ``Q = Q_f``, ``D = D_f``, ``L = L_f`` and
            ``S = S_f``; the wrapper adds one Python call and no kernel.

            Complexity: that of the wrapped function ``f``, plus O(1).

            Roofline: W_f / Q_f of the wrapped function.

            Work-depth: W_f / D_f of the wrapped function.

    Args:
        func (Callable[[torch.Tensor], torch.Tensor]): Function taking a
            residual and returning the preconditioned residual.
        linearity (Linearity): ``LINEAR`` when ``func`` is a fixed linear ``M`` (PCG
            accepts it), ``NONLINEAR`` otherwise (flexible CG only).

    Example:
        >>> import torch
        >>> def my_precond(r: torch.Tensor) -> torch.Tensor:
        ...     return r * 0.5  # Simple damping
        >>> precond = CallablePreconditioner(my_precond, Linearity.LINEAR)
        >>> z = precond.apply(torch.tensor([2.0, 4.0]))
    """

    def __init__(self, func: Callable[[torch.Tensor], torch.Tensor], linearity: Linearity) -> None:
        """Initialize from function.

        Args:
            func (Callable[[torch.Tensor], torch.Tensor]): Function taking a
                residual and returning the preconditioned residual.
            linearity (Linearity): Whether ``func`` is a fixed linear ``M``.
        """
        self._func = func
        self._linearity = linearity

    @property
    def requires_flexible_cg(self) -> bool:
        """Whether Flexible CG is required.

        Returns:
            bool: ``True`` for ``Linearity.NONLINEAR``, ``False`` for ``LINEAR``.
        """
        match self._linearity:
            case Linearity.LINEAR:
                return False
            case Linearity.NONLINEAR:
                return True
            case unreachable:
                assert_never(unreachable)

    def setup(self, context: PreconditionerContext | None = None) -> Self:
        """No-op: the wrapped function is already usable after construction.

        Args:
            context (PreconditionerContext | None): Ignored.

        Returns:
            Self: This preconditioner, already ready.
        """
        return self

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Apply the wrapped function to the residual.

        Args:
            residual (torch.Tensor): Current residual vector r_k.
            context (PreconditionerContext | None): Ignored (callable
                preconditioners don't use context).

        Returns:
            torch.Tensor: Preconditioned residual z_k = f(r_k).
        """
        return self._func(residual)
