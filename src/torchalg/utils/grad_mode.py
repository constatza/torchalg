"""Grad-tracking queries and context selection.

Design:
    - Pure functions (no state, no config).
    - ``inference_unless_differentiable`` isolates the one branch ("does this call need
      autograd?") so ``IterativeSolverBase.solve`` stays a single ``with`` statement.
    - ``tracks_autograd`` is the one definition of "autograd would record this tensor",
      shared by in-place-versus-copy decisions and native-kernel eligibility.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext

import torch


def inference_unless_differentiable(differentiable: bool) -> AbstractContextManager[None]:
    """Return the grad-tracking context a solve call should run under.

    Solves default to ``torch.inference_mode()``: most callers run a frozen,
    already-trained preconditioner and never backpropagate through the
    solve, so tracking autograd by default only builds and discards graphs
    nobody uses. Pass ``differentiable=True`` to keep normal autograd
    tracking instead — e.g. to unroll the iteration and train a
    preconditioner end-to-end through it.

    Args:
        differentiable: Whether the caller needs gradients through the solve.

    Returns:
        AbstractContextManager[None]: ``nullcontext()`` when
            ``differentiable`` is ``True``, otherwise ``torch.inference_mode()``.
    """
    return nullcontext() if differentiable else torch.inference_mode()


def tracks_autograd(tensor: torch.Tensor) -> bool:
    """Whether an operation on ``tensor`` is recorded by autograd.

    Args:
        tensor (torch.Tensor): Values about to be consumed, e.g. a sparse matrix's ``values()``.

    Returns:
        bool: ``True`` when grad mode is on and ``tensor`` requires grad.
    """
    return torch.is_grad_enabled() and tensor.requires_grad
