"""Grad-tracking queries and context selection.

Design:
    - Pure functions (no state, no config).
    - ``inference_unless_differentiable`` isolates the one branch ("does this call need
      autograd?") so ``IterativeSolverBase.solve`` stays a single ``with`` statement.
    - ``tracks_autograd`` is the one definition of "autograd would record this tensor",
      shared by in-place-versus-copy decisions and native-kernel eligibility.
    - Autograd is unsupported: ``reject_autograd`` raises ``AutogradUnsupported`` at every
      public boundary (solve entry points, preconditioner setup, POD bases, the spectral
      estimate), so nothing past a boundary is recorded by autograd.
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


class AutogradUnsupported(RuntimeError):
    """Autograd would record a solve or a setup: unsupported, on every path.

    Raised at the public boundary when grad mode is on and an operand requires grad, or
    when a solve asks for ``differentiable=True``.
    """


def reject_autograd(*tensors: torch.Tensor | None, differentiable: bool = False) -> None:
    """Refuse, at a public boundary, a call autograd would record.

    Args:
        *tensors (torch.Tensor | None): The call's tensor operands; ``None`` is skipped.
        differentiable (bool): The call asked for gradients through it.

    Raises:
        AutogradUnsupported: ``differentiable`` is ``True``, or grad mode is on and an
            operand requires grad.
    """
    if differentiable:
        raise AutogradUnsupported("differentiable=True is unsupported: autograd is unsupported")
    if any(t is not None and tracks_autograd(t) for t in tensors):
        raise AutogradUnsupported(
            "an operand requires grad with grad mode on: autograd is unsupported; "
            "detach it or run under torch.no_grad()"
        )
