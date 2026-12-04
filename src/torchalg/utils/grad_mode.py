"""Autograd rejection at public boundaries and the grad-tracking query it uses.

Design:
    - Pure functions (no state, no config).
    - ``tracks_autograd`` is the one definition of "autograd would record this tensor".
    - Autograd is unsupported: ``reject_autograd`` raises ``AutogradUnsupported`` at every
      public boundary (solve entry points, preconditioner setup, POD bases, the spectral
      estimate), so nothing past a boundary is recorded by autograd.
"""

from __future__ import annotations

import torch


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

    Raised at the public boundary when grad mode is on and an operand requires grad.
    """


def reject_autograd(*tensors: torch.Tensor | None) -> None:
    """Refuse, at a public boundary, a call autograd would record.

    Args:
        *tensors (torch.Tensor | None): The call's tensor operands; ``None`` is skipped.

    Raises:
        AutogradUnsupported: Grad mode is on and an operand requires grad.
    """
    if any(t is not None and tracks_autograd(t) for t in tensors):
        raise AutogradUnsupported(
            "an operand requires grad with grad mode on: autograd is unsupported; "
            "detach it or run under torch.no_grad()"
        )


def reject_autograd_outside_inference(*tensors: torch.Tensor) -> None:
    """Refuse a per-apply autograd record, skipping the check under inference mode.

    Inference mode records no graph, so a solve that already runs under it needs no
    per-apply check; direct public ``apply`` calls still reject a tracked operand.

    Args:
        *tensors (torch.Tensor): The apply call's tensor operands.

    Raises:
        AutogradUnsupported: Inference mode is off and an operand requires grad with grad mode on.
    """
    if torch.is_inference_mode_enabled():
        return
    reject_autograd(*tensors)
