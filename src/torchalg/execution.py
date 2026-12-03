"""Device-registry dispatch: the kernel a device type runs, with the torch path for the rest."""

from __future__ import annotations

from collections.abc import Mapping

import torch


def dispatch[K, D](registry: Mapping[str, K], device: torch.device, default: D) -> K | D:
    """The ``registry`` entry for ``device``'s type, or ``default`` when it has none.

    Args:
        registry (Mapping[str, K]): Device type to kernel.
        device (torch.device): The operand's device.
        default (D): What an unlisted device runs (the torch path).

    Returns:
        K | D: The entry, or ``default``.
    """
    entry = registry.get(device.type)
    return default if entry is None else entry
