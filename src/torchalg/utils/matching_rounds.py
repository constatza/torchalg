"""Progress check of the BootCMatch matching round loop, shared by both trees.

The round loop deactivates vertices, and ``active`` only shrinks, so an
unchanged active count across a stretch of rounds means no round in it
changed anything. Each round is a function of ``active`` alone, so every
later round would repeat it: the loop would never end. With symmetric weights
that cannot happen (the heaviest remaining edge is always mutual); a pointer
cycle of non-symmetric weights does it.
"""

from __future__ import annotations

import torch


def check_progress(active: torch.Tensor, last_count: int) -> int:
    """Return the number of active vertices, after one host sync.

    Args:
        active (torch.Tensor): Bool, shape ``(n,)``, the vertices still active.
        last_count (int): The count this returned at the previous check, or
            ``-1`` before the first.

    Returns:
        int: The active count; ``0`` ends the loop.

    Raises:
        ValueError: The count is non-zero and equal to ``last_count``.
    """
    count = int(active.sum())
    if count != 0 and count == last_count:
        msg = f"matching made no progress with {count} vertices active: weights are not symmetric"
        raise ValueError(msg)
    return count
