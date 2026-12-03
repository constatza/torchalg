"""Post-hoc analysis of recorded solver iteration history.

Deliberately separate from ``solve()``/``IterationHistory``: the function here
is an explicit, opt-in call the caller makes on their own schedule, never
something a solve automatically runs. The Golub-Meurant bound needs a
look-ahead ``delay`` only the caller can choose sensibly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def golub_meurant_error_bound(
    energy_decrements: Sequence[float],
    delay: int = 10,
) -> tuple[float, ...]:
    """Estimate a lower bound on ``||e_k||_A`` from CG's own decrements.

    No ground truth required: sums a forward window of the exact
    per-iteration decrements ``alpha_j * rho_j`` (Golub & Meurant 1994;
    Strakoš & Tichý 2002) — ``sum_{j=k}^{k+delay-1} alpha_j * rho_j`` is a
    lower bound on ``||e_k||_A^2`` for any ``delay``, growing tighter as
    ``delay`` increases (up to the iterations actually available).

    Args:
        energy_decrements (Sequence[float]): Raw per-iteration
            ``alpha_j * rho_j``, e.g. ``SolverResult.energy_decrements``.
        delay (int): Forward look-ahead window size; larger gives a tighter
            bound but needs that many further iterations to have run.

    Returns:
        tuple[float, ...]: Lower-bound estimate of ``||e_k||_A`` for each
            recorded iteration ``k``.

    Example:
        >>> golub_meurant_error_bound([1.0, 0.5, 0.25, 0.125], delay=2)
        (1.224744871391589, 0.8660254037844386, 0.6123724356957945, 0.35355339059327373)
    """
    decrements = list(energy_decrements)
    n = len(decrements)
    return tuple(math.sqrt(max(sum(decrements[k : k + delay]), 0.0)) for k in range(n))
