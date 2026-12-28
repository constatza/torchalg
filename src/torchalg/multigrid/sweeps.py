"""Smoothing sweeps of the trial cycles a setup algorithm runs to develop its candidates.

Adaptive smoothed aggregation finds each later near-null-space candidate by running V-cycles
of the hierarchy built so far on ``A x = 0``; what those cycles fail to reduce is the next
candidate. Their sweep counts therefore decide the candidate span, separately from the
solve-time cycle's ``n_pre``/``n_post``. PyAMG ties the two together (``prepostsmoother``
sets both), so a comparison against it passes the same counts to both.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TrialSweeps:
    """Pre- and post-smoothing sweeps of a setup trial cycle, V(``pre``, ``post``).

    Attributes:
        pre (int): Sweeps before the coarse correction.
        post (int): Sweeps after it.

    Raises:
        ValueError: If either count is below 1 (a trial cycle without smoothing on one side
            is not the symmetric cycle the candidate development assumes).
    """

    pre: int = 1
    post: int = 1

    def __post_init__(self) -> None:
        """Validate both counts once."""
        if self.pre < 1 or self.post < 1:
            raise ValueError(
                f"trial sweeps must be at least 1, got pre={self.pre}, post={self.post}"
            )


DEFAULT_TRIAL_SWEEPS = TrialSweeps()
"""V(1, 1), PyAMG's ``adaptive_sa_solver`` default (one symmetric Gauss-Seidel sweep each side)."""
