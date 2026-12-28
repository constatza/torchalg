"""Trial-cycle sweeps: both counts are positive, checked at construction."""

from __future__ import annotations

import pytest

from torchalg.multigrid import DEFAULT_TRIAL_SWEEPS, TrialSweeps


def test_default_trial_cycle_is_v11() -> None:
    assert TrialSweeps(pre=1, post=1) == DEFAULT_TRIAL_SWEEPS


@pytest.mark.parametrize(("pre", "post"), [(0, 1), (1, 0), (-1, 2)])
def test_a_trial_cycle_without_a_sweep_on_one_side_is_rejected(pre: int, post: int) -> None:
    with pytest.raises(ValueError):
        TrialSweeps(pre, post)
