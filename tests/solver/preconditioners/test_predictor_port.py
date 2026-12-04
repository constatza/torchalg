"""Tests for PredictorPort contracts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torchalg.preconditioners.ports import PredictorPort


def test_base_port_is_context_manager(
    minimal_predictor: PredictorPort, residual: torch.Tensor
) -> None:
    """Base PredictorPort supports context manager protocol."""
    with minimal_predictor as pred:
        result = pred.apply(residual)
    assert torch.equal(result, residual)
