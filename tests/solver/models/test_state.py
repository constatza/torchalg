"""Tests for ``torchalg.models.state``."""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch

from torchalg.models.state import SolverState


class TestSolverState:
    """Tests for the base ``SolverState``."""

    def test_negative_iteration_raises(self) -> None:
        """A negative iteration count violates the state invariant."""
        with pytest.raises(ValueError):
            SolverState(
                iteration=-1,
                converged=False,
                breakdown=False,
                divergence=False,
                residual_norm=1.0,
                rhs_norm=1.0,
            )

    def test_negative_residual_norm_raises(self) -> None:
        """A negative residual norm violates the state invariant."""
        with pytest.raises(ValueError):
            SolverState(
                iteration=0,
                converged=False,
                breakdown=False,
                divergence=False,
                residual_norm=-1.0,
                rhs_norm=1.0,
            )

    def test_negative_rhs_norm_raises(self) -> None:
        """A negative RHS norm violates the state invariant."""
        with pytest.raises(ValueError):
            SolverState(
                iteration=0,
                converged=False,
                breakdown=False,
                divergence=False,
                residual_norm=1.0,
                rhs_norm=-1.0,
            )

    def test_tensor_residual_norm_construction_no_sync(self) -> None:
        """Constructing SolverState with tensor residual_norm doesn't force bool conversion."""
        bool_call_count = 0
        original_bool = torch.Tensor.__bool__

        def counting_bool(self: Any) -> bool:
            nonlocal bool_call_count
            bool_call_count += 1
            return original_bool(self)

        torch.Tensor.__bool__ = cast(Any, counting_bool)
        try:
            state = SolverState(
                iteration=0,
                converged=False,
                breakdown=False,
                divergence=False,
                residual_norm=torch.tensor(1.0),
                rhs_norm=1.0,
            )
            assert bool_call_count == 0, f"Expected 0 bool() calls, got {bool_call_count}"
            assert isinstance(state.residual_norm, torch.Tensor)
        finally:
            torch.Tensor.__bool__ = original_bool
