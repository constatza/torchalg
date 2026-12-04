"""Tests for ``torchalg.models.config``."""

from __future__ import annotations

import pytest

from torchalg.models.config import SolverConfig


class TestSolverConfig:
    """Tests for ``SolverConfig``."""

    def test_extra_params_are_immutable(self) -> None:
        """Nested extra params cannot mutate a frozen config after construction."""
        config = SolverConfig(
            algorithm="a",
            rtol=1e-6,
            atol=1e-14,
            maxiter=10,
            trace_mode="minimal",
            extra_params={"restart": 8},
        )

        with pytest.raises(TypeError):
            config.extra_params["restart"] = 4  # ty: ignore[invalid-assignment]

    def test_extra_params_are_copied_from_input(self) -> None:
        """External mutation of the source mapping does not affect the config."""
        extra_params = {"restart": 8}
        config = SolverConfig(
            algorithm="a",
            rtol=1e-6,
            atol=1e-14,
            maxiter=10,
            trace_mode="minimal",
            extra_params=extra_params,
        )

        extra_params["restart"] = 4

        assert config.extra_params["restart"] == 8
