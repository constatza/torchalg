"""Tests for ``torchalg.monitoring.storage``."""

from __future__ import annotations

import torch

from torchalg.monitoring.storage import ScalarHistory


class TestScalarHistory:
    """Tests for scalar iteration-history storage."""

    def test_add_and_prepend_return_new_instances(self) -> None:
        """Functional updates preserve the old instance and order values correctly."""
        history = ScalarHistory.empty()
        appended = history.add(2)
        prepended = appended.prepend(1)

        assert history.to_list() == []
        assert appended.to_list() == [2.0]
        assert prepended.to_list() == [1.0, 2.0]
        assert appended is not history
        assert prepended is not appended

    def test_empty_to_list_returns_empty_list(self) -> None:
        """A fresh scalar history has no values, and to_list() on it returns an empty list."""
        history = ScalarHistory.empty()
        assert history.values == ()
        assert len(history) == 0
        assert history.to_list() == []

    def test_add_with_tensor_input(self) -> None:
        """add() accepts both float and torch.Tensor inputs."""
        history = ScalarHistory.empty()
        history = history.add(1.0)
        history = history.add(torch.tensor(2.0))
        history = history.add(3.0)

        assert history.to_list() == [1.0, 2.0, 3.0]

    def test_prepend_with_tensor_input(self) -> None:
        """prepend() accepts both float and torch.Tensor inputs."""
        history = ScalarHistory.empty()
        history = history.add(torch.tensor(3.0))
        history = history.prepend(2.0)
        history = history.prepend(torch.tensor(1.0))

        assert history.to_list() == [1.0, 2.0, 3.0]
