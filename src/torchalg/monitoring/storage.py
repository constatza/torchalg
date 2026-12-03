"""Immutable storage classes for solver monitoring histories."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def as_scalar_value(value: torch.Tensor | float) -> torch.Tensor:
    """Return ``value`` as a 0-d float64 tensor without any host conversion."""
    return torch.as_tensor(value, dtype=torch.float64)


@dataclass(frozen=True, slots=True)
class ScalarHistory:
    """Immutable history of scalar values over iterations, stored as 0-d tensors.

    No conversion logic lives here — the "materialize to Python floats" step
    belongs entirely to whichever code already owns building the final public
    result (see ``_extract_histories_from_iteration_history`` in base.py), not
    to this container. Converting on every ``.add()`` would force a device sync
    per iteration for a value that's only ever needed once, in bulk, at the
    very end of the solve.

    ``add``/``prepend`` copy the whole tuple (``O(k)`` each), which is fine for
    one-off updates; the per-iteration solver loop does not use them but
    appends to lists in ``IterationHistory`` and snapshots into this type once.
    """

    values: tuple[torch.Tensor, ...] = ()
    """Scalar values over iterations, stored as 0-d tensors."""

    @classmethod
    def empty(cls) -> ScalarHistory:
        """Create an empty scalar history."""
        return cls(values=())

    def add(self, value: torch.Tensor | float) -> ScalarHistory:
        """Return a new history with ``value`` appended (as a 0-d tensor, no conversion)."""
        return ScalarHistory(values=(*self.values, as_scalar_value(value)))

    def prepend(self, value: torch.Tensor | float) -> ScalarHistory:
        """Return a new history with ``value`` prepended (as a 0-d tensor, no conversion)."""
        return ScalarHistory(values=(as_scalar_value(value), *self.values))

    def to_list(self) -> list[float]:
        """Materialize the whole history to floats in ONE batched conversion."""
        if not self.values:
            return []
        return torch.stack(self.values).tolist()

    def __len__(self) -> int:
        """Return the number of stored values."""
        return len(self.values)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return the scalar value at ``index`` as a 0-d tensor."""
        return self.values[index]
