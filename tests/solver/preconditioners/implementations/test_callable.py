"""Tests for CallablePreconditioner wrapper.

Tests the adapter that wraps arbitrary callables as preconditioners.
"""

from __future__ import annotations

import pytest
import torch

from torchalg import flexible_cg, pcg
from torchalg.preconditioners.base import Linearity
from torchalg.preconditioners.implementations import CallablePreconditioner


def test_callable_preconditioner_wraps_function(torch_dtype: torch.dtype) -> None:
    """Verify CallablePreconditioner wraps an arbitrary function."""

    def custom_precond(r: torch.Tensor) -> torch.Tensor:
        return r * 0.5  # Simple damping.

    precond = CallablePreconditioner(custom_precond, Linearity.LINEAR)
    r = torch.tensor([2.0, 4.0, 6.0], dtype=torch_dtype)
    z = precond.apply(r)

    torch.testing.assert_close(z, torch.tensor([1.0, 2.0, 3.0], dtype=torch_dtype))


@pytest.mark.parametrize(
    ("linearity", "flexible"), [(Linearity.LINEAR, False), (Linearity.NONLINEAR, True)]
)
def test_callable_preconditioner_flexibility_follows_its_linearity(
    linearity: Linearity, flexible: bool
) -> None:
    precond = CallablePreconditioner(lambda r: r, linearity)
    assert precond.requires_flexible_cg is flexible


def test_pcg_rejects_a_nonlinear_callable(poisson_1d: torch.Tensor) -> None:
    rhs = torch.ones(poisson_1d.shape[0], dtype=poisson_1d.dtype)
    nonlinear = CallablePreconditioner(lambda r: r, Linearity.NONLINEAR)
    with pytest.raises(ValueError, match="flexible_cg"):
        pcg(poisson_1d, rhs, preconditioner=nonlinear)


def test_raw_callable_runs_under_pcg_and_fcg(poisson_1d: torch.Tensor) -> None:
    rhs = torch.ones(poisson_1d.shape[0], dtype=poisson_1d.dtype)
    for solve in (pcg, flexible_cg):
        _, result = solve(poisson_1d, rhs, preconditioner=lambda r: r)
        assert result.converged
