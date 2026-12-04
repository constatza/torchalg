"""Tests for ``VCycle``/``WCycle``, relocated alongside the promotion of
``cycle.py`` from ``torchalg.preconditioners.implementations.amg`` into
``torchalg.multigrid``.

New here: ``TestWCycleCoarseSolver`` - regression coverage for the
``WCycle``/``VCycle`` coarse-solver parity gap found during the promotion
(``WCycle`` hardcoded ``torch.linalg.solve`` at the coarsest level instead
of accepting an injectable ``coarse_solver``, unlike ``VCycle``).
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg.multigrid.coarse_solve import (
    CoarseSolve,
    lu_coarse_solver,
    pseudo_inverse_coarse_solver,
)
from torchalg.multigrid.cycle import CYCLE_EXPORT_BY_DEVICE, KCycle, WCycle, keep_torch_cycle
from torchalg.multigrid.hierarchy import KCycleGamma, VGamma, WGamma, build_hierarchy
from torchalg.preconditioners.implementations.amg import AggregationCoarsening, JacobiSmoother


@pytest.fixture
def poisson_matrix(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    """20-node 1D Poisson matrix."""
    return poisson_1d_factory(20)


class TestWCycleCoarseSolver:
    def test_default_coarse_solver_is_lu(self) -> None:
        """``WCycle``'s default must match ``VCycle``'s (``lu_coarse_solver``)."""
        cycle = WCycle(smoother=JacobiSmoother())
        assert cycle._coarse_solver_factory is lu_coarse_solver

    def test_injected_coarse_solver_is_used(
        self, poisson_matrix: torch.Tensor, poisson_1d_factory: Callable[[int], torch.Tensor]
    ) -> None:
        """A custom ``coarse_solver`` must actually be called at the coarsest level."""
        calls: list[torch.Tensor] = []

        def recording_factory(matrix: torch.Tensor) -> CoarseSolve:
            def solve(rhs: torch.Tensor) -> torch.Tensor:
                calls.append(rhs)
                return torch.linalg.solve(matrix, rhs)

            return solve

        hierarchy = build_hierarchy(poisson_matrix, AggregationCoarsening(), n_levels=2)
        cycle = WCycle(smoother=JacobiSmoother(), coarse_solver_factory=recording_factory)
        rhs = torch.ones(poisson_matrix.shape[0], dtype=poisson_matrix.dtype)

        cycle.apply(cycle.prepare(hierarchy), rhs)

        # gamma=2: the coarsest-level solve runs twice per W-cycle.
        assert len(calls) == 2

    def test_pseudo_inverse_solver_works_as_coarse_solver(
        self, poisson_matrix: torch.Tensor
    ) -> None:
        """``pseudo_inverse_coarse_solver`` (singular-safe) must be usable as ``WCycle``'s coarse solver.

        This is impossible before the fix: the coarsest-level solve was
        hardcoded to ``torch.linalg.solve``, which raises on a singular
        coarse matrix.
        """
        hierarchy = build_hierarchy(poisson_matrix, AggregationCoarsening(), n_levels=2)
        cycle = WCycle(
            smoother=JacobiSmoother(), coarse_solver_factory=pseudo_inverse_coarse_solver
        )
        rhs = torch.ones(poisson_matrix.shape[0], dtype=poisson_matrix.dtype)

        result = cycle.apply(cycle.prepare(hierarchy), rhs)

        assert result.shape == rhs.shape


class TestCycleRegistryAndGamma:
    def test_export_registry_is_read_only(self) -> None:
        """Compilers are added through ``register_cycle_export``, never by item assignment."""
        with pytest.raises(TypeError):
            CYCLE_EXPORT_BY_DEVICE["cpu"] = keep_torch_cycle  # type: ignore[index]  # ty: ignore[invalid-assignment]

    def test_k_cycle_threshold_reads_through_its_gamma(self) -> None:
        """The threshold lives only on ``KCycleGamma``; ``KCycle.threshold`` delegates to it."""
        cycle = KCycle(smoother=JacobiSmoother(), threshold=0.5)
        assert cycle.threshold == 0.5
        assert cycle._shape.gamma == KCycleGamma(0.5)

    def test_gamma_corrections_name_the_cycle_counts(self) -> None:
        """V runs one coarse correction per visit and W two."""
        assert (VGamma.corrections, WGamma.corrections) == (1, 2)
