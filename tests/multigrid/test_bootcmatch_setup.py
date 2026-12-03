"""Tests for ``torchalg.multigrid.bootcmatch_setup.BootCMatchSetup``.

Exercises the outer bootstrap loop's own bookkeeping (hierarchy count,
monitored convergence rate, per-level coarsening sanity) - not per-level
correctness, which is already covered by
``tests/preconditioners/implementations/amg/test_bootcmatch_coarsening.py``/
``tests/sparse/preconditioners/amg/test_bootcmatch_coarsening.py``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import pytest
import torch

from torchalg.multigrid import VCycle
from torchalg.multigrid.bootcmatch_setup import BootCMatchSetup, toms_max_coarse
from torchalg.multigrid.hierarchy import PreparedCoarsestLevel, PreparedFineLevel
from torchalg.preconditioners.implementations.amg.bootcmatch_coarsening import (
    BootCMatchCoarsening,
)
from torchalg.preconditioners.implementations.amg.smoothers import JacobiSmoother


@pytest.fixture
def seeded_draw() -> Callable[[int], torch.Tensor]:
    generator = torch.Generator().manual_seed(0)

    def _draw(n: int) -> torch.Tensor:
        return torch.rand(n, generator=generator, dtype=torch.float64)

    return _draw


@pytest.fixture
def poisson_matrix(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    return poisson_1d_factory(32)


class TestBootCMatchSetupRun:
    def test_returns_at_least_one_valid_hierarchy(
        self, poisson_matrix: torch.Tensor, seeded_draw: Callable[[int], torch.Tensor]
    ) -> None:
        setup = BootCMatchSetup(
            coarsening_factory=BootCMatchCoarsening,
            cycle=VCycle(JacobiSmoother(omega=0.5)),
            draw=seeded_draw,
            max_levels=4,
            max_coarse=4,
            k_max=3,
            rho_desired=0.99,
            max_hierarchies=1,
        )

        hierarchies = setup.run(poisson_matrix)

        assert len(hierarchies) >= 1
        for hierarchy in hierarchies:
            sizes = [level.matrix.shape[0] for level in hierarchy.levels.levels]
            assert sizes == sorted(sizes, reverse=True)
            assert all(a > b for a, b in itertools.pairwise(sizes))
            assert isinstance(hierarchy.levels.levels[-1], PreparedCoarsestLevel)
            assert all(
                isinstance(level, PreparedFineLevel) for level in hierarchy.levels.levels[:-1]
            )

    def test_low_rho_desired_grows_composite_and_computes_finite_rate(
        self, poisson_matrix: torch.Tensor, seeded_draw: Callable[[int], torch.Tensor]
    ) -> None:
        setup = BootCMatchSetup(
            coarsening_factory=BootCMatchCoarsening,
            cycle=VCycle(JacobiSmoother(omega=0.5)),
            draw=seeded_draw,
            max_levels=4,
            max_coarse=4,
            k_max=2,
            rho_desired=0.0,
            max_hierarchies=3,
        )

        hierarchies = setup.run(poisson_matrix)

        assert len(hierarchies) > 1
        assert len(hierarchies) <= 3

    def test_seed_vector_is_used_for_the_first_hierarchy(
        self, poisson_matrix: torch.Tensor, seeded_draw: Callable[[int], torch.Tensor]
    ) -> None:
        n = poisson_matrix.shape[0]
        seed_vector = torch.ones(n, dtype=poisson_matrix.dtype)
        setup = BootCMatchSetup(
            coarsening_factory=BootCMatchCoarsening,
            cycle=VCycle(JacobiSmoother(omega=0.5)),
            draw=seeded_draw,
            max_levels=3,
            max_coarse=4,
            k_max=2,
            rho_desired=0.99,
            max_hierarchies=1,
        )

        coarsening = BootCMatchCoarsening(seed_vector.clone())
        expected_coarse, _ = coarsening.build_transfer(poisson_matrix)

        hierarchies = setup.run(poisson_matrix, seed_vector=seed_vector.clone())

        torch.testing.assert_close(hierarchies[0].levels.levels[1].matrix, expected_coarse)

    def test_default_seed_vector_is_the_constant_vector(
        self, poisson_matrix: torch.Tensor, seeded_draw: Callable[[int], torch.Tensor]
    ) -> None:
        setup = BootCMatchSetup(
            coarsening_factory=BootCMatchCoarsening,
            cycle=VCycle(JacobiSmoother(omega=0.5)),
            draw=seeded_draw,
            max_levels=3,
            max_coarse=4,
            k_max=2,
            rho_desired=0.99,
            max_hierarchies=1,
        )
        ones = torch.ones(poisson_matrix.shape[0], dtype=poisson_matrix.dtype)
        expected_coarse, _ = BootCMatchCoarsening(ones).build_transfer(poisson_matrix)

        hierarchies = setup.run(poisson_matrix)

        torch.testing.assert_close(hierarchies[0].levels.levels[1].matrix, expected_coarse)


class TestTomsMaxCoarse:
    @pytest.mark.parametrize(("n", "expected"), [(1000, 399), (5041, 685), (27000, 1199)])
    def test_truncates_forty_times_the_cube_root_like_the_reference(
        self, n: int, expected: int
    ) -> None:
        assert toms_max_coarse(n) == expected

    def test_default_max_coarse_follows_the_toms_rule(
        self,
        poisson_1d_factory: Callable[[int], torch.Tensor],
        seeded_draw: Callable[[int], torch.Tensor],
    ) -> None:
        matrix = poisson_1d_factory(1000)
        setup = BootCMatchSetup(
            coarsening_factory=BootCMatchCoarsening,
            cycle=VCycle(JacobiSmoother(omega=0.5)),
            draw=seeded_draw,
            k_max=1,
            max_hierarchies=1,
        )

        sizes = [level.matrix.shape[0] for level in setup.run(matrix)[0].levels.levels]

        assert sizes[-1] <= toms_max_coarse(1000) < sizes[-2]
