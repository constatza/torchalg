"""Tests for the pure ``build_hierarchy`` function.

Relocated from
``tests/solver/preconditioners/implementations/test_amg_hierarchy.py``
(``TestBuildHierarchy``) alongside the promotion of ``hierarchy.py`` from
``torchalg.preconditioners.implementations.amg`` into ``torchalg.multigrid``
- same convention used for the ``torchalg.utils``
promotions (``tests/solver/utils/``), adapted to this package's own
top-level name since it is a shared engine, not a ``utils`` leaf.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg.multigrid import BuildsHierarchy
from torchalg.multigrid.coarse_solve import lu_coarse_solver
from torchalg.multigrid.cycle import VCycle, WCycle
from torchalg.multigrid.hierarchy import (
    MultigridCoarsestLevel,
    MultigridFineLevel,
    MultigridHierarchy,
    PreparedCoarsestLevel,
    PreparedFineLevel,
    PreparedHierarchy,
    PreparedLevels,
    TorchCycle,
    assemble_hierarchy,
    build_hierarchy,
    prepare_hierarchy,
)
from torchalg.multigrid.protocols import PreparedSmoother
from torchalg.preconditioners.implementations.amg import (
    AggregationCoarsening,
    GaussSeidelSmoother,
    JacobiSmoother,
)
from torchalg.preconditioners.implementations.amg.adaptive import adaptive_sa_hierarchy


@pytest.fixture
def poisson_matrix(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    """64-node 1D Poisson matrix."""
    return poisson_1d_factory(64)


@pytest.fixture
def coarsening() -> AggregationCoarsening:
    """Default smoothed-aggregation coarsening."""
    return AggregationCoarsening()


class TestBuildHierarchy:
    @pytest.mark.parametrize("n_levels", [2, 3])
    def test_level_count_and_level_kinds(
        self, poisson_matrix: torch.Tensor, coarsening: AggregationCoarsening, n_levels: int
    ) -> None:
        hierarchy = build_hierarchy(poisson_matrix, coarsening, n_levels)
        assert len(hierarchy.levels) == n_levels
        assert isinstance(hierarchy.coarsest, MultigridCoarsestLevel)
        assert len(hierarchy.fine) == n_levels - 1
        assert all(isinstance(level, MultigridFineLevel) for level in hierarchy.fine)
        assert hierarchy.levels == (*hierarchy.fine, hierarchy.coarsest)

    def test_finest_level_is_input_matrix_and_sizes_shrink(
        self, poisson_matrix: torch.Tensor, coarsening: AggregationCoarsening
    ) -> None:
        hierarchy = build_hierarchy(poisson_matrix, coarsening, 3)
        sizes = [level.matrix.shape[0] for level in hierarchy.levels]
        assert hierarchy.levels[0].matrix is poisson_matrix
        assert sizes == sorted(sizes, reverse=True)
        assert len(set(sizes)) == len(sizes)

    def test_strategy_that_builds_hierarchy_owns_every_level(
        self, poisson_matrix: torch.Tensor, coarsening: AggregationCoarsening
    ) -> None:
        """A ``BuildsHierarchy`` strategy is handed the finest matrix, not one level at a time."""
        assert isinstance(coarsening, BuildsHierarchy)
        expected = coarsening.build_hierarchy(poisson_matrix, 3)
        actual = build_hierarchy(poisson_matrix, coarsening, 3)
        for ours, theirs in zip(actual.levels, expected.levels, strict=True):
            torch.testing.assert_close(ours.matrix, theirs.matrix)


MULTI_CANDIDATES = 2
"""Candidates of the block-size fixtures: coarse levels carry two dofs per node."""


@pytest.fixture
def multi_candidate_coarsening(poisson_matrix: torch.Tensor) -> AggregationCoarsening:
    """SA coarsening with candidates ``[1, x]``, so every coarse level has 2x2 node blocks."""
    n = poisson_matrix.shape[0]
    grid = torch.linspace(0.0, 1.0, n, dtype=poisson_matrix.dtype)
    return AggregationCoarsening(candidates=torch.stack([torch.ones_like(grid), grid], dim=1))


class _RecordingBlockSmoother:
    """Pointwise Gauss-Seidel that records the block size each level is prepared with."""

    placement = GaussSeidelSmoother.placement

    def __init__(self) -> None:
        self.block_sizes: list[int] = []

    def prepare(self, A: torch.Tensor) -> PreparedSmoother:
        return self.prepare_blocks(A, 1)

    def prepare_blocks(self, A: torch.Tensor, block_size: int) -> PreparedSmoother:
        self.block_sizes.append(block_size)
        return GaussSeidelSmoother().prepare(A)


class TestLevelBlockSizes:
    """Each fine level carries its dofs per node; a block smoother is prepared with it."""

    def test_aggregation_levels_carry_candidate_counts(
        self, poisson_matrix: torch.Tensor, multi_candidate_coarsening: AggregationCoarsening
    ) -> None:
        hierarchy = multi_candidate_coarsening.build_hierarchy(poisson_matrix, 3)
        assert [level.block_size for level in hierarchy.fine] == [1, MULTI_CANDIDATES]

    def test_adaptive_levels_carry_candidate_counts(self, poisson_matrix: torch.Tensor) -> None:
        result = adaptive_sa_hierarchy(
            poisson_matrix, num_candidates=MULTI_CANDIDATES, max_coarse=4
        )
        hierarchy = result.hierarchy
        assert len(hierarchy.fine) > 1
        assert [level.block_size for level in hierarchy.fine] == [1] + [MULTI_CANDIDATES] * (
            len(hierarchy.fine) - 1
        )

    def test_prepare_hands_block_size_to_block_smoother(
        self, poisson_matrix: torch.Tensor, multi_candidate_coarsening: AggregationCoarsening
    ) -> None:
        smoother = _RecordingBlockSmoother()
        prepare_hierarchy(
            multi_candidate_coarsening.build_hierarchy(poisson_matrix, 3),
            smoother,
            lu_coarse_solver,
        )
        assert smoother.block_sizes == [1, MULTI_CANDIDATES]

    def test_block_size_must_divide_level_dimension(
        self, poisson_matrix: torch.Tensor, coarsening: AggregationCoarsening
    ) -> None:
        level = coarsening.build_hierarchy(poisson_matrix, 2).fine[0]
        with pytest.raises(ValueError, match="block_size"):
            MultigridFineLevel(level.matrix, level.transfer, block_size=5)


class TestPreparedHierarchyTypes:
    """Preparation turns the unprepared level/hierarchy types into the prepared ones."""

    def test_preparation_changes_the_type_not_just_optional_fields(
        self, poisson_matrix: torch.Tensor, coarsening: AggregationCoarsening
    ) -> None:
        built = build_hierarchy(poisson_matrix, coarsening, 3)

        prepared = prepare_hierarchy(built, JacobiSmoother(), lu_coarse_solver)

        assert isinstance(built, MultigridHierarchy)
        assert isinstance(prepared, PreparedLevels)
        assert all(isinstance(level, PreparedFineLevel) for level in prepared.levels[:-1])
        assert isinstance(prepared.levels[-1], PreparedCoarsestLevel)
        assert isinstance(prepared.exported(TorchCycle()), PreparedHierarchy)

    def test_prepared_levels_carry_their_state_non_optionally(
        self, poisson_matrix: torch.Tensor, coarsening: AggregationCoarsening
    ) -> None:
        prepared = prepare_hierarchy(
            build_hierarchy(poisson_matrix, coarsening, 2), JacobiSmoother(), lu_coarse_solver
        )
        fine, coarsest = prepared.levels

        assert isinstance(fine, PreparedFineLevel)
        assert isinstance(coarsest, PreparedCoarsestLevel)
        rhs = torch.ones(fine.matrix.shape[0], dtype=fine.matrix.dtype)
        assert fine.smoother.residual(rhs, torch.zeros_like(rhs)).shape == rhs.shape
        assert callable(coarsest.coarse_solve)

    def test_preparing_a_prepared_hierarchy_returns_its_levels_unchanged(
        self, poisson_matrix: torch.Tensor, coarsening: AggregationCoarsening
    ) -> None:
        prepared = prepare_hierarchy(
            build_hierarchy(poisson_matrix, coarsening, 3), JacobiSmoother(), lu_coarse_solver
        ).exported(TorchCycle())

        again = prepare_hierarchy(prepared, JacobiSmoother(), lu_coarse_solver)

        assert again.fine is prepared.fine
        assert again.coarsest is prepared.coarsest


class TestHierarchyStructure:
    """A hierarchy is fine levels plus exactly one coarsest level, by construction."""

    @pytest.fixture
    def built(
        self, poisson_matrix: torch.Tensor, coarsening: AggregationCoarsening
    ) -> MultigridHierarchy:
        return build_hierarchy(poisson_matrix, coarsening, 3)

    @pytest.fixture
    def prepared(self, built: MultigridHierarchy) -> PreparedHierarchy:
        return prepare_hierarchy(built, JacobiSmoother(), lu_coarse_solver).exported(TorchCycle())

    def test_hierarchy_without_a_coarsest_level_cannot_be_constructed(
        self, built: MultigridHierarchy
    ) -> None:
        # Regression: ``MultigridHierarchy(h.levels[:-1])`` used to build, then the
        # cycle raised ``IndexError`` past the last level.
        with pytest.raises(TypeError):
            MultigridHierarchy(built.levels[:-1])  # ty: ignore[missing-argument, invalid-argument-type]

    def test_prepared_levels_without_a_coarsest_level_cannot_be_constructed(
        self, prepared: PreparedHierarchy
    ) -> None:
        with pytest.raises(TypeError):
            PreparedLevels(prepared.levels.levels[:-1])  # ty: ignore[missing-argument, invalid-argument-type]

    def test_prepared_hierarchy_is_built_only_by_the_export_transition(
        self, prepared: PreparedHierarchy
    ) -> None:
        with pytest.raises(TypeError, match="exported"):
            PreparedHierarchy(prepared.levels, TorchCycle())
        assert prepared.levels.exported(TorchCycle()).levels is prepared.levels

    def test_coarsest_level_in_the_middle_is_rejected_at_construction(
        self, built: MultigridHierarchy
    ) -> None:
        # Regression: a middle level built with ``transfer=None`` prepared as a coarsest
        # level and the cycle silently stopped there.
        middle = MultigridCoarsestLevel(built.fine[0].matrix)
        with pytest.raises(TypeError, match=r"fine\[0\]"):
            MultigridHierarchy(
                (middle, *built.fine[1:]),  # ty: ignore[invalid-argument-type]
                built.coarsest,
            )

    def test_fine_level_as_the_coarsest_is_rejected_at_construction(
        self, built: MultigridHierarchy
    ) -> None:
        with pytest.raises(TypeError, match="coarsest"):
            MultigridHierarchy(built.fine, built.fine[0])  # ty: ignore[invalid-argument-type]

    def test_prepared_level_kinds_are_checked_at_construction(
        self, prepared: PreparedHierarchy
    ) -> None:
        with pytest.raises(TypeError, match=r"fine\[1\]"):
            PreparedLevels(
                (prepared.fine[0], prepared.coarsest),  # ty: ignore[invalid-argument-type]
                prepared.coarsest,
            )
        with pytest.raises(TypeError, match="coarsest"):
            PreparedLevels(prepared.fine, prepared.fine[0])  # ty: ignore[invalid-argument-type]

    def test_prepared_kinds_follow_the_unprepared_kinds(
        self, built: MultigridHierarchy, prepared: PreparedHierarchy
    ) -> None:
        assert len(prepared.fine) == len(built.fine)
        assert prepared.levels.levels == (*prepared.fine, prepared.coarsest)
        assert all(
            prepared_level.matrix is level.matrix
            for prepared_level, level in zip(prepared.levels.levels, built.levels, strict=True)
        )

    @pytest.mark.parametrize("cycle_class", [VCycle, WCycle])
    @pytest.mark.parametrize("n_levels", [1, 2, 3, 4])
    def test_cycle_returns_a_vector_for_every_depth(
        self,
        cycle_class: type[VCycle | WCycle],
        n_levels: int,
        poisson_matrix: torch.Tensor,
        coarsening: AggregationCoarsening,
    ) -> None:
        cycle = cycle_class(JacobiSmoother())
        prepared = cycle.prepare(build_hierarchy(poisson_matrix, coarsening, n_levels))
        rhs = torch.ones(poisson_matrix.shape[0], dtype=poisson_matrix.dtype)

        assert cycle.apply(prepared, rhs).shape == rhs.shape

    def test_single_level_hierarchy_is_just_the_coarsest_level(
        self, poisson_matrix: torch.Tensor, coarsening: AggregationCoarsening
    ) -> None:
        hierarchy = build_hierarchy(poisson_matrix, coarsening, 1)

        assert hierarchy.fine == ()
        assert hierarchy.coarsest.matrix is poisson_matrix

    def test_assemble_requires_one_transfer_per_fine_level(self, built: MultigridHierarchy) -> None:
        matrices = [level.matrix for level in built.levels]
        transfers = [level.transfer for level in built.fine]

        assembled = assemble_hierarchy(matrices, transfers)
        assert all(
            a.matrix is b.matrix for a, b in zip(assembled.levels, built.levels, strict=True)
        )
        assert all(
            a.transfer is b.transfer for a, b in zip(assembled.fine, built.fine, strict=True)
        )
        with pytest.raises(ValueError, match="transfers"):
            assemble_hierarchy(matrices, transfers[:-1])
