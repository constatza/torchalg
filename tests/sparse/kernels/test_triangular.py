"""Tests for ``torchalg.sparse.triangular``."""

from __future__ import annotations

from typing import Literal

import pytest
import torch

from torchalg.sparse.kernels.triangular import (
    LibraryTriangularSolve,
    PreparedTriangularSolve,
    _device_dependency_schedule,
    level_schedule,
    prepare_triangular_solve,
)
from torchalg.utils.csr_index import compact_csr_indices


@pytest.fixture
def diagonal_csr(torch_dtype: torch.dtype) -> torch.Tensor:
    """Return a diagonal CSR matrix whose rows are all independent."""
    return torch.eye(5, dtype=torch_dtype).to_sparse_csr()


@pytest.fixture
def empty_csr(torch_dtype: torch.dtype) -> torch.Tensor:
    """Return the empty square CSR matrix."""
    return torch.empty((0, 0), dtype=torch_dtype).to_sparse_csr()


class TestLevelScheduleAndTriangularSolve:
    """Forward/backward level-scheduled solves match a direct dense solve."""

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_matches_dense_triangular_solve_poisson_1d(
        self,
        poisson_1d_dense: torch.Tensor,
        poisson_1d_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        """Matches ``torch.linalg.solve_triangular`` on the 1D Poisson fixture."""
        torch.manual_seed(42)
        target = torch.randn(poisson_1d_dense.shape[0], dtype=poisson_1d_dense.dtype)

        actual = PreparedTriangularSolve(poisson_1d_csr, direction).solve(target)

        triangle = (
            torch.tril(poisson_1d_dense) if direction == "forward" else torch.triu(poisson_1d_dense)
        )
        expected = torch.linalg.solve_triangular(
            triangle, target.unsqueeze(1), upper=(direction == "backward")
        ).squeeze(1)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_matches_dense_triangular_solve_poisson_2d(
        self,
        poisson_2d_dense: torch.Tensor,
        poisson_2d_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        """Matches dense triangular solve on the 2D (multi-row-per-level) fixture."""
        torch.manual_seed(42)
        target = torch.randn(poisson_2d_dense.shape[0], dtype=poisson_2d_dense.dtype)

        actual = PreparedTriangularSolve(poisson_2d_csr, direction).solve(target)

        triangle = (
            torch.tril(poisson_2d_dense) if direction == "forward" else torch.triu(poisson_2d_dense)
        )
        expected = torch.linalg.solve_triangular(
            triangle, target.unsqueeze(1), upper=(direction == "backward")
        ).squeeze(1)
        torch.testing.assert_close(actual, expected)

    def test_rejects_non_csr_layout(self, poisson_1d_dense: torch.Tensor) -> None:
        """Dense (strided) input is rejected by both functions, not silently misread."""
        with pytest.raises(ValueError, match="sparse CSR"):
            level_schedule(poisson_1d_dense)
        with pytest.raises(ValueError, match="sparse CSR"):
            PreparedTriangularSolve(poisson_1d_dense, "forward")

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_diagonal_matrix_has_one_level(
        self,
        diagonal_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        """All rows of a diagonal matrix belong to the same level."""
        schedule = level_schedule(diagonal_csr, direction=direction)

        torch.testing.assert_close(schedule.row_order, torch.arange(5))
        torch.testing.assert_close(schedule.level_sizes, torch.tensor([5]))

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_empty_matrix_has_empty_schedule(
        self,
        empty_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        """The empty matrix has neither scheduled rows nor levels."""
        schedule = level_schedule(empty_csr, direction=direction)

        assert schedule.row_order.numel() == 0
        assert schedule.level_sizes.numel() == 0

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_every_dependency_precedes_its_row(
        self,
        poisson_2d_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        """Every triangular dependency is assigned to an earlier level."""
        schedule = level_schedule(poisson_2d_csr, direction=direction)
        levels = torch.empty(poisson_2d_csr.shape[0], dtype=torch.int64)
        levels[schedule.row_order] = torch.repeat_interleave(
            torch.arange(len(schedule.level_sizes)), schedule.level_sizes
        )

        rows = torch.repeat_interleave(
            torch.arange(poisson_2d_csr.shape[0]),
            poisson_2d_csr.crow_indices()[1:] - poisson_2d_csr.crow_indices()[:-1],
        )
        cols = poisson_2d_csr.col_indices()
        dependency = cols < rows if direction == "forward" else cols > rows

        assert bool((levels[cols[dependency]] < levels[rows[dependency]]).all())

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_wavefront_schedule_matches_cpu_recurrence(
        self,
        poisson_2d_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        """The accelerator wavefront algorithm preserves exact schedule semantics."""
        rows = torch.repeat_interleave(
            torch.arange(poisson_2d_csr.shape[0]),
            poisson_2d_csr.crow_indices()[1:] - poisson_2d_csr.crow_indices()[:-1],
        )
        cols = poisson_2d_csr.col_indices()
        dependency = cols < rows if direction == "forward" else cols > rows

        expected = level_schedule(poisson_2d_csr, direction=direction)
        actual = _device_dependency_schedule(
            rows[dependency], cols[dependency], poisson_2d_csr.shape[0]
        )

        torch.testing.assert_close(actual.row_order, expected.row_order)
        torch.testing.assert_close(actual.level_sizes, expected.level_sizes)

    def test_zero_diagonal_row_freezes_to_target(self, torch_dtype: torch.dtype) -> None:
        """A structurally-zero diagonal entry freezes that row to ``target`` instead of dividing."""
        dense = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 1.0, 3.0]], dtype=torch_dtype)
        matrix = dense.to_sparse_csr()
        target = torch.tensor([5.0, 1.0, 1.0], dtype=torch_dtype)

        actual = PreparedTriangularSolve(matrix, "forward").solve(target)

        assert actual[0] == target[0]

    def test_backward_schedule_is_not_reversed_forward_schedule(
        self, torch_dtype: torch.dtype
    ) -> None:
        """Pinned regression: a reversed forward schedule is not a valid backward schedule.

        Symmetric edges (0,1), (1,3), (2,3) on a 4-node DAG: the forward
        schedule is ``[0, 1, 0, 2]``; the "reversed forward" shortcut would
        guess backward levels ``max(forward) - forward = [2, 1, 2, 0]``, but
        the true, independently-computed backward schedule is ``[2, 1, 1,
        0]`` (node 2's only path to a sink is the short one through node 3).
        """
        n = 4
        dense = torch.zeros((n, n), dtype=torch_dtype)
        dense[0, 0] = dense[1, 1] = dense[2, 2] = dense[3, 3] = 1.0
        dense[1, 0] = dense[0, 1] = 1.0
        dense[3, 1] = dense[1, 3] = 1.0
        dense[3, 2] = dense[2, 3] = 1.0
        matrix = dense.to_sparse_csr()

        forward_schedule = level_schedule(matrix, direction="forward")
        backward_schedule = level_schedule(matrix, direction="backward")

        forward_level = torch.empty(n, dtype=torch.int64)
        forward_level[forward_schedule.row_order] = torch.repeat_interleave(
            torch.arange(len(forward_schedule.level_sizes)), forward_schedule.level_sizes
        )
        backward_level = torch.empty(n, dtype=torch.int64)
        backward_level[backward_schedule.row_order] = torch.repeat_interleave(
            torch.arange(len(backward_schedule.level_sizes)), backward_schedule.level_sizes
        )

        reversed_forward_guess = int(forward_level.max()) - forward_level
        assert not torch.equal(backward_level, reversed_forward_guess)
        torch.testing.assert_close(backward_level, torch.tensor([2, 1, 1, 0]))

        torch.manual_seed(42)
        target = torch.randn(n, dtype=torch_dtype)
        actual = PreparedTriangularSolve(matrix, "backward").solve(target)
        expected = torch.linalg.solve_triangular(
            torch.triu(dense), target.unsqueeze(1), upper=True
        ).squeeze(1)
        torch.testing.assert_close(actual, expected)

    def test_differentiable_through_values_and_target(self, torch_dtype: torch.dtype) -> None:
        """Gradients flow from the solve output back to CSR ``values`` and to ``target``."""
        dense = torch.tensor([[2.0, 0.0], [1.0, 3.0]], dtype=torch_dtype)
        matrix = dense.to_sparse_csr()
        values = matrix.values().clone().requires_grad_(True)
        matrix = torch.sparse_csr_tensor(
            matrix.crow_indices(),
            matrix.col_indices(),
            values,
            size=matrix.shape,
            check_invariants=False,
        )
        target = torch.tensor([4.0, 5.0], dtype=torch_dtype, requires_grad=True)

        result = PreparedTriangularSolve(matrix, "forward").solve(target)
        result.sum().backward()

        assert values.grad is not None
        assert target.grad is not None


class TestTriangularSolveBatchedColumns:
    """``triangular_solve`` on ``(n, k)`` targets matches the looped ``(n,)`` calls."""

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_matches_looped_unbatched_columns(
        self,
        poisson_1d_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        """Each column of a batched solve matches an independent unbatched solve."""
        torch.manual_seed(42)
        n = poisson_1d_csr.shape[0]
        k = 3
        target = torch.randn(n, k, dtype=poisson_1d_csr.dtype)

        batched = PreparedTriangularSolve(poisson_1d_csr, direction).solve(target)

        for col in range(k):
            expected = PreparedTriangularSolve(poisson_1d_csr, direction).solve(target[:, col])
            torch.testing.assert_close(batched[:, col], expected)


class TestPreparedTriangularSolveReuse:
    """All matrix-dependent work is done when the solve is prepared, never per solve."""

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_solve_does_not_rebuild_structure(
        self,
        poisson_2d_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import torchalg.sparse.kernels.triangular as kernel

        prepared = PreparedTriangularSolve(poisson_2d_csr, direction)
        target = torch.ones(poisson_2d_csr.shape[0], dtype=poisson_2d_csr.dtype)
        first = prepared.solve(target)

        def forbidden(*args: object, **kwargs: object) -> None:
            raise AssertionError("structure must be built at construction")

        monkeypatch.setattr(kernel, "level_schedule", forbidden)
        monkeypatch.setattr(kernel, "_expand_row_index", forbidden)

        torch.testing.assert_close(prepared.solve(target), first)

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_precomputed_schedule_and_row_index_are_accepted(
        self,
        poisson_2d_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        from torchalg.sparse.kernels.triangular import _expand_row_index

        target = torch.linspace(1.0, 2.0, poisson_2d_csr.shape[0], dtype=poisson_2d_csr.dtype)
        reference = PreparedTriangularSolve(poisson_2d_csr, direction).solve(target)
        shared = PreparedTriangularSolve(
            poisson_2d_csr,
            direction,
            schedule=level_schedule(poisson_2d_csr, direction=direction),
            row_index=_expand_row_index(poisson_2d_csr),
        )

        torch.testing.assert_close(shared.solve(target), reference)

    def test_inactive_rows_freeze_to_current_value(self, poisson_1d_csr: torch.Tensor) -> None:
        n = poisson_1d_csr.shape[0]
        prepared = PreparedTriangularSolve(poisson_1d_csr, "forward")
        target = torch.ones(n, dtype=poisson_1d_csr.dtype)
        current = torch.full((n,), 7.0, dtype=poisson_1d_csr.dtype)
        active = torch.arange(n) % 2 == 0

        result = prepared.solve(target, active=active, current=current)

        assert torch.equal(result[~active], current[~active])

    def test_inactive_rows_without_current_are_rejected(self, poisson_1d_csr: torch.Tensor) -> None:
        n = poisson_1d_csr.shape[0]
        prepared = PreparedTriangularSolve(poisson_1d_csr, "forward")

        with pytest.raises(ValueError, match="current is required"):
            prepared.solve(
                torch.ones(n, dtype=poisson_1d_csr.dtype), active=torch.zeros(n, dtype=torch.bool)
            )


@pytest.fixture
def zero_pivot_csr(torch_dtype: torch.dtype) -> torch.Tensor:
    """Lower-triangular CSR matrix whose first diagonal entry is zero."""
    dense = torch.tensor([[0.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.0, 1.0, 3.0]], dtype=torch_dtype)
    return dense.to_sparse_csr()


@pytest.fixture(params=[(), (3,)], ids=["vector", "block"])
def poisson_2d_target(
    request: pytest.FixtureRequest, poisson_2d_csr: torch.Tensor, test_seed: int
) -> torch.Tensor:
    """Seeded right-hand side ``(n,)`` or ``(n, 3)`` for ``poisson_2d_csr``."""
    generator = torch.Generator().manual_seed(test_seed)
    shape = (poisson_2d_csr.shape[0], *request.param)
    return torch.randn(shape, dtype=poisson_2d_csr.dtype, generator=generator)


class TestPrepareTriangularSolve:
    """The library (``torch.triangular_solve``) path equals the level-scheduled oracle."""

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_cpu_selects_library_solve(
        self, poisson_2d_csr: torch.Tensor, direction: Literal["forward", "backward"]
    ) -> None:
        assert isinstance(
            prepare_triangular_solve(poisson_2d_csr, direction), LibraryTriangularSolve
        )

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_library_solve_matches_level_scheduled(
        self,
        poisson_2d_csr: torch.Tensor,
        poisson_2d_target: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        expected = PreparedTriangularSolve(poisson_2d_csr, direction).solve(poisson_2d_target)

        actual = LibraryTriangularSolve(poisson_2d_csr, direction).solve(poisson_2d_target)

        assert actual.shape == poisson_2d_target.shape
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-14)

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_library_solve_accepts_a_strided_column_view(
        self,
        poisson_2d_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        """A column of a row-major block is a strided 1-D target and must solve like a copy."""
        block = torch.linspace(1.0, 2.0, poisson_2d_csr.shape[0] * 3, dtype=poisson_2d_csr.dtype)
        block = block.reshape(-1, 3)
        solver = LibraryTriangularSolve(poisson_2d_csr, direction)

        actual = solver.solve(block[:, 1])

        torch.testing.assert_close(actual, solver.solve(block[:, 1].contiguous()))

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    @pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
    def test_library_triangle_keeps_one_index_dtype(
        self,
        poisson_2d_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
        index_dtype: torch.dtype,
    ) -> None:
        """Both CSR index arrays share the operand's width, so an int32 operand is never mixed."""
        operand = (
            compact_csr_indices(poisson_2d_csr) if index_dtype == torch.int32 else poisson_2d_csr
        )

        triangle = LibraryTriangularSolve(operand, direction).triangle

        assert triangle.crow_indices().dtype == triangle.col_indices().dtype == index_dtype

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_int32_operand_solves_like_int64(
        self,
        poisson_2d_csr: torch.Tensor,
        poisson_2d_target: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        narrow = compact_csr_indices(poisson_2d_csr)

        for solver in (LibraryTriangularSolve, PreparedTriangularSolve):
            assert torch.equal(
                solver(narrow, direction).solve(poisson_2d_target),
                solver(poisson_2d_csr, direction).solve(poisson_2d_target),
            )

    def test_level_scheduled_gather_index_is_int64_for_an_int32_operand(
        self, poisson_2d_csr: torch.Tensor
    ) -> None:
        """int64 gathers measured faster than int32 ones, so the per-solve index is widened."""
        solver = PreparedTriangularSolve(compact_csr_indices(poisson_2d_csr), "forward")

        assert solver.entry_col.dtype == torch.int64

    def test_unregistered_device_type_uses_level_scheduled(
        self, poisson_2d_csr: torch.Tensor, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import torchalg.sparse.kernels.triangular as kernel

        monkeypatch.setattr(kernel, "TRIANGULAR_SOLVER_BY_DEVICE", {})

        solver = prepare_triangular_solve(poisson_2d_csr, "forward")

        assert isinstance(solver, PreparedTriangularSolve)

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_unregistered_device_type_schedules_by_wavefront(
        self,
        poisson_2d_csr: torch.Tensor,
        direction: Literal["forward", "backward"],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import torchalg.sparse.kernels.triangular as kernel

        expected = level_schedule(poisson_2d_csr, direction=direction)
        monkeypatch.setattr(kernel, "LEVEL_SCHEDULER_BY_DEVICE", {})

        actual = level_schedule(poisson_2d_csr, direction=direction)

        assert torch.equal(actual.level_sizes, expected.level_sizes)
        assert torch.equal(torch.sort(actual.row_order).values, torch.arange(len(actual.row_order)))

    def test_zero_pivot_falls_back_to_level_scheduled(self, zero_pivot_csr: torch.Tensor) -> None:
        solver = prepare_triangular_solve(zero_pivot_csr, "forward")

        assert isinstance(solver, PreparedTriangularSolve)


@pytest.fixture
def prepared_solve_builds(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count ``PreparedTriangularSolve`` constructions made by the kernel module."""
    import torchalg.sparse.kernels.triangular as kernel

    builds: list[int] = []

    class CountingPreparedSolve(PreparedTriangularSolve):
        def __init__(self, *args: object, **kwargs: object) -> None:
            builds.append(1)
            super().__init__(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(kernel, "PreparedTriangularSolve", CountingPreparedSolve)
    return builds


@pytest.fixture
def differentiable_csr(poisson_2d_csr: torch.Tensor) -> torch.Tensor:
    """``poisson_2d_csr`` whose stored values require grad."""
    return torch.sparse_csr_tensor(
        poisson_2d_csr.crow_indices(),
        poisson_2d_csr.col_indices(),
        poisson_2d_csr.values().clone().requires_grad_(True),
        poisson_2d_csr.shape,
        check_invariants=False,
    )


class TestLibraryTriangularSolveTrackedOperand:
    """A tracked operand (off contract) goes through the level-scheduled torch solve."""

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_level_scheduled_solve_is_built_once_for_a_constant_triangle(
        self,
        poisson_2d_csr: torch.Tensor,
        poisson_2d_target: torch.Tensor,
        direction: Literal["forward", "backward"],
        prepared_solve_builds: list[int],
    ) -> None:
        solver = LibraryTriangularSolve(poisson_2d_csr, direction)

        for _ in range(2):
            solver.solve(poisson_2d_target.clone().requires_grad_(True))

        assert len(prepared_solve_builds) == 1

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_cached_level_scheduled_gradients_match_level_scheduled(
        self,
        poisson_2d_csr: torch.Tensor,
        poisson_2d_target: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        solver = LibraryTriangularSolve(poisson_2d_csr, direction)
        oracle = PreparedTriangularSolve(poisson_2d_csr, direction)
        expected_target = poisson_2d_target.clone().requires_grad_(True)
        oracle.solve(expected_target).square().sum().backward()
        expected = expected_target.grad
        assert expected is not None

        for _ in range(2):
            target = poisson_2d_target.clone().requires_grad_(True)
            solver.solve(target).square().sum().backward()

            assert target.grad is not None
            assert torch.equal(target.grad, expected)

    def test_level_scheduled_solve_is_rebuilt_per_call_for_a_differentiable_triangle(
        self, differentiable_csr: torch.Tensor, prepared_solve_builds: list[int]
    ) -> None:
        """The graph to ``values`` is captured at construction, so each call needs its own."""
        solver = LibraryTriangularSolve(differentiable_csr, "forward")
        target = torch.ones(differentiable_csr.shape[0], dtype=differentiable_csr.dtype)

        for _ in range(2):
            assert solver.solve(target).requires_grad

        assert len(prepared_solve_builds) == 2


@pytest.fixture
def identity_rows(poisson_2d_csr: torch.Tensor) -> torch.Tensor:
    """Boolean mask of the ``poisson_2d_csr`` rows replaced by identity rows."""
    frozen = torch.zeros(poisson_2d_csr.shape[0], dtype=torch.bool)
    frozen[torch.tensor([1, 4, 8])] = True
    return frozen


class TestWithIdentityRows:
    """``with_identity_rows`` solves the triangle whose masked rows are identity rows."""

    @pytest.mark.parametrize("solver_class", [LibraryTriangularSolve, PreparedTriangularSolve])
    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_matches_dense_identity_row_triangle(
        self,
        solver_class: type[LibraryTriangularSolve | PreparedTriangularSolve],
        poisson_2d_csr: torch.Tensor,
        poisson_2d_target: torch.Tensor,
        identity_rows: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        dense = poisson_2d_csr.to_dense()
        triangle = torch.tril(dense) if direction == "forward" else torch.triu(dense)
        triangle[identity_rows] = torch.eye(dense.shape[0], dtype=dense.dtype)[identity_rows]
        column = poisson_2d_target.reshape(dense.shape[0], -1)
        expected = torch.linalg.solve_triangular(
            triangle, column, upper=direction == "backward"
        ).reshape(poisson_2d_target.shape)

        solver = solver_class(poisson_2d_csr, direction).with_identity_rows(identity_rows)

        torch.testing.assert_close(
            solver.solve(poisson_2d_target), expected, rtol=1e-12, atol=1e-14
        )

    @pytest.mark.parametrize("direction", ["forward", "backward"])
    def test_library_variant_shares_the_triangle_pattern_and_keeps_the_original(
        self,
        poisson_2d_csr: torch.Tensor,
        identity_rows: torch.Tensor,
        direction: Literal["forward", "backward"],
    ) -> None:
        solver = LibraryTriangularSolve(poisson_2d_csr, direction)
        original_values = solver.triangle.values().clone()

        masked = solver.with_identity_rows(identity_rows).triangle

        assert masked.crow_indices().data_ptr() == solver.triangle.crow_indices().data_ptr()
        assert masked.col_indices().data_ptr() == solver.triangle.col_indices().data_ptr()
        assert torch.equal(solver.triangle.values(), original_values)
