"""Tests for AMG preconditioner components.

Ported from the reference (``dl-experiments``'s
``tests/solver/preconditioners/implementations/test_amg.py``), adapted from
numpy to torch tensors, using the shared ``poisson_1d``/``poisson_rhs``/
``small_spd_amg``/``zero_iteration_context`` fixtures
(``tests/solver/preconditioners/conftest.py``,
``tests/conftest.py::poisson_1d_factory``) instead of inline construction.

Deviations from the reference:
    - ``TestAMGConfigParsing`` (TOML/Pydantic config parsing) is not ported:
      the TOML-driven preconditioner factory is an explicit scope trim - not part of this migration.
    - ``TestNeuralPreconditionerFallback`` is not ported here: it exercises
      ``NeuralPreconditioner``/``ExtraInputPredictorPort``, which land in
      Stage 7 (``ports.py``/``neural.py``), not Stage 5.
    - Tests requiring a solver (``flexible_cg``) are active now that the
      solver stage has landed.
    - ``TestNeuralStubs`` is new (the reference has no test for these two
      stubs at all): a small regression suite confirming
      ``NeuralCoarseningStrategy``/``NeuralTransferOperator`` are ported
      as-is and stay a deliberate, tracked gap rather than silently rotting.
    - Class/fixture names follow the Stage 5 renames documented in
      ``implementations/amg/__init__.py``: ``SparseAggregationCoarsening`` ->
      ``AggregationCoarsening``, ``SparseTransferOperator`` ->
      ``DenseTransferOperator``.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg.multigrid import KCycle, PreparedCoarsestLevel, PreparedHierarchy
from torchalg.preconditioners.base import PreconditionerContext, PreconditionerNotReadyError
from torchalg.preconditioners.implementations import AMGPreconditioner, Identity
from torchalg.preconditioners.implementations.amg import (
    AggregationCoarsening,
    DenseTransferOperator,
    JacobiSmoother,
    MultigridSmoother,
    NeuralCoarseningStrategy,
    NeuralTransferOperator,
    SmootherBase,
    TargetDimensionCoarsening,
    VCycle,
    WCycle,
    vcycle_amg,
    wcycle_amg,
)
from torchalg.preconditioners.implementations.amg._aggregation import (
    piecewise_constant_prolongation,
    standard_aggregation,
    strength_of_connection,
    strength_ratios,
    strong_at,
)
from torchalg.preconditioners.implementations.jacobi import JacobiPreconditioner
from torchalg.preconditioners.ports import ExtraInputPredictorPort

# ---------------------------------------------------------------------------
# Fixtures (AMG-specific: transfer, presets)
# ---------------------------------------------------------------------------


@pytest.fixture
def amg_preconditioner(poisson_1d: torch.Tensor) -> AMGPreconditioner:
    """Classical AMGPreconditioner on the 1D Poisson matrix.

    Args:
        poisson_1d: 20x20 Poisson matrix fixture.

    Returns:
        AMGPreconditioner instance with VCycle + JacobiSmoother.
    """
    precond = AMGPreconditioner(
        coarsening=AggregationCoarsening(),
        cycle=VCycle(smoother=JacobiSmoother()),
        n_levels=2,
    )
    precond.setup(poisson_1d)
    return precond


@pytest.fixture
def dense_transfer(torch_dtype: torch.dtype) -> DenseTransferOperator:
    """2:1 aggregation transfer operator (8 fine -> 4 coarse).

    Returns:
        DenseTransferOperator with piecewise-constant dense P.
    """
    rows = torch.arange(8)
    cols = rows // 2
    P = torch.zeros(8, 4, dtype=torch_dtype)
    P[rows, cols] = 1.0
    return DenseTransferOperator(P)


def test_generic_amg_string_does_not_special_case_coarsening_type(
    amg_preconditioner: AMGPreconditioner,
) -> None:
    """The generic engine formats every structural coarsening uniformly."""
    assert str(amg_preconditioner).startswith("AMG(n_levels=2, AggregationCoarsening(")


@pytest.fixture(
    params=[
        pytest.param("vcycle_amg", id="vcycle_amg"),
        pytest.param("wcycle_amg", id="wcycle_amg"),
    ]
)
def amg_preset_class(request: pytest.FixtureRequest) -> Callable[..., AMGPreconditioner]:
    """Parametrize tests over both preset AMG variant factory functions.

    Args:
        request: Pytest fixture request carrying the factory name.

    Returns:
        The preset AMG factory function (``vcycle_amg`` or ``wcycle_amg``),
        both of which return a plain ``AMGPreconditioner``.
    """
    return {"vcycle_amg": vcycle_amg, "wcycle_amg": wcycle_amg}[request.param]


# ---------------------------------------------------------------------------
# JacobiSmoother
# ---------------------------------------------------------------------------


class TestJacobiSmoother:
    def test_reduces_residual(self, small_spd_amg: torch.Tensor) -> None:
        """Smoothing should reduce the residual norm."""
        smoother = JacobiSmoother(omega=0.67)
        rhs = torch.ones(6, dtype=small_spd_amg.dtype)
        x = torch.zeros(6, dtype=small_spd_amg.dtype)
        x_smooth = smoother.prepare(small_spd_amg).smooth(rhs, x, steps=5)
        r_before = torch.linalg.norm(rhs - small_spd_amg @ x)
        r_after = torch.linalg.norm(rhs - small_spd_amg @ x_smooth)
        assert r_after < r_before

    def test_output_shape(self, small_spd_amg: torch.Tensor) -> None:
        """Output shape must match input shape."""
        smoother = JacobiSmoother()
        rhs = torch.ones(6, dtype=small_spd_amg.dtype)
        x = smoother.prepare(small_spd_amg).smooth(
            rhs, torch.zeros(6, dtype=small_spd_amg.dtype), steps=1
        )
        assert x.shape == (6,)

    def test_zero_steps_returns_the_iterate_unchanged(self, small_spd_amg: torch.Tensor) -> None:
        """Zero smoothing steps should return the initial iterate unchanged."""
        smoother = JacobiSmoother()
        x0 = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=small_spd_amg.dtype)
        rhs = torch.ones(6, dtype=small_spd_amg.dtype)
        x = smoother.prepare(small_spd_amg).smooth(rhs, x0, steps=0)
        torch.testing.assert_close(x, x0)


# ---------------------------------------------------------------------------
# DenseTransferOperator
# ---------------------------------------------------------------------------


class TestDenseTransferOperator:
    def test_prolongate_shape(self, dense_transfer: DenseTransferOperator) -> None:
        """Prolongate maps coarse (4) -> fine (8)."""
        coarse = torch.ones(4, dtype=torch.float64)
        fine = dense_transfer.prolongate(coarse)
        assert fine.shape == (8,)

    def test_restrict_shape(self, dense_transfer: DenseTransferOperator) -> None:
        """Restrict maps fine (8) -> coarse (4)."""
        fine = torch.ones(8, dtype=torch.float64)
        coarse = dense_transfer.restrict(fine)
        assert coarse.shape == (4,)

    def test_restrict_prolongate_consistency(self, dense_transfer: DenseTransferOperator) -> None:
        """Restriction should be Galerkin: R = P^T, so restrict(ones) sums pairs."""
        fine = torch.ones(8, dtype=torch.float64)
        coarse = dense_transfer.restrict(fine)
        # Each coarse dof aggregates 2 fine dofs -> sum = 2
        torch.testing.assert_close(coarse, torch.full((4,), 2.0, dtype=torch.float64))


# ---------------------------------------------------------------------------
# standard_aggregation (VMB96 three-pass)
# ---------------------------------------------------------------------------


class TestStrengthRatios:
    """`strong_at(strength_ratios(A), theta)` is `strength_of_connection(A, theta)`."""

    @pytest.mark.parametrize("theta", [0.0, 0.25, 0.5, 0.51, 0.99])
    def test_thresholding_the_ratios_matches_strength_of_connection(
        self, soft_inclusion_2d_stiffness: torch.Tensor, theta: float
    ) -> None:
        matrix = soft_inclusion_2d_stiffness.clone()
        matrix[3, :] = 0.0  # a dead row: zero diagonal and no stored couplings
        matrix[:, 3] = 0.0

        ratios = strength_ratios(matrix)

        assert torch.equal(strong_at(ratios, theta), strength_of_connection(matrix, theta))


class TestStandardAggregation:
    """Cross-validated against the compiled PyAMG library's ``standard_aggregation``
    (``amg_core::standard_aggregation``, transliterated verbatim in
    ``_aggregation.py``): 500 random symmetric strength graphs (n=3..40, varying
    density) matched exactly during development.
    """

    def test_matches_pyamg_reference_grouping_on_poisson_1d(self, poisson_1d: torch.Tensor) -> None:
        """20-node 1D Poisson chain, theta=0.25: boundary pair + six interior triples.

        Hand-verified against ``pyamg.aggregation.aggregate.standard_aggregation``
        on the identical strength graph: aggregates are
        ``{0,1},{2,3,4},{5,6,7},{8,9,10},{11,12,13},{14,15,16},{17,18,19}``
        (boundary nodes have degree 1 so their seed only sweeps one neighbor;
        interior seeds sweep two, forming triples).
        """
        strength = strength_of_connection(poisson_1d, theta=0.25)
        aggregate = standard_aggregation(strength)

        expected_groups = [
            {0, 1},
            {2, 3, 4},
            {5, 6, 7},
            {8, 9, 10},
            {11, 12, 13},
            {14, 15, 16},
            {17, 18, 19},
        ]
        assert aggregate.min() >= 0, "no isolated nodes expected on a connected chain"
        assert int(aggregate.max()) + 1 == len(expected_groups)
        for expected_group in expected_groups:
            aggregate_ids = {int(aggregate[node]) for node in expected_group}
            assert len(aggregate_ids) == 1, f"{expected_group} split across aggregates"
        # every expected group maps to a distinct aggregate id
        assert len({int(aggregate[next(iter(g))]) for g in expected_groups}) == len(expected_groups)

    def test_isolated_node_excluded_not_wrapped_to_last_column(
        self, torch_dtype: torch.dtype
    ) -> None:
        """A node with zero strong connections gets -1 (PyAMG convention), not 0."""
        strength = torch.zeros((3, 3), dtype=torch.bool)
        strength[1, 2] = strength[2, 1] = True  # nodes 1-2 connected, node 0 isolated

        aggregate = standard_aggregation(strength)

        assert int(aggregate[0]) == -1
        assert int(aggregate[1]) == int(aggregate[2])
        assert int(aggregate[1]) >= 0

        prolongation = piecewise_constant_prolongation(aggregate, dtype=torch_dtype)
        assert prolongation.shape == (3, 1)
        torch.testing.assert_close(
            prolongation[0], torch.zeros(1, dtype=torch_dtype)
        )  # isolated node: all-zero row, not a wrapped -1 index into the last column
        torch.testing.assert_close(prolongation[1], prolongation[2])

    @pytest.mark.parametrize("n_nodes", [0, 3])
    def test_no_assigned_node_raises_a_clear_error(
        self, n_nodes: int, torch_dtype: torch.dtype
    ) -> None:
        """Every node isolated (or no node at all) has no coarse space: fail loudly, not in ``max()``."""
        aggregate = torch.full((n_nodes,), -1, dtype=torch.long)

        with pytest.raises(ValueError, match="no strong connections"):
            piecewise_constant_prolongation(aggregate, dtype=torch_dtype)

    def test_uses_a_bounded_number_of_host_syncs_not_one_per_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Neighbor-list construction must not block once per row.

        The regression this guards against: building `neighbor_lists` via
        `torch.nonzero(strength[i], ...).tolist()` inside a `for i in
        range(n)` loop forces one device->host sync per row - on CUDA, `n`
        blocking round trips before the (inherently sequential) three-pass
        algorithm even starts, which is what made AMG setup with a dense,
        low-`theta` strength graph stall in practice. `.tolist()` calls
        must stay bounded independent of `n`, not scale with it.
        """
        n = 50
        strength = torch.zeros((n, n), dtype=torch.bool)
        for i in range(n - 1):
            strength[i, i + 1] = strength[i + 1, i] = True

        call_count = 0
        original_tolist = torch.Tensor.tolist

        def counting_tolist(tensor: torch.Tensor) -> list:
            nonlocal call_count
            call_count += 1
            return original_tolist(tensor)

        monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
        standard_aggregation(strength)

        assert call_count <= 2, (
            f"expected O(1) host syncs building neighbor lists, got {call_count} "
            f"for n={n} nodes - one-per-row indicates the O(n) sync regression"
        )


# ---------------------------------------------------------------------------
# AggregationCoarsening
# ---------------------------------------------------------------------------


class TestAggregationCoarsening:
    def test_returns_smaller_matrix(self, poisson_1d: torch.Tensor) -> None:
        """Coarse matrix must have fewer dofs than fine matrix."""
        a_c, _ = AggregationCoarsening().build_transfer(poisson_1d)
        assert a_c.shape[0] < poisson_1d.shape[0]

    def test_coarse_matrix_spd(self, poisson_1d: torch.Tensor) -> None:
        """Galerkin coarse matrix (P^T A P) must be SPD for SPD fine matrix."""
        a_c, _ = AggregationCoarsening().build_transfer(poisson_1d)
        eigenvalues = torch.linalg.eigvalsh(a_c)
        assert torch.all(eigenvalues > 0)

    def test_transfer_shapes_consistent(self, poisson_1d: torch.Tensor) -> None:
        """Prolongate output (fine) and restrict output (coarse) sizes must match."""
        a_c, transfer = AggregationCoarsening().build_transfer(poisson_1d)
        n_fine = poisson_1d.shape[0]
        n_coarse = a_c.shape[0]
        assert transfer.prolongate(torch.ones(n_coarse, dtype=poisson_1d.dtype)).shape == (n_fine,)
        assert transfer.restrict(torch.ones(n_fine, dtype=poisson_1d.dtype)).shape == (n_coarse,)

    def test_theta_property_matches_constructor_arg(self) -> None:
        """`theta` property returns exactly what was passed to `__init__`."""
        coarsening = AggregationCoarsening(theta=0.37)
        assert coarsening.theta == 0.37

    def test_omega_property_is_none_when_left_to_auto_rule(self) -> None:
        """`omega` property is None when left unset, not a guessed default."""
        coarsening = AggregationCoarsening()
        assert coarsening.omega is None

    def test_str_includes_theta_and_omega(self) -> None:
        """`str()` reports both theta and a resolved/auto omega, never crashes."""
        coarsening = AggregationCoarsening(theta=0.25, omega=0.67)
        text = str(coarsening)
        assert "0.25" in text
        assert "0.67" in text

    def test_str_reports_auto_omega(self) -> None:
        """`str()` says 'auto' rather than fabricating a numeric omega."""
        coarsening = AggregationCoarsening()
        assert "auto" in str(coarsening)


# ---------------------------------------------------------------------------
# TargetDimensionCoarsening
# ---------------------------------------------------------------------------


class TestTargetDimensionCoarsening:
    """`poisson_1d` (20x20, uniform 1D stencil) has, under
    `standard_aggregation`'s three-pass algorithm, exactly two theta
    plateaus: c=7 (one boundary pair + six interior triples, see
    `TestStandardAggregation`) for theta in [0.01, 0.50], and c=0 (fully
    disconnected — every node isolated, no coarse level at all) for
    theta >= 0.51, since the chain's off-diagonal strength ratio is exactly
    0.5 everywhere. (Values were 10/20 under the old single-pass
    `greedy_aggregation`; the field-standard algorithm's neighbor-freeness
    safeguard changes the realized plateau.)
    """

    def test_search_computes_the_theta_independent_ratios_once(
        self, soft_inclusion_2d_stiffness: torch.Tensor, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every theta probe thresholds one shared ratio matrix instead of rebuilding it."""
        from torchalg.preconditioners.implementations.amg import coarsening as coarsening_module

        calls: list[int] = []
        original = coarsening_module.strength_ratios

        def counting(matrix: torch.Tensor) -> torch.Tensor:
            calls.append(1)
            return original(matrix)

        monkeypatch.setattr(coarsening_module, "strength_ratios", counting)
        coarsening = TargetDimensionCoarsening(
            target_coarse_dim=40, theta_min=0.01, theta_max=0.9, step=0.05, omega=0.67
        )

        coarsening.build_transfer(soft_inclusion_2d_stiffness)

        assert len(calls) == 1

    def test_returns_closest_achievable_coarse_dimension(self, poisson_1d: torch.Tensor) -> None:
        """Target within the connected plateau resolves to that plateau's realized dimension."""
        coarsening = TargetDimensionCoarsening(
            target_coarse_dim=10, theta_min=0.01, theta_max=0.5, step=0.01, omega=0.67
        )
        a_c, _ = coarsening.build_transfer(poisson_1d)
        assert a_c.shape[0] == 7

    def test_respects_theta_bounds_even_when_target_is_unreachable(
        self, poisson_1d: torch.Tensor
    ) -> None:
        """A target only reachable outside [theta_min, theta_max] still stays in-bounds."""
        coarsening = TargetDimensionCoarsening(
            target_coarse_dim=20, theta_min=0.01, theta_max=0.5, step=0.01, omega=0.67
        )
        a_c, _ = coarsening.build_transfer(poisson_1d)
        assert a_c.shape[0] == 7
        assert coarsening._theta is not None
        assert 0.01 <= coarsening._theta <= 0.5

    def test_caches_realized_theta_and_dimension_after_build(
        self, poisson_1d: torch.Tensor
    ) -> None:
        """Winning theta/dimension are readable afterward without rebuilding.

        Target 7 is exactly achievable (the connected plateau), unlike
        target 20: even scanning all the way to theta_max=0.99 (which
        reaches the fully-disconnected c=0 plateau) never gets closer to
        20 than c=7 does, so this target no longer doubles as an "exact
        match via full disconnection" case the way it did pre-fix.
        """
        coarsening = TargetDimensionCoarsening(
            target_coarse_dim=7, theta_min=0.01, theta_max=0.99, step=0.01, omega=0.67
        )
        assert coarsening._theta is None
        assert coarsening._realized_coarse_dim is None
        a_c, _ = coarsening.build_transfer(poisson_1d)
        assert coarsening._realized_coarse_dim == a_c.shape[0] == 7

    def test_cache_candidates_shares_full_builds_across_sibling_instances(
        self, poisson_1d: torch.Tensor, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`cache_candidates=True` reuses a full build across instances sharing (matrix, theta, omega).

        A caller commonly declares several `TargetDimensionCoarsening`
        instances against the same matrix (e.g. one per `target_coarse_dim`
        in a comparison sweep) - each instance's search may land on the
        same winning theta as another's, in which case the expensive full
        `AggregationCoarsening.build_transfer` (strength + aggregation +
        prolongation smoothing + Galerkin product) shouldn't be paid twice.
        """
        call_count = 0
        original_build_transfer = AggregationCoarsening.build_transfer

        def counting_build_transfer(self: AggregationCoarsening, A: torch.Tensor) -> object:
            nonlocal call_count
            call_count += 1
            return original_build_transfer(self, A)

        monkeypatch.setattr(AggregationCoarsening, "build_transfer", counting_build_transfer)

        first = TargetDimensionCoarsening(
            target_coarse_dim=7,
            theta_min=0.01,
            theta_max=0.5,
            step=0.01,
            omega=0.67,
            cache_candidates=True,
        )
        second = TargetDimensionCoarsening(
            target_coarse_dim=7,
            theta_min=0.01,
            theta_max=0.5,
            step=0.01,
            omega=0.67,
            cache_candidates=True,
        )

        first.build_transfer(poisson_1d)
        assert call_count == 1
        second.build_transfer(poisson_1d)
        assert call_count == 1, "second instance should reuse the first's cached full build"

    def test_transfer_shapes_consistent(self, poisson_1d: torch.Tensor) -> None:
        """Prolongate output (fine) and restrict output (coarse) sizes must match."""
        coarsening = TargetDimensionCoarsening(
            target_coarse_dim=7, theta_min=0.01, theta_max=0.5, step=0.01, omega=0.67
        )
        a_c, transfer = coarsening.build_transfer(poisson_1d)
        n_fine = poisson_1d.shape[0]
        n_coarse = a_c.shape[0]
        assert transfer.prolongate(torch.ones(n_coarse, dtype=poisson_1d.dtype)).shape == (n_fine,)
        assert transfer.restrict(torch.ones(n_fine, dtype=poisson_1d.dtype)).shape == (n_coarse,)

    def test_realized_dimension_is_not_monotonic_in_theta(
        self, soft_inclusion_2d_stiffness: torch.Tensor
    ) -> None:
        """Realized coarse dimension can *increase* as theta increases (genuine counterexample).

        This is the empirical justification for exhaustive grid search over
        bisection: on `soft_inclusion_2d_stiffness` (a heterogeneous 2D
        stiffness matrix with a soft circular inclusion - the class of
        matrix `TargetDimensionCoarsening` exists to serve), the realized
        dimension under `standard_aggregation` jumps from 6 (theta=0.01) to
        8 (theta=0.02) - non-monotonic, since stricter theta only ever
        shrinks the strength graph yet the aggregate count went up, not
        down or unchanged. `poisson_1d`'s flat stencil never exhibits this
        (see the class docstring's two-plateau structure); heterogeneity is
        what triggers the order-dependent seeding competition responsible.
        """
        dim_at_theta_001 = int(
            standard_aggregation(strength_of_connection(soft_inclusion_2d_stiffness, 0.01))
            .max()
            .item()
            + 1
        )
        dim_at_theta_002 = int(
            standard_aggregation(strength_of_connection(soft_inclusion_2d_stiffness, 0.02))
            .max()
            .item()
            + 1
        )
        assert dim_at_theta_001 == 6
        assert dim_at_theta_002 == 8
        assert dim_at_theta_002 > dim_at_theta_001, (
            "expected a non-monotonic increase in realized dimension as theta grows"
        )

    def test_target_coarse_dim_property_matches_constructor_arg(
        self, poisson_1d: torch.Tensor
    ) -> None:
        """`target_coarse_dim` property returns exactly what was passed to `__init__`."""
        coarsening = TargetDimensionCoarsening(
            target_coarse_dim=3, theta_min=0.05, theta_max=0.5, step=0.05
        )
        assert coarsening.target_coarse_dim == 3

    def test_realized_coarse_dim_matches_build_transfer(self, poisson_1d: torch.Tensor) -> None:
        """`realized_coarse_dim(A)` matches what `build_transfer(A)` produced."""
        coarsening = TargetDimensionCoarsening(
            target_coarse_dim=3, theta_min=0.05, theta_max=0.5, step=0.05
        )
        a_coarse, _ = coarsening.build_transfer(poisson_1d)
        assert coarsening.realized_coarse_dim(poisson_1d) == a_coarse.shape[0]

    def test_realized_coarse_dim_triggers_lazy_build(self, poisson_1d: torch.Tensor) -> None:
        """`realized_coarse_dim(A)` builds on demand if `build_transfer` was never called."""
        coarsening = TargetDimensionCoarsening(
            target_coarse_dim=3, theta_min=0.05, theta_max=0.5, step=0.05
        )
        dim = coarsening.realized_coarse_dim(poisson_1d)
        assert isinstance(dim, int)
        assert dim > 0

    def test_str_before_build_says_not_yet_built(self) -> None:
        """`str()` before any build reports the target without a realized dimension."""
        coarsening = TargetDimensionCoarsening(
            target_coarse_dim=3, theta_min=0.05, theta_max=0.5, step=0.05
        )
        assert "not yet built" in str(coarsening)

    def test_str_after_build_reports_realized_dim(self, poisson_1d: torch.Tensor) -> None:
        """`str()` after a build reports the realized coarse dimension."""
        coarsening = TargetDimensionCoarsening(
            target_coarse_dim=3, theta_min=0.05, theta_max=0.5, step=0.05
        )
        coarsening.build_transfer(poisson_1d)
        assert str(coarsening.realized_coarse_dim(poisson_1d)) in str(coarsening)


# ---------------------------------------------------------------------------
# VCycle
# ---------------------------------------------------------------------------


class TestVCycle:
    def test_output_shape(self, poisson_1d: torch.Tensor, poisson_rhs: torch.Tensor) -> None:
        """V-cycle output must match rhs shape."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
            n_levels=2,
        )
        precond.setup(poisson_1d)
        z = precond.apply(poisson_rhs)
        assert z.shape == poisson_rhs.shape

    def test_output_dtype_matches_input(
        self, poisson_1d: torch.Tensor, poisson_rhs: torch.Tensor
    ) -> None:
        """V-cycle output dtype must match the working dtype (no float64 hardcode)."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
        )
        precond.setup(poisson_1d)
        z = precond.apply(poisson_rhs)
        assert z.dtype == poisson_1d.dtype


# ---------------------------------------------------------------------------
# KCycle on blocks
# ---------------------------------------------------------------------------

_BLOCK_COLUMNS = 3


@pytest.fixture
def float32_k_cycle_amg(poisson_1d_factory: Callable[[int], torch.Tensor]) -> AMGPreconditioner:
    """Three-level K-cycle AMG over a float32 matrix: off the native contract, so torch runs it."""
    matrix = poisson_1d_factory(40).to(torch.float32)
    return AMGPreconditioner(
        coarsening=AggregationCoarsening(),
        cycle=KCycle(smoother=JacobiSmoother()),
        n_levels=3,
    ).setup(matrix)


@pytest.fixture
def float32_block(float32_k_cycle_amg: AMGPreconditioner) -> torch.Tensor:
    generator = torch.Generator().manual_seed(23)
    return torch.rand(40, _BLOCK_COLUMNS, generator=generator, dtype=torch.float32)


class TestKCycleBlock:
    def test_torch_block_apply_matches_column_applies(
        self, float32_k_cycle_amg: AMGPreconditioner, float32_block: torch.Tensor
    ) -> None:
        """Each column of an ``(n, k)`` torch K-cycle apply equals that column's ``(n,)`` apply."""
        got = float32_k_cycle_amg.apply(float32_block)
        assert got.shape == float32_block.shape
        for j in range(_BLOCK_COLUMNS):
            torch.testing.assert_close(
                got[:, j], float32_k_cycle_amg.apply(float32_block[:, j].contiguous())
            )


# ---------------------------------------------------------------------------
# AMGPreconditioner
# ---------------------------------------------------------------------------


class TestAMGPreconditioner:
    def test_apply_returns_correct_shape(
        self, amg_preconditioner: AMGPreconditioner, poisson_rhs: torch.Tensor
    ) -> None:
        """apply() output must match residual shape."""
        z = amg_preconditioner.apply(poisson_rhs)
        assert z.shape == poisson_rhs.shape

    def test_apply_accepts_context(
        self,
        amg_preconditioner: AMGPreconditioner,
        poisson_rhs: torch.Tensor,
        zero_iteration_context: PreconditionerContext,
    ) -> None:
        """apply() must accept PreconditionerContext without error."""
        z = amg_preconditioner.apply(poisson_rhs, zero_iteration_context)
        assert z.shape == poisson_rhs.shape

    def test_apply_before_setup_raises(self, poisson_1d: torch.Tensor) -> None:
        """``apply()`` before ``setup()`` must raise ``PreconditionerNotReadyError``."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
        )
        assert precond._hierarchy is None
        with pytest.raises(PreconditionerNotReadyError):
            precond.apply(torch.ones(poisson_1d.shape[0], dtype=poisson_1d.dtype))

    def test_setup_builds_hierarchy_once(self, poisson_1d: torch.Tensor) -> None:
        """``setup()`` builds the hierarchy; a later ``apply()`` does not rebuild it."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
        )
        precond.setup(poisson_1d)
        assert precond._hierarchy is not None
        hierarchy = precond._hierarchy
        precond.apply(torch.ones(poisson_1d.shape[0], dtype=poisson_1d.dtype))
        precond.apply(torch.ones(poisson_1d.shape[0], dtype=poisson_1d.dtype))
        assert precond._hierarchy is hierarchy

    def test_linear_requires_flexible_cg_false(self) -> None:
        """Classical AMG (linear=True) must not request FCG."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
            linear=True,
        )
        assert precond.requires_flexible_cg is False

    def test_nonlinear_requires_flexible_cg_true(self) -> None:
        """AMG with linear=False must request FCG (neural AMG case)."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
            linear=False,
        )
        assert precond.requires_flexible_cg is True

    def test_k_cycle_requires_flexible_cg_by_default(self) -> None:
        """The K-cycle is nonlinear: the cycle alone makes the preconditioner flexible."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=KCycle(smoother=JacobiSmoother()),
        )
        assert precond.requires_flexible_cg is True

    def test_extra_input_names_empty_for_classical(
        self, amg_preconditioner: AMGPreconditioner
    ) -> None:
        """Classical AMG needs no extra inputs."""
        assert amg_preconditioner.extra_input_names == ()

    def test_bind_inputs_noop_for_classical(
        self, amg_preconditioner: AMGPreconditioner, poisson_rhs: torch.Tensor
    ) -> None:
        """bind_inputs on classical AMG must not raise and must still work."""
        amg_preconditioner.bind_inputs(positions=torch.zeros(20, dtype=poisson_rhs.dtype))
        z = amg_preconditioner.apply(poisson_rhs)
        assert z.shape == poisson_rhs.shape

    def test_bind_inputs_does_not_invalidate_hierarchy_until_setup_reruns(
        self, poisson_1d: torch.Tensor
    ) -> None:
        """``bind_inputs`` no longer invalidates anything; only a fresh ``setup()`` rebuilds."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
        )
        precond.setup(poisson_1d)
        hierarchy = precond._hierarchy
        assert hierarchy is not None
        precond.bind_inputs()
        assert precond._hierarchy is hierarchy
        precond.setup(poisson_1d)
        assert precond._hierarchy is not None
        assert precond._hierarchy is not hierarchy

    def test_hierarchy_has_correct_n_levels(self, poisson_1d: torch.Tensor) -> None:
        """Built hierarchy must have exactly n_levels level entries."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
            n_levels=2,
        )
        precond.setup(poisson_1d)
        assert precond._hierarchy is not None
        assert len(precond._hierarchy.levels.levels) == 2

    def test_rejects_single_level_hierarchy(self) -> None:
        """AMG must have at least one coarse level; n_levels=1 is a direct solve."""
        with pytest.raises(ValueError, match="n_levels"):
            AMGPreconditioner(
                coarsening=AggregationCoarsening(),
                cycle=VCycle(smoother=JacobiSmoother()),
                n_levels=1,
            )

    def test_coarsest_level_is_a_prepared_coarsest_level(self, poisson_1d: torch.Tensor) -> None:
        """The last level carries the coarse solve, not a transfer."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
        )
        precond.setup(poisson_1d)
        assert precond._hierarchy is not None
        assert isinstance(precond._hierarchy.levels.levels[-1], PreparedCoarsestLevel)

    def test_move_keeps_the_prepared_hierarchy(self, poisson_1d: torch.Tensor) -> None:
        """``.to()`` moves the prepared hierarchy with the matrix instead of dropping it.

        Setup once, then move: the preconditioner stays ready, every level's prepared
        state follows the new dtype, and the moved cycle reproduces the original one.
        """
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
        )
        precond.setup(poisson_1d)
        residual = torch.linspace(1.0, 2.0, poisson_1d.shape[0], dtype=poisson_1d.dtype)
        expected = precond.apply(residual)

        moved = precond.to(dtype=torch.float32)
        z = moved.apply(residual.to(torch.float32))

        assert moved._hierarchy is not None
        assert all(level.matrix.dtype == torch.float32 for level in moved._hierarchy.levels.levels)
        assert z.dtype == torch.float32
        torch.testing.assert_close(z, expected.to(torch.float32), rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# Interface: context always passed (no ContextualPreconditioner split)
# ---------------------------------------------------------------------------


class TestUniformContextInterface:
    def test_all_preconditioners_accept_context(self, poisson_1d: torch.Tensor) -> None:
        """Every preconditioner must accept a PreconditionerContext without error."""
        ctx = PreconditionerContext(iteration=5, residual_norm=0.1, rhs_norm=1.0)
        r = torch.ones(poisson_1d.shape[0], dtype=poisson_1d.dtype)
        jacobi = JacobiPreconditioner()
        jacobi.setup(poisson_1d)
        amg = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
        )
        amg.setup(poisson_1d)
        for precond in [Identity(), jacobi, amg]:
            z = precond.apply(r, ctx)
            assert z.shape == r.shape


# ---------------------------------------------------------------------------
# SmootherBase hierarchy
# ---------------------------------------------------------------------------


class TestSmootherBase:
    def test_jacobi_smoother_is_smoother_base(self) -> None:
        """JacobiSmoother must be a SmootherBase instance (nominative hierarchy)."""
        assert isinstance(JacobiSmoother(), SmootherBase)

    def test_jacobi_smoother_satisfies_multigrid_smoother_protocol(
        self, small_spd_amg: torch.Tensor
    ) -> None:
        """JacobiSmoother must satisfy the MultigridSmoother protocol (structural typing)."""
        smoother = JacobiSmoother()
        rhs = torch.ones(6, dtype=small_spd_amg.dtype)
        x0 = torch.zeros(6, dtype=small_spd_amg.dtype)
        result = smoother.prepare(small_spd_amg).smooth(rhs, x0, steps=1)
        assert result.shape == x0.shape


# ---------------------------------------------------------------------------
# WCycle
# ---------------------------------------------------------------------------


class TestWCycle:
    def test_output_shape(self, poisson_1d: torch.Tensor, poisson_rhs: torch.Tensor) -> None:
        """W-cycle output must match rhs shape."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=WCycle(smoother=JacobiSmoother()),
            n_levels=2,
        )
        precond.setup(poisson_1d)
        z = precond.apply(poisson_rhs)
        assert z.shape == poisson_rhs.shape

    def test_output_dtype_matches_input(
        self, poisson_1d: torch.Tensor, poisson_rhs: torch.Tensor
    ) -> None:
        """W-cycle output dtype must match the working dtype (no float64 hardcode)."""
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=WCycle(smoother=JacobiSmoother()),
            n_levels=2,
        )
        precond.setup(poisson_1d)
        z = precond.apply(poisson_rhs)
        assert z.dtype == poisson_1d.dtype

    def test_wcycle_residual_not_larger_than_vcycle(
        self, poisson_1d: torch.Tensor, poisson_rhs: torch.Tensor
    ) -> None:
        """W-cycle must not produce a larger residual than V-cycle on the same rhs.

        Theory: W-cycle does strictly more coarse-grid work (gamma=2 vs
        gamma=1), so its residual after one cycle should be <= that of
        V-cycle for SPD problems (Briggs et al. 2000, Section 3.3).
        """
        smoother = JacobiSmoother()
        coarsening = AggregationCoarsening()

        v_precond = AMGPreconditioner(coarsening=coarsening, cycle=VCycle(smoother), n_levels=2)
        v_precond.setup(poisson_1d)
        w_precond = AMGPreconditioner(coarsening=coarsening, cycle=WCycle(smoother), n_levels=2)
        w_precond.setup(poisson_1d)

        e_v = v_precond.apply(poisson_rhs)
        e_w = w_precond.apply(poisson_rhs)

        res_v = torch.linalg.norm(poisson_rhs - poisson_1d @ e_v)
        res_w = torch.linalg.norm(poisson_rhs - poisson_1d @ e_w)
        assert res_w <= res_v + 1e-10  # W-cycle never worse than V-cycle


# ---------------------------------------------------------------------------
# Preset factories: vcycle_amg and wcycle_amg
# ---------------------------------------------------------------------------


class TestAMGPresets:
    def test_apply_returns_correct_shape(
        self,
        amg_preset_class: Callable[..., AMGPreconditioner],
        poisson_1d: torch.Tensor,
        poisson_rhs: torch.Tensor,
    ) -> None:
        """apply() output must match residual shape for both preset classes."""
        precond = amg_preset_class(n_levels=2)
        precond.setup(poisson_1d)
        z = precond.apply(poisson_rhs)
        assert z.shape == poisson_rhs.shape

    def test_apply_returns_expected_dtype(
        self,
        amg_preset_class: Callable[..., AMGPreconditioner],
        poisson_1d: torch.Tensor,
        poisson_rhs: torch.Tensor,
    ) -> None:
        """apply() output dtype must match the working dtype for both preset classes."""
        precond = amg_preset_class(n_levels=2)
        precond.setup(poisson_1d)
        assert precond.apply(poisson_rhs).dtype == poisson_1d.dtype

    def test_uses_configured_smoother(
        self,
        amg_preset_class: Callable[..., AMGPreconditioner],
        poisson_1d: torch.Tensor,
        raising_smoother: MultigridSmoother,
    ) -> None:
        """Every SA-AMG preset must delegate solve-time smoothing to the injected strategy."""
        precond = amg_preset_class(n_levels=2, smoother=raising_smoother)
        with pytest.raises(RuntimeError, match="configured smoother used"):
            precond.setup(poisson_1d)

    def test_fcg_converges(
        self,
        amg_preset_class: Callable[..., AMGPreconditioner],
        poisson_1d: torch.Tensor,
        poisson_rhs: torch.Tensor,
    ) -> None:
        """FCG with three-level AMG must handle inference-created coarse matrices."""
        from torchalg import flexible_cg

        precond = amg_preset_class(n_levels=3)
        precond.setup(poisson_1d)
        x, info = flexible_cg(poisson_1d, poisson_rhs, preconditioner=precond, rtol=1e-8)
        assert info.converged, f"AMG preset + FCG did not converge: {info}"
        torch.testing.assert_close(poisson_1d @ x, poisson_rhs, rtol=1e-6, atol=1e-6)

    def test_spd_preservation(
        self, amg_preset_class: Callable[..., AMGPreconditioner], poisson_1d: torch.Tensor
    ) -> None:
        """Preset AMG preconditioner must be SPD when applied to an SPD matrix.

        Theory: V/W-cycle with symmetric Jacobi smoother (equal pre/post steps)
        and Galerkin coarsening produces an SPD preconditioner M when A is SPD
        (Vanek, Mandel & Brezina 1996, Theorem 4.1).

        Verification: assemble M by applying the preconditioner to each canonical
        basis vector, then check symmetry and positive-definiteness via eigenvalues.
        """
        n = poisson_1d.shape[0]
        precond = amg_preset_class(n_levels=2)
        precond.setup(poisson_1d)
        identity = torch.eye(n, dtype=poisson_1d.dtype)
        m = torch.stack([precond.apply(identity[:, i]) for i in range(n)], dim=1)

        # Symmetry
        torch.testing.assert_close(
            m, m.T, atol=1e-12, rtol=0.0, msg="Preconditioner matrix is not symmetric"
        )

        # Positive definiteness
        eigenvalues = torch.linalg.eigvalsh(m)
        assert torch.all(eigenvalues > 0), (
            f"Non-positive eigenvalue(s): {eigenvalues[eigenvalues <= 0]}"
        )

    def test_requires_flexible_cg_false(
        self, amg_preset_class: Callable[..., AMGPreconditioner], poisson_1d: torch.Tensor
    ) -> None:
        """Both presets are linear preconditioners and must not request FCG."""
        precond = amg_preset_class(n_levels=2)
        assert precond.requires_flexible_cg is False

    def test_rejects_single_level_hierarchy(
        self, amg_preset_class: Callable[..., AMGPreconditioner]
    ) -> None:
        """Preset AMG variants must reject n_levels=1 for two-grid clarity."""
        with pytest.raises(ValueError, match="n_levels"):
            amg_preset_class(n_levels=1)

    def test_wcycle_iters_not_worse_than_vcycle(
        self, poisson_1d: torch.Tensor, poisson_rhs: torch.Tensor
    ) -> None:
        """WCycleAMG must need <= iterations than VCycleAMG on SPD Poisson.

        Theory: W-cycle's extra coarse-grid correction never increases the
        iteration count for SPD problems (Briggs et al. 2000, Section 3.3).
        """
        from torchalg import flexible_cg

        v_precond = vcycle_amg(n_levels=2)
        v_precond.setup(poisson_1d)
        w_precond = wcycle_amg(n_levels=2)
        w_precond.setup(poisson_1d)
        _, info_v = flexible_cg(
            poisson_1d,
            poisson_rhs,
            preconditioner=v_precond,
            rtol=1e-8,
        )
        _, info_w = flexible_cg(
            poisson_1d,
            poisson_rhs,
            preconditioner=w_precond,
            rtol=1e-8,
        )
        assert info_w.iterations <= info_v.iterations


# ---------------------------------------------------------------------------
# Integration: AMG inside FCG solver
# ---------------------------------------------------------------------------


class TestAMGWithFCGSolver:
    def test_amg_preconditioned_fcg_converges(
        self, poisson_1d: torch.Tensor, poisson_rhs: torch.Tensor
    ) -> None:
        """AMG-preconditioned FCG must converge on 1D Poisson."""
        from torchalg import flexible_cg

        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
        )
        precond.setup(poisson_1d)
        x, info = flexible_cg(poisson_1d, poisson_rhs, preconditioner=precond, rtol=1e-8)
        assert info.converged, f"FCG+AMG did not converge: {info}"
        torch.testing.assert_close(poisson_1d @ x, poisson_rhs, rtol=1e-6, atol=1e-6)

    def test_amg_fewer_iters_than_unpreconditioned(
        self, poisson_1d: torch.Tensor, poisson_rhs: torch.Tensor
    ) -> None:
        """AMG preconditioning must reduce iteration count vs. no preconditioning."""
        from torchalg import flexible_cg

        _, info_unprecond = flexible_cg(poisson_1d, poisson_rhs, rtol=1e-8)
        precond = AMGPreconditioner(
            coarsening=AggregationCoarsening(),
            cycle=VCycle(smoother=JacobiSmoother()),
        )
        precond.setup(poisson_1d)
        _, info_amg = flexible_cg(poisson_1d, poisson_rhs, preconditioner=precond, rtol=1e-8)
        assert info_amg.iterations < info_unprecond.iterations


# ---------------------------------------------------------------------------
# Neural stubs: deliberate, tracked gaps (not ported from the reference -
# the reference has no test at all for these two stubs; new for this port).
# ---------------------------------------------------------------------------


class TestNeuralStubs:
    """Regression tests for the deliberately-unimplemented neural AMG extension points.

    ``NeuralCoarseningStrategy``/``NeuralTransferOperator`` are ported as-is,
    matching the reference - genuine OCP extension points, not dead code. These tests keep
    this a deliberate, tracked gap: if a future change accidentally "fixes"
    ``build_transfer`` without anyone noticing, this test starts failing
    instead of the gap silently rotting.
    """

    def test_neural_coarsening_build_transfer_raises_not_implemented(
        self, poisson_1d: torch.Tensor
    ) -> None:
        """``NeuralCoarseningStrategy.build_transfer`` must still raise ``NotImplementedError``."""
        strategy = NeuralCoarseningStrategy(prolongator=_RecordingPredictor(), restrictor=None)
        with pytest.raises(NotImplementedError):
            strategy.build_transfer(poisson_1d)

    def test_neural_transfer_operator_forwards_to_predictors(self) -> None:
        """``NeuralTransferOperator`` is functional glue, not itself a stub.

        It must forward ``prolongate``/``restrict`` calls to the injected
        predictor objects unchanged - this is the "stub-adjacent" half of
        the pair: not yet reachable in practice (nothing produces a real
        neural P/R today), but not raising ``NotImplementedError`` itself
        either, matching the reference exactly.
        """

        prolongator = _RecordingPredictor()
        restrictor = _RecordingPredictor()
        transfer = NeuralTransferOperator(prolongator=prolongator, restrictor=restrictor)

        coarse = torch.ones(3, dtype=torch.float64)
        fine = torch.ones(6, dtype=torch.float64)
        torch.testing.assert_close(transfer.prolongate(coarse), coarse * 2)
        torch.testing.assert_close(transfer.restrict(fine), fine * 2)
        assert prolongator.calls == [coarse]
        assert restrictor.calls == [fine]


class _RecordingPredictor(ExtraInputPredictorPort):
    """Predictor test double that doubles inputs and records calls."""

    def __init__(self) -> None:
        """Initialize call records."""
        self.calls: list[torch.Tensor] = []

    @property
    def required_inputs(self) -> tuple[str, ...]:
        """Declare no required extra inputs."""
        return ()

    def apply(self, residual: torch.Tensor, **extra_inputs: torch.Tensor) -> torch.Tensor:
        """Record the residual and return a doubled tensor."""
        self.calls.append(residual)
        return residual * 2

    def cleanup(self) -> None:
        """No-op cleanup."""


# ---------------------------------------------------------------------------
# PreparedHierarchy sanity (frozen dataclass check)
# ---------------------------------------------------------------------------


def test_prepared_hierarchy_is_frozen(poisson_1d: torch.Tensor) -> None:
    """PreparedHierarchy instances must be immutable (frozen dataclass)."""
    precond = AMGPreconditioner(
        coarsening=AggregationCoarsening(),
        cycle=VCycle(smoother=JacobiSmoother()),
    )
    precond.setup(poisson_1d)
    hierarchy = precond._hierarchy
    assert isinstance(hierarchy, PreparedHierarchy)
    with pytest.raises(AttributeError):
        hierarchy.form = hierarchy.form  # ty: ignore[invalid-assignment]


def test_cached_candidates_do_not_keep_the_matrix_alive(
    poisson_1d_factory: Callable[[int], torch.Tensor],
) -> None:
    """`cache_candidates=True` must not pin the searched matrix after the caller drops it."""
    import gc
    import weakref

    from torchalg.preconditioners.implementations.amg.coarsening import (
        _cached_aggregation_build_transfer,
    )

    matrix = poisson_1d_factory(20)
    reference = weakref.ref(matrix)
    _cached_aggregation_build_transfer(matrix, 0.1, None)
    del matrix
    gc.collect()
    assert reference() is None
