"""Precision tests: torchalg's AMG pieces against PyAMG on identical operators.

Exact comparisons only (same ``A_l``/``P_l`` fed to both implementations), so
any disagreement is a bug in the cycle, the smoother, or the tentative
prolongator - not algorithmic slack. The adaptive-SA kernels and the complete
setup are checked in ``test_adaptive_sa_port.py``; the default-option setup on the
realistic problems (``parity_problem``) here, against PyAMG aggregating sorted graphs,
discrete decisions exact and operators within ``tests/support/rounding``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pyamg
import pytest
import torch
from pyamg.multilevel import MultilevelSolver
from pyamg.relaxation.smoothing import change_smoothers

from tests.conftest import PARITY_ADAPTIVE_SEED
from tests.support.depth import from_pyamg_adaptive
from tests.support.pyamg_reference import (
    ParityProblem,
    as_torch_preconditioner,
    assert_hierarchy_matches_pyamg,
    assert_sa_hierarchy_matches_pyamg,
    multilevel_from_hierarchy,
    replay_draw,
    to_csr,
)
from tests.support.rounding import assert_within_rounding, hierarchy_conditions
from torchalg import pcg
from torchalg.multigrid.depth import CoarseSizeLimit, LevelCount
from torchalg.preconditioners.implementations.amg import (
    AggregationCoarsening,
    BlockGaussSeidelSmoother,
    GaussSeidelSmoother,
    JacobiSmoother,
    MultigridSmoother,
    VCycle,
    WCycle,
)
from torchalg.preconditioners.implementations.amg.adaptive import (
    AdaptiveSAPreconditioner,
    adaptive_sa_hierarchy,
)
from torchalg.preconditioners.implementations.amg.hierarchy import build_hierarchy

OMEGA = 0.67
N_PRE = 2
N_POST = 2
PCG_RTOL = 1e-8
PYAMG_DEFAULT_THETA = 0.0
"""PyAMG's SA default: ``strength="symmetric"`` with ``theta = 0``."""


@pytest.fixture
def aniso_matrix(anisotropic_2d_factory: Callable[[int, float], torch.Tensor]) -> torch.Tensor:
    """12x12 anisotropic (eps=0.05) 2D Poisson matrix, 144 unknowns."""
    return anisotropic_2d_factory(12, 0.05)


@pytest.fixture
def rhs(aniso_matrix: torch.Tensor, torch_dtype: torch.dtype) -> torch.Tensor:
    """Seeded random right-hand side."""
    generator = torch.Generator().manual_seed(12)
    return torch.randn(aniso_matrix.shape[0], generator=generator, dtype=torch_dtype)


@pytest.fixture(params=[("V", VCycle), ("W", WCycle)], ids=["V-cycle", "W-cycle"])
def cycle_pair(request: pytest.FixtureRequest) -> tuple[str, type]:
    """PyAMG cycle name paired with the matching torchalg cycle class."""
    return request.param


class TestCycleAgainstPyAMG:
    def test_single_cycle_matches_on_sa_hierarchy(
        self,
        aniso_matrix: torch.Tensor,
        rhs: torch.Tensor,
        cycle_pair: tuple[str, type],
        torch_dtype: torch.dtype,
    ) -> None:
        name, cycle_class = cycle_pair
        hierarchy = build_hierarchy(aniso_matrix, AggregationCoarsening(), LevelCount(3))
        cycle = cycle_class(JacobiSmoother(OMEGA), n_pre=N_PRE, n_post=N_POST)
        ours = cycle.apply(cycle.prepare(hierarchy), rhs)
        oracle = as_torch_preconditioner(
            multilevel_from_hierarchy(hierarchy, OMEGA, N_PRE, N_POST), name, torch_dtype
        )
        torch.testing.assert_close(ours, oracle(rhs), rtol=1e-10, atol=1e-10)


class TestResidualHistoryAgainstPyAMG:
    def test_adaptive_sa_pcg_residual_history_matches_pyamg(
        self, aniso_matrix: torch.Tensor, rhs: torch.Tensor, torch_dtype: torch.dtype
    ) -> None:
        options: dict[str, Any] = {"num_candidates": 3, "max_levels": 3, "max_coarse": 5}
        np.random.seed(41)
        reference, _ = pyamg.aggregation.adaptive_sa_solver(
            to_csr(aniso_matrix), strength=("symmetric", {"theta": 0.25}), **options
        )
        smoother = ("jacobi", {"omega": OMEGA, "iterations": 1, "withrho": False})
        change_smoothers(reference, smoother, smoother)
        ours = AdaptiveSAPreconditioner(
            theta=0.25,
            draw=replay_draw(41),
            smoother=JacobiSmoother(OMEGA),
            **from_pyamg_adaptive(options),
        )
        ours.setup(aniso_matrix)
        assert len(ours.result.matrices) == len(reference.levels)
        oracle = as_torch_preconditioner(reference, "V", torch_dtype)
        _, ours_info = pcg(aniso_matrix, rhs, preconditioner=ours, rtol=1e-10, trace_mode="minimal")
        _, oracle_info = pcg(
            aniso_matrix, rhs, preconditioner=oracle, rtol=1e-10, trace_mode="minimal"
        )
        assert ours_info.converged and oracle_info.converged
        assert ours_info.residual_history_abs is not None
        assert oracle_info.residual_history_abs is not None
        assert len(ours_info.residual_history_abs) == len(oracle_info.residual_history_abs)
        np.testing.assert_allclose(
            ours_info.residual_history_abs, oracle_info.residual_history_abs, rtol=1e-6
        )

    def test_adaptive_sa_uses_configured_solve_smoother(
        self,
        aniso_matrix: torch.Tensor,
        raising_smoother: MultigridSmoother,
    ) -> None:
        """Adaptive setup remains GS-faithful while its solve-time smoother is injectable."""
        preconditioner = AdaptiveSAPreconditioner(
            num_candidates=1,
            depth=CoarseSizeLimit(max_coarse=5, max_levels=2),
            smoother=raising_smoother,
        )
        with pytest.raises(RuntimeError, match="configured smoother used"):
            preconditioner.setup(aniso_matrix)


class TestDefaultAdaptiveHierarchyAgainstPyAMG:
    """Dense aSA with PyAMG's defaults on the realistic problems, sorted PyAMG aggregation."""

    def test_hierarchy_matches_pyamg(
        self,
        parity_problem: ParityProblem,
        asa_num_candidates: int,
        pyamg_asa_reference: MultilevelSolver,
    ) -> None:
        result = adaptive_sa_hierarchy(
            torch.from_numpy(parity_problem.matrix.toarray()),
            draw=replay_draw(PARITY_ADAPTIVE_SEED),
            **from_pyamg_adaptive({"num_candidates": asa_num_candidates}),
        )
        assert_hierarchy_matches_pyamg(result, pyamg_asa_reference)

    def test_pcg_iterations_match_pyamg_cycle(
        self,
        parity_problem: ParityProblem,
        asa_num_candidates: int,
        pyamg_asa_reference: MultilevelSolver,
        parity_rhs: torch.Tensor,
    ) -> None:
        """Our V(1,1) symmetric Gauss-Seidel cycle and PyAMG's take as many PCG steps."""
        matrix = torch.from_numpy(parity_problem.matrix.toarray())
        result = adaptive_sa_hierarchy(
            matrix,
            draw=replay_draw(PARITY_ADAPTIVE_SEED),
            **from_pyamg_adaptive({"num_candidates": asa_num_candidates}),
        )
        cycle = VCycle(GaussSeidelSmoother(), n_pre=1, n_post=1)
        prepared = cycle.prepare(result.hierarchy)
        oracle = as_torch_preconditioner(pyamg_asa_reference, "V", torch.float64)
        _, ours = pcg(
            matrix,
            parity_rhs,
            preconditioner=lambda residual: cycle.apply(prepared, residual),
            rtol=PCG_RTOL,
            atol=0.0,
            trace_mode="minimal",
        )
        _, expected = pcg(
            matrix, parity_rhs, preconditioner=oracle, rtol=PCG_RTOL, atol=0.0, trace_mode="minimal"
        )
        assert ours.converged and expected.converged
        assert ours.iterations == expected.iterations


class TestDefaultSmoothedAggregationHierarchyAgainstPyAMG:
    """Dense multilevel SA with PyAMG's defaults, same Arnoldi start, sorted aggregation."""

    def test_constant_candidate_hierarchy_matches_pyamg(
        self,
        parity_problem: ParityProblem,
        sorted_pyamg_aggregation: None,
        pyamg_rho_start: None,
    ) -> None:
        reference = pyamg.smoothed_aggregation_solver(parity_problem.matrix, keep=True)
        matrix = torch.from_numpy(parity_problem.matrix.toarray())
        coarsening = AggregationCoarsening(theta=PYAMG_DEFAULT_THETA)
        hierarchy = coarsening.build_hierarchy(matrix, LevelCount(len(reference.levels)))
        assert_sa_hierarchy_matches_pyamg(hierarchy, reference, coarsening.fine_candidates(matrix))

    def test_multi_candidate_hierarchy_and_cycle_match_pyamg(
        self,
        parity_problem: ParityProblem,
        sorted_pyamg_aggregation: None,
        pyamg_rho_start: None,
        parity_rhs: torch.Tensor,
    ) -> None:
        reference = pyamg.smoothed_aggregation_solver(
            parity_problem.matrix, B=parity_problem.candidates, keep=True
        )
        matrix = torch.from_numpy(parity_problem.matrix.toarray())
        coarsening = AggregationCoarsening(
            theta=PYAMG_DEFAULT_THETA, candidates=torch.from_numpy(parity_problem.candidates)
        )
        hierarchy = coarsening.build_hierarchy(matrix, LevelCount(len(reference.levels)))
        assert_sa_hierarchy_matches_pyamg(hierarchy, reference, coarsening.fine_candidates(matrix))

        # PyAMG's default SA cycle: symmetric block Gauss-Seidel V(1,1), one block per node.
        cycle = VCycle(BlockGaussSeidelSmoother(), n_pre=1, n_post=1)
        prepared = cycle.prepare(hierarchy)
        oracle = as_torch_preconditioner(reference, "V", torch.float64)
        conditions = hierarchy_conditions([level.A.toarray() for level in reference.levels])
        assert_within_rounding(
            cycle.apply(prepared, parity_rhs).numpy(),
            oracle(parity_rhs).numpy(),
            n=matrix.shape[0],
            cond=max(conditions),
        )
        _, ours = pcg(
            matrix,
            parity_rhs,
            preconditioner=lambda residual: cycle.apply(prepared, residual),
            rtol=PCG_RTOL,
            atol=0.0,
            trace_mode="minimal",
        )
        _, expected = pcg(
            matrix, parity_rhs, preconditioner=oracle, rtol=PCG_RTOL, atol=0.0, trace_mode="minimal"
        )
        assert ours.converged and expected.converged
        assert ours.iterations == expected.iterations
