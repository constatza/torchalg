"""Benchmark snapshot recipes: CG errors, Jacobi-damped probes, converged solutions.

The CSR recipes reproduce the neuralls rows (``cg_errors.py``, ``jacobi_probes.py``,
``trajectory.scale_rows``) for the same seed, checked here against the textbook
recurrences the neuralls code implements.
"""

from __future__ import annotations

import pytest
import torch
from benchmarks.algorithms import snapshots as snapshots_module
from benchmarks.algorithms.snapshots import (
    POD_SNAPSHOTS,
    SOLUTION_KEEP_RESIDUAL,
    UNIT_L2,
    CGErrorSource,
    JacobiProbeSource,
    NormScaling,
    NoScaling,
    ProbeSnapshots,
    SnapshotBreakdownError,
    cg_error_snapshots,
    converged_solutions,
    draw_probes,
    jacobi_probe_snapshots,
    make_snapshots,
    scale_rows,
)
from benchmarks.cases import MatrixCase

from torchalg.sparse.preconditioners.amg.smoothers import JacobiSmoother

CPU = torch.device("cpu")
SPECTRAL_OMEGA_RTOL = 1e-4
"""Agreement of torchalg's Arnoldi estimate of ``rho(D^-1 A)`` with the dense eigenvalue.

The estimate is accurate to about ``1.8e-5`` on this system (its stop tolerance is looser, 1e-2).
"""
SPECTRAL_ROW_RTOL = 1e-4
"""Relative norm error of Jacobi rows damped by the estimate rather than the exact ``1 / rho``.

Rows inherit the damping error (``1.4e-5`` here), so they are compared in norm, not entrywise.
"""


def assert_relative_close(actual: torch.Tensor, expected: torch.Tensor, rtol: float) -> None:
    """``||actual - expected|| <= rtol ||expected||``, in the Frobenius norm."""
    error = torch.linalg.norm(actual - expected) / torch.linalg.norm(expected)
    assert float(error) <= rtol, f"relative error {float(error):.3e} exceeds {rtol:.3e}"


class TestSources:
    def test_counts_must_be_positive(self, seed: int) -> None:
        """A source with no probe or no propagation step is refused at construction."""
        with pytest.raises(ValueError, match="stop"):
            CGErrorSource(samples=1, stop=0, seed=seed)
        with pytest.raises(ValueError, match="samples"):
            JacobiProbeSource(samples=0, stop=1, seed=seed)

    def test_negative_power_is_refused(self) -> None:
        with pytest.raises(ValueError, match="power"):
            NormScaling("l2", power=-1.0)

    def test_default_scaling_is_unit_l2(self, seed: int) -> None:
        """Rows default to unit l2 norm, as in neuralls."""
        assert CGErrorSource(1, 1, seed).scaling == UNIT_L2
        assert JacobiProbeSource(1, 1, seed).scaling == UNIT_L2

    def test_dense_matrix_is_refused(self, dense_matrix: torch.Tensor, seed: int) -> None:
        """The recipes are CSR-only."""
        with pytest.raises(ValueError, match="CSR"):
            cg_error_snapshots(dense_matrix, CGErrorSource(1, 1, seed))


class TestDrawProbes:
    def test_gaussian_and_rademacher_match_neuralls(
        self,
        snapshot_matrix: torch.Tensor,
        gaussian_probes: torch.Tensor,
        rademacher_probes: torch.Tensor,
        probe_count: int,
        seed: int,
    ) -> None:
        """The draw is numpy ``default_rng(seed)``'s, entry for entry."""
        gaussian = draw_probes(seed, probe_count, snapshot_matrix, "gaussian")
        rademacher = draw_probes(seed, probe_count, snapshot_matrix, "rademacher")
        torch.testing.assert_close(gaussian, gaussian_probes, rtol=0.0, atol=0.0)
        torch.testing.assert_close(rademacher, rademacher_probes, rtol=0.0, atol=0.0)


class TestScaleRows:
    def test_l2_gives_unit_errors_and_keeps_pairs(
        self, reference_cg_rows: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """Both members of a pair get the same factor ``||e_k||^-1``."""
        residuals, errors = reference_cg_rows
        scaled = scale_rows(ProbeSnapshots(errors, residuals), UNIT_L2)
        norms = errors.norm(dim=1, keepdim=True)
        torch.testing.assert_close(scaled.snapshots, errors / norms)
        torch.testing.assert_close(scaled.residuals, residuals / norms)

    def test_energy_gives_unit_energy(
        self, reference_cg_rows: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """``power = 1`` energy scaling makes every ``e_k . r_k`` one."""
        residuals, errors = reference_cg_rows
        scaled = scale_rows(ProbeSnapshots(errors, residuals), NormScaling("energy"))
        energies = (scaled.snapshots * scaled.residuals).sum(dim=1)
        torch.testing.assert_close(energies, torch.ones_like(energies))

    def test_zero_row_is_unchanged(self, gaussian_probes: torch.Tensor) -> None:
        rows = gaussian_probes.clone()
        rows[0] = 0.0
        scaled = scale_rows(ProbeSnapshots(rows, rows), NormScaling("l2", power=2.0))
        torch.testing.assert_close(scaled.snapshots[0], rows[0])

    def test_negative_energy_is_refused(self, gaussian_probes: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="positive definite"):
            scale_rows(ProbeSnapshots(gaussian_probes, -gaussian_probes), NormScaling("energy"))


class TestCGErrors:
    def test_reproduces_neuralls_rows(
        self,
        snapshot_matrix: torch.Tensor,
        probe_count: int,
        cg_steps: int,
        seed: int,
        reference_cg_rows: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Rows are ``(r_k, z - x_k)`` after exactly ``k`` CG steps."""
        rows = cg_error_snapshots(
            snapshot_matrix, CGErrorSource(probe_count, cg_steps, seed, NoScaling())
        )
        residuals, errors = reference_cg_rows
        torch.testing.assert_close(rows.snapshots, errors)
        torch.testing.assert_close(rows.residuals, residuals)

    def test_multi_block_path_equals_single_block(
        self,
        monkeypatch: pytest.MonkeyPatch,
        snapshot_matrix: torch.Tensor,
        probe_count: int,
        cg_steps: int,
        seed: int,
    ) -> None:
        """Splitting the probes into solver blocks of a few columns changes no row."""
        source = CGErrorSource(probe_count, cg_steps, seed, NoScaling())
        single = cg_error_snapshots(snapshot_matrix, source)
        column_bytes = snapshot_matrix.shape[0] * single.snapshots.element_size()
        monkeypatch.setattr(snapshots_module, "_SOLVER_BLOCK_BYTES", 5 * column_bytes)
        blocked = cg_error_snapshots(snapshot_matrix, source)
        torch.testing.assert_close(blocked.snapshots, single.snapshots)
        torch.testing.assert_close(blocked.residuals, single.residuals)

    @pytest.mark.parametrize("scaling", [UNIT_L2, NormScaling("energy")])
    def test_scaling_is_applied(
        self,
        snapshot_matrix: torch.Tensor,
        probe_count: int,
        cg_steps: int,
        seed: int,
        reference_cg_rows: tuple[torch.Tensor, torch.Tensor],
        scaling: NormScaling,
    ) -> None:
        """The source's scaling is ``scale_rows`` on the unscaled rows."""
        rows = cg_error_snapshots(
            snapshot_matrix, CGErrorSource(probe_count, cg_steps, seed, scaling)
        )
        residuals, errors = reference_cg_rows
        expected = scale_rows(ProbeSnapshots(errors, residuals), scaling)
        torch.testing.assert_close(rows.snapshots, expected.snapshots)
        torch.testing.assert_close(rows.residuals, expected.residuals)

    def test_breakdown_is_refused(self, breakdown_matrix: torch.Tensor, seed: int) -> None:
        """A run reaching zero residual before ``stop`` has no row; it is not kept as NaN."""
        with pytest.raises(SnapshotBreakdownError, match="probe 0"):
            cg_error_snapshots(breakdown_matrix, CGErrorSource(samples=2, stop=2, seed=seed))


class TestJacobiProbes:
    def test_reproduces_neuralls_rows(
        self,
        snapshot_matrix: torch.Tensor,
        probe_count: int,
        jacobi_steps: int,
        jacobi_omega: float,
        seed: int,
        reference_jacobi_rows: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Rows are ``(A e_k, e_k)``, ``e_k = (I - omega D^-1 A)^k z``."""
        source = JacobiProbeSource(probe_count, jacobi_steps, seed, NoScaling(), omega=jacobi_omega)
        rows = jacobi_probe_snapshots(snapshot_matrix, source)
        residuals, errors = reference_jacobi_rows
        torch.testing.assert_close(rows.snapshots, errors)
        torch.testing.assert_close(rows.residuals, residuals)

    def test_default_damping_is_the_dense_spectral_rule(
        self, snapshot_matrix: torch.Tensor, spectral_omega: float
    ) -> None:
        """``JacobiSmoother()`` damps with ``1 / rho(D^-1 A)``, the dense eigenvalue value."""
        diag_inv = JacobiSmoother().prepare(snapshot_matrix).diag_inv
        assert float(diag_inv[0] * snapshot_matrix.to_dense()[0, 0]) == pytest.approx(
            spectral_omega, rel=SPECTRAL_OMEGA_RTOL
        )

    def test_spectral_omega_and_rademacher_draw(
        self,
        snapshot_matrix: torch.Tensor,
        probe_count: int,
        jacobi_steps: int,
        seed: int,
        reference_spectral_jacobi_rows: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """``omega = None`` is torchalg's ``1 / rho(D^-1 A)`` rule, here on Rademacher probes."""
        source = JacobiProbeSource(
            probe_count, jacobi_steps, seed, NoScaling(), distribution="rademacher"
        )
        rows = jacobi_probe_snapshots(snapshot_matrix, source)
        residuals, errors = reference_spectral_jacobi_rows
        assert_relative_close(rows.snapshots, errors, SPECTRAL_ROW_RTOL)
        assert_relative_close(rows.residuals, residuals, SPECTRAL_ROW_RTOL)


class TestSolutions:
    def test_make_snapshots_keeps_every_direct_solve(
        self, solution_case: MatrixCase, solution_rhs: torch.Tensor
    ) -> None:
        """Every ``splu`` solution is kept and solves its own independently drawn ``b``."""
        rows = make_snapshots(solution_case, torch.float64, CPU)
        matrix = solution_case.dense(torch.float64, CPU)
        assert rows.dropped == 0
        assert rows.snapshots.shape == (POD_SNAPSHOTS, solution_case.n)
        assert rows.relative_residuals.shape == (POD_SNAPSHOTS,)
        relative = torch.linalg.vector_norm(solution_rhs - rows.snapshots @ matrix.T, dim=1)
        relative = relative / torch.linalg.vector_norm(solution_rhs, dim=1)
        assert bool((relative <= SOLUTION_KEEP_RESIDUAL).all())
        torch.testing.assert_close(
            rows.snapshots, torch.linalg.solve(matrix, solution_rhs.T).T, rtol=1e-8, atol=0.0
        )

    def test_unconverged_rows_are_dropped_and_counted(
        self,
        snapshot_matrix: torch.Tensor,
        dense_matrix: torch.Tensor,
        gaussian_probes: torch.Tensor,
    ) -> None:
        """A row whose residual exceeds the keep bound is dropped, and the count reported."""
        rhs = gaussian_probes[:6]
        solutions = torch.linalg.solve(dense_matrix, rhs.T).T
        solutions[1] += 1.0
        rows = converged_solutions(snapshot_matrix, rhs, solutions)
        assert rows.dropped == 1
        torch.testing.assert_close(rows.snapshots, solutions[[0, 2, 3, 4, 5]])
