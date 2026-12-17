"""Tests for POD-2G preconditioner components.

Ported from the reference (``dl-experiments``'s
``tests/solver/preconditioners/implementations/test_pod.py``), adapted from
numpy to torch tensors, using the shared ``poisson_1d``/``poisson_rhs``/
``poisson_snapshots``/``pod_basis`` fixtures
(``tests/solver/preconditioners/conftest.py``) instead of inline
construction.

Deviations from the reference:
    - ``TestFitPod`` and ``TestDenseTransferOperator`` have moved to
      ``tests/solver/utils/test_pod_basis.py`` and
      ``tests/solver/utils/test_dense_transfer.py`` respectively, mirroring
      ``fit_pod``/``DenseTransferOperator`` themselves being
      promoted to dependency-free leaves under ``torchalg.utils``. This file keeps only
      the POD-2G-specific tests
      (``PODCoarseningStrategy``, ``pod2g_preconditioner``).
    - ``TestPOD2GWithFCGSolver`` is active now that
      ``torchalg.flexible_cg`` has landed.
    - ``TestPOD2GConfigParsing``/``TestPOD2GFactory`` (TOML/Pydantic config
      parsing and the composition-layer factory) are not ported: both are
      part of the explicit scope trim (the TOML-driven preconditioner factory is not
      part of this migration).
"""

from __future__ import annotations

import pytest
import torch

from torchalg.preconditioners.implementations.amg import (
    AMGPreconditioner,
    CoarseningStrategy,
    MultigridSmoother,
)
from torchalg.preconditioners.implementations.pod import (
    PODCoarseningStrategy,
    pod2g_preconditioner,
)
from torchalg.utils.pod_basis import BasisRoute, FixedRank, fit_pod
from torchalg.utils.spans import CoarseBasis, Snapshots

# ---------------------------------------------------------------------------
# PODCoarseningStrategy
# ---------------------------------------------------------------------------


class TestPODCoarseningStrategy:
    def test_matches_dense_galerkin_for_either_layout(
        self,
        poisson_1d: torch.Tensor,
        poisson_1d_any_layout: torch.Tensor,
        pod_basis: torch.Tensor,
        pod_coarse_basis: CoarseBasis,
        pod_transfer_vectors: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """Strided and CSR ``A`` give ``Phi^T A Phi`` and the ``Phi`` / ``Phi^T`` transfers."""
        # Annotated to pin protocol conformance under ``ty check``.
        strategy: CoarseningStrategy = PODCoarseningStrategy(pod_coarse_basis)
        coarse, fine = pod_transfer_vectors

        a_coarse, transfer = strategy.build_transfer(poisson_1d_any_layout)

        torch.testing.assert_close(a_coarse, pod_basis.T @ poisson_1d @ pod_basis)
        torch.testing.assert_close(transfer.prolongate(coarse), pod_basis @ coarse)
        torch.testing.assert_close(transfer.restrict(fine), pod_basis.T @ fine)

    def test_state_dict_round_trip(
        self, pod_basis: torch.Tensor, pod_coarse_basis: CoarseBasis
    ) -> None:
        """A checkpointed basis loads into a strategy built from a placeholder of its shape."""
        reconstructed = PODCoarseningStrategy(CoarseBasis(torch.zeros_like(pod_basis)))

        reconstructed.load_state_dict(PODCoarseningStrategy(pod_coarse_basis).state_dict())

        torch.testing.assert_close(reconstructed.basis, pod_basis)

    def test_owning_amg_preconditioner_moves_the_basis_too(
        self, pod_coarse_basis: CoarseBasis
    ) -> None:
        """``.to()`` on the owning ``POD2GPreconditioner`` must reach the basis buffer.

        ``AMGPreconditioner.__init__`` assigns ``self._coarsening = coarsening``
        as a plain attribute; since ``PODCoarseningStrategy`` is an ``nn.Module``,
        ``nn.Module.__setattr__`` auto-registers it as a submodule with no
        ``AMGPreconditioner`` changes required - this test proves that wiring
        actually works end-to-end, not just in isolation.
        """
        precond = pod2g_preconditioner(pod_coarse_basis)

        precond.to(dtype=torch.float32)

        coarsening = precond._coarsening
        assert isinstance(coarsening, PODCoarseningStrategy)
        assert coarsening.basis.dtype == torch.float32
        assert pod_coarse_basis.basis.dtype == torch.float64


# ---------------------------------------------------------------------------
# POD2GPreconditioner
# ---------------------------------------------------------------------------


class TestPOD2GPreconditioner:
    def test_uses_configured_smoother(
        self,
        poisson_1d: torch.Tensor,
        pod_coarse_basis: CoarseBasis,
        raising_smoother: MultigridSmoother,
    ) -> None:
        """POD-2G must delegate solve-time smoothing to the injected strategy."""
        precond = pod2g_preconditioner(pod_coarse_basis, smoother=raising_smoother)
        with pytest.raises(RuntimeError):
            precond.setup(poisson_1d)

    def test_matches_hand_wired_amg_for_either_layout(
        self,
        poisson_1d_any_layout: torch.Tensor,
        poisson_rhs: torch.Tensor,
        pod_coarse_basis: CoarseBasis,
        pod2g_reference: AMGPreconditioner,
    ) -> None:
        """The preset applies like ``AMGPreconditioner`` built from the same parts, on a strided
        or a CSR ``A``: the default smoother prepares either layout."""
        precond = pod2g_preconditioner(pod_coarse_basis).setup(poisson_1d_any_layout)

        torch.testing.assert_close(
            precond.apply(poisson_rhs), pod2g_reference.apply(poisson_rhs), rtol=1e-12, atol=1e-12
        )

    def test_fit_then_preset_matches_the_dense_svd_preconditioner(
        self,
        poisson_1d: torch.Tensor,
        poisson_rhs: torch.Tensor,
        poisson_snapshots: torch.Tensor,
        dense_svd_pod2g_reference: AMGPreconditioner,
    ) -> None:
        """``fit_pod`` of the snapshots feeds the preset to the result of a dense-SVD basis."""
        basis = fit_pod(Snapshots(poisson_snapshots), FixedRank(10), BasisRoute.SVD)
        precond = pod2g_preconditioner(basis).setup(poisson_1d)

        torch.testing.assert_close(
            precond.apply(poisson_rhs),
            dense_svd_pod2g_reference.apply(poisson_rhs),
            rtol=1e-8,
            atol=1e-8,
        )

    def test_builds_two_levels(self, pod_coarse_basis: CoarseBasis) -> None:
        """POD-2G is always a two-grid method."""
        assert str(pod2g_preconditioner(pod_coarse_basis)).startswith("AMG(n_levels=2,")


# ---------------------------------------------------------------------------
# Integration: POD-2G inside FCG solver
# ---------------------------------------------------------------------------


class TestPOD2GWithFCGSolver:
    def test_pod2g_preconditioned_fcg_converges(
        self,
        poisson_1d: torch.Tensor,
        poisson_rhs: torch.Tensor,
        poisson_snapshots: torch.Tensor,
    ) -> None:
        """POD-2G-preconditioned FCG must converge on 1D Poisson."""
        from torchalg import flexible_cg

        basis = fit_pod(Snapshots(poisson_snapshots), FixedRank(15), BasisRoute.SVD)
        precond = pod2g_preconditioner(basis)
        precond.setup(poisson_1d)
        x, info = flexible_cg(poisson_1d, poisson_rhs, preconditioner=precond, rtol=1e-8)
        assert info.converged, f"FCG+POD-2G did not converge: {info}"
        torch.testing.assert_close(poisson_1d @ x, poisson_rhs, rtol=1e-6, atol=1e-6)
