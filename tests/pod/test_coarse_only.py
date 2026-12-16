"""The coarse-only POD preconditioner: ``z = Phi (Phi^T A Phi)^-1 Phi^T r`` and nothing else."""

from __future__ import annotations

import pytest
import torch

import torchalg.sparse.preconditioners.amg  # noqa: F401  (registers the native cycle compiler)
from torchalg.multigrid.hierarchy import Compiled, TorchCycle
from torchalg.preconditioners.implementations.pod import coarse_only_pod_preconditioner
from torchalg.utils.spans import CoarseBasis

ROUNDING = 1e-10


def _dense_projection(matrix: torch.Tensor, basis: CoarseBasis, rhs: torch.Tensor) -> torch.Tensor:
    phi = basis.basis
    return phi @ torch.linalg.solve(phi.mT @ matrix @ phi, phi.mT @ rhs)


@pytest.fixture(params=["csr", "dense"])
def layout(request: pytest.FixtureRequest) -> str:
    """The matrix layout: float64 CSR is native, strided is the torch path."""
    return request.param


@pytest.fixture
def layout_matrix(
    layout: str, coarse_laplacian_dense: torch.Tensor, coarse_laplacian_csr: torch.Tensor
) -> torch.Tensor:
    """The Laplacian in ``layout``."""
    return coarse_laplacian_csr if layout == "csr" else coarse_laplacian_dense


def test_apply_equals_dense_projection(
    layout_matrix: torch.Tensor,
    coarse_laplacian_dense: torch.Tensor,
    coarse_basis: CoarseBasis,
    coarse_residual: torch.Tensor,
) -> None:
    preconditioner = coarse_only_pod_preconditioner(coarse_basis).setup(layout_matrix)
    expected = _dense_projection(coarse_laplacian_dense, coarse_basis, coarse_residual)
    torch.testing.assert_close(
        preconditioner.apply(coarse_residual), expected, rtol=ROUNDING, atol=ROUNDING
    )


@pytest.fixture
def residual_block(coarse_residual: torch.Tensor) -> torch.Tensor:
    """Two distinct right-hand-side columns derived from ``coarse_residual``."""
    return torch.stack([coarse_residual, 2.0 * coarse_residual.flip(0)], dim=1)


def test_apply_equals_dense_projection_for_a_block(
    layout_matrix: torch.Tensor,
    coarse_laplacian_dense: torch.Tensor,
    coarse_basis: CoarseBasis,
    residual_block: torch.Tensor,
) -> None:
    preconditioner = coarse_only_pod_preconditioner(coarse_basis).setup(layout_matrix)
    expected = _dense_projection(coarse_laplacian_dense, coarse_basis, residual_block)
    torch.testing.assert_close(
        preconditioner.apply(residual_block), expected, rtol=ROUNDING, atol=ROUNDING
    )


def test_form_follows_the_layout(
    layout: str, layout_matrix: torch.Tensor, coarse_basis: CoarseBasis
) -> None:
    form = coarse_only_pod_preconditioner(coarse_basis).setup(layout_matrix).cycle_form()
    assert isinstance(form, Compiled if layout == "csr" else TorchCycle)


def test_not_flexible(coarse_basis: CoarseBasis) -> None:
    assert not coarse_only_pod_preconditioner(coarse_basis).requires_flexible_cg
