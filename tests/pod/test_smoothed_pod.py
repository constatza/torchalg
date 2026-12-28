"""Tests for ``smoothed_pod_preconditioner``: ``B_TL = M``, coarse-only POD, ``M``."""

from __future__ import annotations

import pytest
import torch

import torchalg.sparse.preconditioners.amg  # noqa: F401  (registers the native compilers)
from tests.support.depth import capped_at
from torchalg import LoopPolicy, pcg
from torchalg.models.execution import NativeApply, NativeLoop, NativeLoopUnavailable
from torchalg.multigrid.amg import AMGPreconditioner
from torchalg.multigrid.hierarchy import Compiled
from torchalg.multigrid.multiplicative import MultiplicativeComposite
from torchalg.preconditioners.implementations.pod import smoothed_pod_preconditioner
from torchalg.sparse.preconditioners.amg.bootcmatch import BootCMatchPreconditioner
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.utils.spans import CoarseBasis

FORMULA_ATOL = 1e-10
"""Native composite against the dense formula; both are float64 on a 144-dof problem."""
SOLVE_RTOL = 1e-8
"""PCG relative residual target."""
RESIDUAL_SLACK = 10.0
"""The true residual may exceed the recursive one PCG stops on by rounding drift."""


def _dense_operator(preconditioner: AMGPreconditioner, size: int) -> torch.Tensor:
    """The matrix of a fixed linear preconditioner, column by column from the identity."""
    identity = torch.eye(size, dtype=torch.float64)
    return torch.stack([preconditioner.apply(column) for column in identity], dim=1)


@pytest.fixture
def relaxation() -> AMGPreconditioner:
    """Two-level SA V(1,1) on the sparse tree: the whole-preconditioner smoother ``M``."""
    return vcycle_amg(depth=capped_at(2), n_pre=1, n_post=1)


@pytest.fixture
def smoothed(
    relaxation: AMGPreconditioner, coarse_basis: CoarseBasis, coarse_laplacian_csr: torch.Tensor
) -> MultiplicativeComposite:
    """``B_TL`` set up on the native-contract Laplacian."""
    return smoothed_pod_preconditioner(relaxation, coarse_basis).setup(coarse_laplacian_csr)


@pytest.fixture
def two_level_formula(
    relaxation: AMGPreconditioner,
    smoothed: MultiplicativeComposite,
    coarse_basis: CoarseBasis,
    coarse_laplacian_dense: torch.Tensor,
    coarse_laplacian_csr: torch.Tensor,
    coarse_residual: torch.Tensor,
) -> torch.Tensor:
    """``z = M r``, ``z += C (r - A z)``, ``z += M (r - A z)`` with dense ``M`` and ``C``.

    ``smoothed`` owns a copy of ``relaxation``, so this one is set up on the same matrix.
    """
    del smoothed
    relaxation.setup(coarse_laplacian_csr)
    a = coarse_laplacian_dense
    m = _dense_operator(relaxation, a.shape[0])
    phi = coarse_basis.basis
    c = phi @ torch.linalg.solve(phi.mT @ a @ phi, phi.mT)
    r = coarse_residual
    z = m @ r
    z = z + c @ (r - a @ z)
    return z + m @ (r - a @ z)


def test_compiles_natively(smoothed: MultiplicativeComposite) -> None:
    """On float64 CPU CSR both components compile, so the composite does."""
    assert isinstance(smoothed.cycle_form(), Compiled)


def test_apply_equals_the_two_level_formula(
    smoothed: MultiplicativeComposite,
    two_level_formula: torch.Tensor,
    coarse_residual: torch.Tensor,
) -> None:
    """The native apply is ``M, C, M`` multiplicatively, to rounding."""
    torch.testing.assert_close(
        smoothed.apply(coarse_residual), two_level_formula, atol=FORMULA_ATOL, rtol=0.0
    )


def test_pcg_converges(
    smoothed: MultiplicativeComposite,
    coarse_laplacian_csr: torch.Tensor,
    coarse_residual: torch.Tensor,
) -> None:
    """``B_TL`` is SPD for a symmetric ``M``, so PCG converges with it."""
    solution, result = pcg(
        coarse_laplacian_csr,
        coarse_residual,
        preconditioner=smoothed,
        rtol=SOLVE_RTOL,
        loop=LoopPolicy.NATIVE,
    )
    assert result.converged
    assert result.execution.loop == NativeLoop(NativeApply.CYCLE)
    residual = coarse_residual - coarse_laplacian_csr @ solution
    bound = RESIDUAL_SLACK * SOLVE_RTOL * torch.linalg.vector_norm(coarse_residual)
    assert torch.linalg.vector_norm(residual) <= bound


def test_a_bootcmatch_relaxation_cannot_run_natively(
    coarse_basis: CoarseBasis, coarse_laplacian_csr: torch.Tensor, coarse_residual: torch.Tensor
) -> None:
    """A multi-hierarchy ``M`` compiles to a composite handle, which the composite refuses."""
    composite = smoothed_pod_preconditioner(BootCMatchPreconditioner(), coarse_basis)
    composite.setup(coarse_laplacian_csr)
    with pytest.raises(NativeLoopUnavailable):
        composite.apply(coarse_residual)
