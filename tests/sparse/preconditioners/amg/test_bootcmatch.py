"""End-to-end PCG convergence test for ``BootCMatchPreconditioner`` (sparse-CSR).

Sparse-CSR sibling of
``tests/solver/preconditioners/implementations/amg/test_bootcmatch.py`` -
correctness/convergence only, same acceptance criteria.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import pytest
import torch

from torchalg import LoopPolicy, pcg
from torchalg.multigrid.bootcmatch_setup import toms_max_coarse
from torchalg.preconditioners.implementations.amg.bootcmatch import (
    BootCMatchPreconditioner as DenseBootCMatchPreconditioner,
)
from torchalg.sparse.preconditioners.amg.bootcmatch import BootCMatchPreconditioner


def test_pcg_converges_with_bootcmatch_preconditioner(
    poisson_1d_large_dense: torch.Tensor, poisson_1d_large_rhs: torch.Tensor
) -> None:
    sparse_matrix = poisson_1d_large_dense.to_sparse_csr()
    preconditioner = BootCMatchPreconditioner(
        seed=3,
        max_levels=4,
        max_coarse=4,
        k_max=4,
        rho_desired=0.8,
        max_hierarchies=3,
    )
    preconditioner.setup(sparse_matrix)

    assert not preconditioner.requires_flexible_cg
    assert len(preconditioner.hierarchies) >= 1

    solution, info = pcg(
        sparse_matrix,
        poisson_1d_large_rhs,
        preconditioner=preconditioner,
        rtol=1e-8,
        maxiter=200,
        # A BootCMatch composite has no native form yet.
        loop=LoopPolicy.TORCH,
    )

    assert info.converged
    residual_norm = torch.linalg.norm(poisson_1d_large_rhs - poisson_1d_large_dense @ solution)
    assert residual_norm < 1e-6


@pytest.fixture
def poisson_2d_30_dense(
    anisotropic_2d_factory: Callable[[int, float], torch.Tensor],
) -> torch.Tensor:
    """Dense 900x900 2-D Poisson matrix: above the 40 n^(1/3) coarse bound, so it coarsens."""
    return anisotropic_2d_factory(30, 1.0)


@pytest.fixture
def poisson_2d_30_residual(poisson_2d_30_dense: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(5)
    n = poisson_2d_30_dense.shape[0]
    return torch.randn(n, dtype=poisson_2d_30_dense.dtype, generator=generator)


def test_default_bootcmatch_matches_the_dense_oracle(
    poisson_2d_30_dense: torch.Tensor, poisson_2d_30_residual: torch.Tensor
) -> None:
    dense = DenseBootCMatchPreconditioner(seed=0).setup(poisson_2d_30_dense)
    sparse = BootCMatchPreconditioner(seed=0).setup(poisson_2d_30_dense.to_sparse_csr())

    dense_sizes = [[level.matrix.shape[0] for level in h.levels.levels] for h in dense.hierarchies]
    sparse_sizes = [
        [level.matrix.shape[0] for level in h.levels.levels] for h in sparse.hierarchies
    ]
    assert sparse_sizes == dense_sizes
    for dense_h, sparse_h in zip(dense.hierarchies, sparse.hierarchies, strict=True):
        for dense_level, sparse_level in zip(
            dense_h.levels.levels, sparse_h.levels.levels, strict=True
        ):
            torch.testing.assert_close(sparse_level.matrix.to_dense(), dense_level.matrix)
    torch.testing.assert_close(
        sparse.apply(poisson_2d_30_residual), dense.apply(poisson_2d_30_residual)
    )


def test_default_coarsens_by_double_pairs_to_the_toms_bound(
    poisson_2d_30_dense: torch.Tensor,
) -> None:
    n = poisson_2d_30_dense.shape[0]
    preconditioner = BootCMatchPreconditioner(seed=0).setup(poisson_2d_30_dense.to_sparse_csr())

    sizes = [level.matrix.shape[0] for level in preconditioner.hierarchies[0].levels.levels]

    assert sizes[-1] <= toms_max_coarse(n) < sizes[-2]
    assert all(fine >= 3 * coarse for fine, coarse in itertools.pairwise(sizes))
