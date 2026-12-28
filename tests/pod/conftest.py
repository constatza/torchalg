"""Fixtures for deflated PCG and the Tang et al. 2010 check.

The check is journal TANG2010:0002: a 1-D Laplacian plus a random diagonal, with a random
deflation / coarse basis and the exact Jacobi damping ``1 / rho(D^-1 A)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from tests.support.depth import capped_at
from torchalg.preconditioners.base import Identity, Linearity, Preconditioner
from torchalg.preconditioners.implementations import JacobiPreconditioner
from torchalg.preconditioners.implementations.callable import CallablePreconditioner
from torchalg.preconditioners.implementations.pod import smoothed_pod_preconditioner
from torchalg.preconditioners.implementations.pod.generators import (
    DampedSubspace,
    PlainCGErrors,
    PreconditionedCGErrors,
    SmoothedOperator,
    SnapshotSource,
)
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.sparse.preconditioners.ic0 import IC0Preconditioner
from torchalg.sparse.preconditioners.ilu import ILUPreconditioner
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner as SparseJacobi
from torchalg.utils.spans import CoarseBasis

TANG_SIZE = 60
TANG_RANK = 5
TANG_SEED = 0
TANG_DIAGONAL_SHIFT = 0.5


@dataclass(frozen=True, slots=True)
class TangProblem:
    """The check of journal TANG2010:0002: 1-D Laplacian plus a random diagonal.

    Attributes:
        matrix: ``(60, 60)`` SPD matrix.
        basis: Random ``(60, 5)`` deflation / coarse basis ``Z`` (not orthonormal).
        rho: Exact ``rho(D^-1 A)``, so ``omega = 1`` damping is ``1 / rho``.
    """

    matrix: torch.Tensor
    basis: torch.Tensor
    rho: float


@pytest.fixture
def tang_problem() -> TangProblem:
    """Matrix, basis and exact ``rho`` of the TANG2010:0002 check (numpy seed 0)."""
    rng = np.random.default_rng(TANG_SEED)
    n = TANG_SIZE
    matrix = np.diag(2 * np.ones(n)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)
    matrix += np.diag(rng.uniform(0, TANG_DIAGONAL_SHIFT, n))
    basis = rng.standard_normal((n, TANG_RANK))
    rho = float(np.max(np.abs(np.linalg.eigvals(matrix / np.diag(matrix)[:, None]))))
    return TangProblem(torch.from_numpy(matrix), torch.from_numpy(basis), rho)


@pytest.fixture(params=["strided", "csr"])
def tang_matrix_any_layout(
    request: pytest.FixtureRequest, tang_problem: TangProblem
) -> torch.Tensor:
    """The Tang matrix, dense or as its CSR twin."""
    if request.param == "csr":
        return tang_problem.matrix.to_sparse_csr()
    return tang_problem.matrix


@pytest.fixture
def tang_rhs(tang_problem: TangProblem, test_seed: int) -> torch.Tensor:
    """Seeded right-hand side for the deflated solves."""
    generator = torch.Generator().manual_seed(test_seed)
    return torch.randn(TANG_SIZE, dtype=tang_problem.matrix.dtype, generator=generator)


NONSYMMETRIC_OFFSET = 0.1
"""Weight of the strictly upper-triangular term that breaks the symmetry of the Tang matrix."""


@pytest.fixture
def tang_initial_guess(tang_problem: TangProblem, test_seed: int) -> torch.Tensor:
    """Seeded initial ``x_hat`` for the deflated solves, distinct from ``tang_rhs``."""
    generator = torch.Generator().manual_seed(test_seed + 1)
    return torch.randn(TANG_SIZE, dtype=tang_problem.matrix.dtype, generator=generator)


@pytest.fixture
def tang_zero_rhs(tang_problem: TangProblem) -> torch.Tensor:
    """Zero right-hand side of the Tang system."""
    return torch.zeros(TANG_SIZE, dtype=tang_problem.matrix.dtype)


@pytest.fixture
def tang_duplicate_basis(tang_problem: TangProblem) -> torch.Tensor:
    """The Tang basis with its second column repeating the first: rank deficient."""
    basis = tang_problem.basis.clone()
    basis[:, 1] = basis[:, 0]
    return basis


@pytest.fixture
def tang_negative_matrix(tang_problem: TangProblem) -> torch.Tensor:
    """Negative of the Tang matrix: symmetric, not positive definite."""
    return -tang_problem.matrix


@pytest.fixture
def tang_nonsymmetric_matrix(tang_problem: TangProblem) -> torch.Tensor:
    """The Tang matrix plus an upper-triangular term: nonsymmetric, lower triangle unchanged."""
    upper = torch.triu(torch.ones_like(tang_problem.matrix), diagonal=1)
    return tang_problem.matrix + NONSYMMETRIC_OFFSET * upper


TANG_SMALLEST_MODES = 5
"""Number of smallest eigenvectors of the Tang matrix used as a nontrivial deflation basis."""


@pytest.fixture
def tang_smallest_modes(tang_problem: TangProblem) -> torch.Tensor:
    """Eigenvectors of the Tang matrix for its ``TANG_SMALLEST_MODES`` smallest eigenvalues."""
    _, eigenvectors = torch.linalg.eigh(tang_problem.matrix)
    return eigenvectors[:, :TANG_SMALLEST_MODES].contiguous()


@pytest.fixture
def tang_empty_basis(tang_problem: TangProblem) -> torch.Tensor:
    """A basis with zero columns."""
    return tang_problem.basis[:, :0]


@pytest.fixture
def tang_vector_basis(tang_problem: TangProblem) -> torch.Tensor:
    """A one-dimensional basis: one deflation vector without the column axis."""
    return tang_problem.basis[:, 0]


@pytest.fixture
def tang_cube_basis(tang_problem: TangProblem) -> torch.Tensor:
    """A three-dimensional basis ``(n, k, 1)``."""
    return tang_problem.basis.unsqueeze(-1)


TINY_SCALE = 1e-12
"""Scale that puts every entry of ``E`` far below the absolute ``1e-8`` of ``allclose``."""


@pytest.fixture
def tang_tiny_matrix(tang_problem: TangProblem) -> torch.Tensor:
    """The Tang matrix scaled by ``TINY_SCALE``: symmetric, with tiny entries."""
    return TINY_SCALE * tang_problem.matrix


@pytest.fixture
def tang_tiny_nonsymmetric_matrix(tang_nonsymmetric_matrix: torch.Tensor) -> torch.Tensor:
    """The nonsymmetric Tang matrix scaled by ``TINY_SCALE``: the same verdict as unscaled."""
    return TINY_SCALE * tang_nonsymmetric_matrix


LOW_MODE_SIZE = 16_000
"""Rows of the 1-D Laplacian whose lowest modes expose a max-entry symmetry test: there the
rounding asymmetry of ``Z^T A Z`` is about 39 ``eps * max|E|``."""
LOW_MODE_COUNT = 16


@dataclass(frozen=True, slots=True)
class LowModeProblem:
    """1-D Dirichlet Laplacian (CSR) and its ``LOW_MODE_COUNT`` lowest exact eigenvectors.

    ``E = Z^T A Z`` holds only the smallest eigenvalues, so its entries are far below
    ``||A||``, while the rounding of ``A Z`` scales with ``||A||``.

    Attributes:
        matrix: ``(LOW_MODE_SIZE, LOW_MODE_SIZE)`` float64 CSR matrix.
        basis: Orthonormal sine modes, shape ``(LOW_MODE_SIZE, LOW_MODE_COUNT)``.
    """

    matrix: torch.Tensor
    basis: torch.Tensor


@pytest.fixture(scope="module")
def low_mode_problem() -> LowModeProblem:
    """The 1-D Laplacian ``tridiag(-1, 2, -1)`` and its lowest sine modes."""
    n = LOW_MODE_SIZE
    index = torch.arange(n)
    rows = torch.cat([index, index[:-1], index[1:]])
    cols = torch.cat([index, index[1:], index[:-1]])
    values = torch.cat([torch.full((n,), 2.0), -torch.ones(n - 1), -torch.ones(n - 1)]).double()
    matrix = (
        torch.sparse_coo_tensor(torch.stack([rows, cols]), values, (n, n), check_invariants=False)
        .coalesce()
        .to_sparse_csr()
    )
    grid = torch.arange(1, n + 1, dtype=torch.float64) / (n + 1)
    modes = torch.stack(
        [torch.sin(j * torch.pi * grid) for j in range(1, LOW_MODE_COUNT + 1)], dim=1
    )
    return LowModeProblem(matrix, modes / torch.linalg.vector_norm(modes, dim=0))


GENERATOR_GRID = 8
"""Side of the 2-D Laplacian grid behind the snapshot-generator problems (``n = 64``)."""
GENERATOR_WIDTH = 6
"""Columns per problem of the damped iteration."""
GENERATOR_SWEEPS = 12
"""Damping sweeps of the damped iteration."""
GENERATOR_COUNT = 5
"""Random vectors per problem of the PCG error snapshots."""
GENERATOR_STEPS = 4
"""PCG iterations of the PCG error snapshots."""
GENERATOR_SEED = 7
"""Base seed of both generators."""
SMALL_SIZE = 4
"""Side of the tiny matrix that mismatches the generator problems' size."""


def _grid_laplacian(side: int) -> torch.Tensor:
    """Dense float64 5-point Laplacian on a ``side x side`` grid."""
    line = 2 * torch.eye(side, dtype=torch.float64)
    line -= torch.diag(torch.ones(side - 1, dtype=torch.float64), 1)
    line -= torch.diag(torch.ones(side - 1, dtype=torch.float64), -1)
    eye = torch.eye(side, dtype=torch.float64)
    return torch.kron(line, eye) + torch.kron(eye, line)


@pytest.fixture
def generator_matrix() -> torch.Tensor:
    """Dense 2-D Laplacian, ``(64, 64)``."""
    return _grid_laplacian(GENERATOR_GRID)


@pytest.fixture
def generator_matrix_shifted(generator_matrix: torch.Tensor) -> torch.Tensor:
    """A second SPD problem of the same size: the Laplacian plus a diagonal shift."""
    return generator_matrix + 0.5 * torch.eye(generator_matrix.shape[0], dtype=torch.float64)


@pytest.fixture
def smoothed_dense(generator_matrix: torch.Tensor) -> SmoothedOperator:
    """Dense Laplacian with its Jacobi preconditioner."""
    return SmoothedOperator(generator_matrix, JacobiPreconditioner().setup(generator_matrix))


@pytest.fixture
def smoothed_csr(generator_matrix: torch.Tensor) -> SmoothedOperator:
    """CSR twin of ``smoothed_dense``."""
    csr = generator_matrix.to_sparse_csr()
    return SmoothedOperator(csr, SparseJacobi().setup(csr))


@pytest.fixture
def smoothed_shifted(generator_matrix_shifted: torch.Tensor) -> SmoothedOperator:
    """Second dense problem for the pooling tests."""
    return SmoothedOperator(
        generator_matrix_shifted, JacobiPreconditioner().setup(generator_matrix_shifted)
    )


GENERATOR_COARSE_RANK = 4
"""Columns of the random coarse basis behind the composite generator problem."""


def _generator_composite(csr: torch.Tensor) -> Preconditioner:
    """``B_TL`` (an SA V-cycle smoother around a random rank-4 coarse correction) on ``csr``."""
    generator = torch.Generator().manual_seed(GENERATOR_SEED)
    basis = torch.randn(csr.shape[0], GENERATOR_COARSE_RANK, dtype=csr.dtype, generator=generator)
    relaxation = vcycle_amg(depth=capped_at(2), n_pre=1, n_post=1)
    return smoothed_pod_preconditioner(relaxation, CoarseBasis(basis)).setup(csr)


_NATIVE_PRECONDITIONERS = {
    "identity": lambda csr: Identity().setup(csr),
    "jacobi": lambda csr: SparseJacobi().setup(csr),
    "ic0": lambda csr: IC0Preconditioner().setup(csr),
    "ilu": lambda csr: ILUPreconditioner().setup(csr),
    "amg": lambda csr: vcycle_amg(depth=capped_at(2), n_pre=1, n_post=1).setup(csr),
    "composite": _generator_composite,
}


@pytest.fixture(params=sorted(_NATIVE_PRECONDITIONERS))
def smoothed_native(
    request: pytest.FixtureRequest, generator_matrix: torch.Tensor
) -> SmoothedOperator:
    """The CSR Laplacian with each preconditioner the native damped loop applies itself."""
    csr = generator_matrix.to_sparse_csr()
    return SmoothedOperator(csr, _NATIVE_PRECONDITIONERS[request.param](csr))


@pytest.fixture
def smoothed_unexportable(generator_matrix: torch.Tensor) -> SmoothedOperator:
    """The CSR Laplacian with a preconditioner that has no native export."""
    csr = generator_matrix.to_sparse_csr()
    callable_m = CallablePreconditioner(lambda r: r, Linearity.LINEAR).setup()
    return SmoothedOperator(csr, callable_m)


@pytest.fixture
def smoothed_small() -> SmoothedOperator:
    """A ``SMALL_SIZE`` diagonal problem, of a different size than the generator problems."""
    small = torch.eye(SMALL_SIZE, dtype=torch.float64) * 2
    return SmoothedOperator(small, JacobiPreconditioner().setup(small))


@pytest.fixture
def smoothed_float32(smoothed_dense: SmoothedOperator) -> SmoothedOperator:
    """The dense generator problem in float32, of a different dtype."""
    matrix = smoothed_dense.matrix.float()
    return SmoothedOperator(matrix, JacobiPreconditioner().setup(matrix))


@pytest.fixture
def non_square_matrix() -> torch.Tensor:
    """A 3 x 4 matrix."""
    return torch.ones(3, 4, dtype=torch.float64)


@pytest.fixture
def smoothed_requires_grad(smoothed_dense: SmoothedOperator) -> SmoothedOperator:
    """The dense generator problem whose matrix requires grad."""
    matrix = smoothed_dense.matrix.clone().requires_grad_()
    return SmoothedOperator(matrix, smoothed_dense.preconditioner)


LOCAL_GRID = 24
"""Side of the anisotropic grid behind the local-prolongator family (``n = 576``)."""
LOCAL_THETA = 0.08
"""Strength threshold of the family's SA smoother and of the learned prolongator."""
LOCAL_CONSTRUCTION_RATIOS = (1e-2, 3e-2, 1e-1)
"""Weak-direction coefficient of each construction member."""
LOCAL_HELD_OUT_RATIOS = (2e-2, 6e-2)
"""Weak-direction coefficient of each held-out member, between the construction ones."""
LOCAL_SNAPSHOTS = 8
"""Error vectors per construction member, and the width of the damped block."""
LOCAL_CG_STEPS = 4
"""CG iterations of each snapshot, and the sweeps of the damped block."""
LOCAL_QR_EVERY = 2
"""Sweeps between two QR passes of the damped block."""
LOCAL_SEED = 0
"""Base seed of the local-prolongator fits."""
LOCAL_SOURCES: dict[str, SnapshotSource] = {
    "plain-cg": PlainCGErrors(LOCAL_CG_STEPS, LOCAL_SNAPSHOTS),
    "pcg": PreconditionedCGErrors(LOCAL_CG_STEPS, LOCAL_SNAPSHOTS),
    "damped": DampedSubspace(LOCAL_SNAPSHOTS, LOCAL_CG_STEPS, LOCAL_QR_EVERY),
}
"""One source of each kind, all of trial dimension ``LOCAL_SNAPSHOTS``."""


def anisotropic_matrix(ratio: float) -> torch.Tensor:
    """CSR 5-point operator ``-u_xx - ratio u_yy`` on a ``LOCAL_GRID`` square, Dirichlet."""
    line = 2 * torch.eye(LOCAL_GRID, dtype=torch.float64)
    line -= torch.diag(torch.ones(LOCAL_GRID - 1, dtype=torch.float64), 1)
    line -= torch.diag(torch.ones(LOCAL_GRID - 1, dtype=torch.float64), -1)
    eye = torch.eye(LOCAL_GRID, dtype=torch.float64)
    return (torch.kron(line, eye) + ratio * torch.kron(eye, line)).to_sparse_csr()


@pytest.fixture
def local_construction() -> list[SmoothedOperator]:
    """Anisotropic members, each with the SA V-cycle set up on it."""
    members = []
    for ratio in LOCAL_CONSTRUCTION_RATIOS:
        matrix = anisotropic_matrix(ratio)
        members.append(
            SmoothedOperator(
                matrix, vcycle_amg(theta=LOCAL_THETA, depth=capped_at(3)).setup(matrix)
            )
        )
    return members


@pytest.fixture(params=sorted(LOCAL_SOURCES))
def local_source(request: pytest.FixtureRequest) -> SnapshotSource:
    """Each snapshot source in turn."""
    return LOCAL_SOURCES[request.param]


@pytest.fixture
def local_held_out() -> list[torch.Tensor]:
    """Anisotropic matrices of the family that no fit saw."""
    return [anisotropic_matrix(ratio) for ratio in LOCAL_HELD_OUT_RATIOS]


LOCAL_WIDE_CANDIDATES = 8
"""Candidate columns of the wide fit: more than an aggregate of the family has dofs."""


@pytest.fixture
def seeded_vector() -> Callable[[int, torch.dtype, int], torch.Tensor]:
    """Factory of reproducible standard-normal vectors: ``(length, dtype, seed)``."""

    def make(length: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
        return torch.randn(length, dtype=dtype, generator=torch.Generator().manual_seed(seed))

    return make


@pytest.fixture
def constant_span() -> torch.Tensor:
    """A learned span that is constant on every aggregate: no learned direction exists."""
    return torch.ones(LOCAL_GRID**2, 1, dtype=torch.float64) / LOCAL_GRID


@pytest.fixture
def wide_span() -> torch.Tensor:
    """Orthonormal random span of ``LOCAL_WIDE_CANDIDATES`` columns, wider than an aggregate."""
    noise = torch.randn(
        LOCAL_GRID**2,
        LOCAL_WIDE_CANDIDATES,
        dtype=torch.float64,
        generator=torch.Generator().manual_seed(0),
    )
    return torch.linalg.qr(noise).Q


@pytest.fixture
def nan_span(wide_span: torch.Tensor) -> torch.Tensor:
    """A span with a non-finite entry."""
    return wide_span * torch.nan
