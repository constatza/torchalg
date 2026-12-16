"""Session-wide fixtures shared across the torchalg test suite.

Solver-specific fixtures (SPD matrices, RHS vectors, tolerance tiers,
preconditioner factories, ...) live in ``tests/solver/conftest.py``.
Benchmark/exactness fixtures and helpers live in
``tests/benchmarks/exactness/conftest.py``. This module mostly holds
fixtures that are generic across the whole suite: the fixed random seed and
the numpy -> torch adapter layer that later-stage torch tests will use to
consume the same numpy data the scipy oracle sees. It also hosts
``poisson_1d_factory`` (Stage 5, AMG): not itself suite-generic, but placed
here anyway because it is the only conftest that is an ancestor of both its
consumers (``tests/solver/preconditioners/implementations/test_amg.py`` and
``tests/benchmarks/preconditioners/test_amg_variants.py``). The
``reference_matrix`` family (SciPy/PyAMG parity inputs) lives here for the
same reason: the dense and the sparse ``test_reference_parity.py`` share it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np
import pyamg
import pyamg.aggregation.adaptive
import pyamg.aggregation.aggregation
import pytest
import torch
from pyamg.multilevel import MultilevelSolver

from tests.support.pyamg_reference import (
    PARITY_PROBLEM_NAMES,
    ParityProblem,
    sorted_aggregation,
)
from tests.support.pyamg_reference import (
    parity_problem as build_parity_problem,
)
from torchalg.sparse.preconditioners.amg._jacobi_omega import _seeded_draw
from torchalg.utils.spans import CoarseBasis
from torchalg.utils.tentative import ScalarTentative

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


class ToTorch(Protocol):
    """Callable shape of the ``to_torch`` fixture: array (+ optional dtype override) -> tensor."""

    def __call__(self, array: NDArray, dtype: torch.dtype | None = None) -> torch.Tensor: ...


TEST_SEED = 42
"""Fixed random seed for reproducible fixture data (reference convention)."""


@pytest.fixture
def test_seed() -> int:
    """Fixed random seed for reproducible fixture data.

    Returns:
        The seed value, matching the reference test suite's convention of
        seeding ``np.random.default_rng`` with 42.
    """
    return TEST_SEED


@pytest.fixture
def torch_dtype() -> torch.dtype:
    """Default dtype for torch-side fixture data.

    Returns:
        ``torch.float64``, matching the reference's float64-first numerics,
        which is required for correctness parity against the scipy oracle.
    """
    return torch.float64


@pytest.fixture
def to_torch(torch_dtype: torch.dtype) -> ToTorch:
    """Adapter converting a numpy fixture array into an independent torch tensor.

    The base SPD matrix / RHS / system fixtures (``tests/solver/conftest.py``)
    stay plain numpy so they are bit-identical inputs to both the scipy
    oracle and the torch code under test; this fixture is the single,
    explicit bridge from that shared numpy data into a torch tensor.

    Args:
        torch_dtype: Default dtype to convert into.

    Returns:
        Callable ``(array, dtype=None) -> torch.Tensor`` that returns a
        cloned tensor (never a view into the numpy array), so mutating the
        tensor in a torch-side test can never corrupt the shared numpy
        fixture data.
    """

    def _to_torch(array: NDArray, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Convert a numpy array to a cloned torch tensor.

        Args:
            array: Source numpy array.
            dtype: Target torch dtype; defaults to ``torch_dtype``.

        Returns:
            Cloned torch tensor with no aliasing to ``array``.
        """
        return torch.from_numpy(np.asarray(array)).to(dtype=dtype or torch_dtype).clone()

    return _to_torch


@pytest.fixture
def poisson_1d_factory(torch_dtype: torch.dtype) -> Callable[[int], torch.Tensor]:
    """Factory building a 1D Poisson matrix (tridiagonal [-1, 2, -1]) of size n.

    Shared between ``tests/solver/preconditioners/implementations/test_amg.py``
    (fixed size, AMG unit tests) and
    ``tests/benchmarks/preconditioners/test_amg_variants.py`` (varying sizes,
    AMG benchmark tests) - consolidated here rather than duplicated per-file
    (the reference duplicates a ``_poisson_1d`` helper across both test
    files; this repo's DRY convention keeps a single source of truth
    instead). Lives in the root conftest, not ``tests/solver/conftest.py``,
    because it is the only conftest that is an ancestor of both consumer
    directories.

    Args:
        torch_dtype: Default dtype for the returned matrix.

    Returns:
        Callable ``(n) -> torch.Tensor`` building a dense ``(n, n)`` SPD
        tridiagonal matrix with diagonal 2 and off-diagonals -1.
    """

    def _factory(n: int) -> torch.Tensor:
        """Build the ``(n, n)`` 1D Poisson matrix.

        Args:
            n: System size.

        Returns:
            Dense SPD tridiagonal matrix, diag=2, off-diag=-1.
        """
        return (
            2 * torch.eye(n, dtype=torch_dtype)
            - torch.diag(torch.ones(n - 1, dtype=torch_dtype), 1)
            - torch.diag(torch.ones(n - 1, dtype=torch_dtype), -1)
        )

    return _factory


@pytest.fixture
def anisotropic_2d_factory(torch_dtype: torch.dtype) -> Callable[[int, float], torch.Tensor]:
    """Factory building a 2D anisotropic Poisson matrix on an ``nx x nx`` grid.

    ``A = kron(I, T) + eps * kron(T, I)`` with ``T`` the 1D Poisson stencil
    ``[-1, 2, -1]``; ``eps = 1`` is isotropic, ``eps << 1`` is strongly
    anisotropic (the classic case where a constant near-null vector alone is
    not enough for aggregation AMG).

    Returns:
        Callable ``(nx, eps) -> (nx*nx, nx*nx)`` SPD matrix.
    """

    def build(nx: int, eps: float) -> torch.Tensor:
        stencil = 2.0 * torch.eye(nx, dtype=torch_dtype)
        stencil -= torch.diag(torch.ones(nx - 1, dtype=torch_dtype), 1)
        stencil -= torch.diag(torch.ones(nx - 1, dtype=torch_dtype), -1)
        eye = torch.eye(nx, dtype=torch_dtype)
        return torch.kron(eye, stencil) + eps * torch.kron(stencil, eye)

    return build


@pytest.fixture(params=[3, 4], ids=["k=3", "k=n"])
def residual_block(request: pytest.FixtureRequest, torch_dtype: torch.dtype) -> torch.Tensor:
    """Block of residual columns ``(4, k)`` for the 4x4 matrix fixtures.

    ``k = n`` matters: a ``(n,)`` per-row scale broadcast over the last axis
    of an ``(n, n)`` block silently scales columns instead of rows.

    Returns:
        torch.Tensor: Shape ``(4, k)`` with distinct entries.
    """
    columns = request.param
    return torch.arange(1.0, 4 * columns + 1, dtype=torch_dtype).reshape(4, columns)


REFERENCE_RANDOM_SPD_SIZE = 80
"""Order of the seeded random sparse SPD reference-parity matrix."""

REFERENCE_RANDOM_SPD_DENSITY = 0.06
"""Fraction of off-diagonal pairs coupled in the random reference-parity matrix."""


@pytest.fixture
def aniso_2d_reference_matrix(
    anisotropic_2d_factory: Callable[[int, float], torch.Tensor],
) -> torch.Tensor:
    """12x12 anisotropic (eps=0.05) 2D Poisson matrix, 144 unknowns: SciPy/PyAMG parity input."""
    return anisotropic_2d_factory(12, 0.05)


@pytest.fixture
def random_spd_reference_matrix(torch_dtype: torch.dtype, test_seed: int) -> torch.Tensor:
    """Seeded random sparse SPD matrix with spread coupling magnitudes: parity input.

    Negative couplings of random magnitude on a random symmetric pattern make each
    strength threshold cut a different edge set (and leave some nodes isolated);
    a diagonal above the absolute row sum keeps it SPD.
    """
    generator = torch.Generator().manual_seed(test_seed)
    n = REFERENCE_RANDOM_SPD_SIZE
    magnitudes = torch.rand(n, n, generator=generator, dtype=torch_dtype)
    coupled = torch.rand(n, n, generator=generator, dtype=torch_dtype) < (
        REFERENCE_RANDOM_SPD_DENSITY
    )
    upper = torch.triu(torch.where(coupled, -magnitudes, 0.0), diagonal=1)
    off_diagonal = upper + upper.T
    margin = 0.5 + torch.rand(n, generator=generator, dtype=torch_dtype)
    return off_diagonal + torch.diag(off_diagonal.abs().sum(dim=1) + margin)


@pytest.fixture(
    params=["aniso_2d_reference_matrix", "random_spd_reference_matrix"],
    ids=["aniso2d", "random-spd"],
)
def reference_matrix(request: pytest.FixtureRequest) -> torch.Tensor:
    """Each SciPy/PyAMG parity input in turn, dense (the sparse tree converts it to CSR)."""
    return request.getfixturevalue(request.param)


@pytest.fixture
def reference_iterate_pair(
    reference_matrix: torch.Tensor, test_seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded ``(x, b)``: a starting iterate and a right-hand side for ``reference_matrix``."""
    generator = torch.Generator().manual_seed(test_seed + 1)
    n = reference_matrix.shape[0]
    return (
        torch.randn(n, generator=generator, dtype=reference_matrix.dtype),
        torch.randn(n, generator=generator, dtype=reference_matrix.dtype),
    )


@pytest.fixture(params=list(ScalarTentative), ids=lambda basis: basis.name.lower())
def tentative(request: pytest.FixtureRequest) -> ScalarTentative:
    """Each single-candidate tentative basis of ``AggregationCoarsening``."""
    return request.param


@pytest.fixture
def isolated_diagonal(torch_dtype: torch.dtype) -> torch.Tensor:
    """Diagonal SPD matrix: no off-diagonal coupling, so every aggregation node is isolated."""
    return torch.diag(torch.arange(1, 7, dtype=torch_dtype))


@pytest.fixture
def reference_constant_candidate(reference_matrix: torch.Tensor) -> torch.Tensor:
    """The constant near-null-space candidate ``(n, 1)`` smoothed aggregation starts from."""
    return torch.ones(reference_matrix.shape[0], 1, dtype=reference_matrix.dtype)


BLOCK_NODE_DOFS = 3
"""Dofs per node of ``block_reference_matrix`` (PyAMG reads it as 3x3 BSR)."""


@pytest.fixture
def block_reference_matrix(torch_dtype: torch.dtype, test_seed: int) -> torch.Tensor:
    """Seeded 30x30 SPD matrix of 10 nodes x 3 dofs with thresholded, uneven block norms."""
    generator = torch.Generator().manual_seed(test_seed)
    raw = torch.randn(30, 30, generator=generator, dtype=torch_dtype)
    matrix = raw @ raw.T + 30 * torch.eye(30, dtype=torch_dtype)
    matrix[torch.abs(matrix) < 4.0] = 0.0
    return matrix.fill_diagonal_(30.0)


@pytest.fixture
def block_reference_candidates(
    block_reference_matrix: torch.Tensor, test_seed: int
) -> torch.Tensor:
    """Seeded near-null-space candidates ``(30, 3)`` for ``block_reference_matrix``."""
    generator = torch.Generator().manual_seed(test_seed + 2)
    return torch.randn(
        block_reference_matrix.shape[0],
        BLOCK_NODE_DOFS,
        generator=generator,
        dtype=block_reference_matrix.dtype,
    )


@pytest.fixture
def block_reference_iterate_pair(
    block_reference_matrix: torch.Tensor, test_seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded ``(x, b)`` for ``block_reference_matrix``, columns ``(30, 2)``."""
    generator = torch.Generator().manual_seed(test_seed + 3)
    shape = (block_reference_matrix.shape[0], 2)
    return (
        torch.randn(shape, generator=generator, dtype=block_reference_matrix.dtype),
        torch.randn(shape, generator=generator, dtype=block_reference_matrix.dtype),
    )


@pytest.fixture(params=["spd", "singular-block"])
def block_smoothing_matrix(
    request: pytest.FixtureRequest, block_reference_matrix: torch.Tensor
) -> torch.Tensor:
    """``block_reference_matrix``, and a copy whose dof 0 is decoupled to a zero row.

    The copy's first node block is singular (an SA coarse level with a zero candidate
    column has one), so its block inverse is the pseudo-inverse.
    """
    if request.param == "spd":
        return block_reference_matrix
    singular = block_reference_matrix.clone()
    singular[0, :] = 0.0
    singular[:, 0] = 0.0
    return singular


class BlockGaussSeidelOracle(Protocol):
    """Dense symmetric block Gauss-Seidel reference, one node block at a time."""

    def __call__(
        self, matrix: torch.Tensor, block_size: int, rhs: torch.Tensor, x: torch.Tensor, steps: int
    ) -> torch.Tensor: ...


_ORACLE_PINV_RTOL = 1e6 * float(np.finfo(np.float64).eps)
"""PyAMG's ``set_tol(float64)``: block singular values below this times the largest drop."""


@pytest.fixture
def block_gauss_seidel_oracle() -> BlockGaussSeidelOracle:
    """First-principles symmetric block Gauss-Seidel: loop over nodes forward, then backward.

    Node ``I`` takes ``x_I = pinv(A_II) (b_I - sum_{J != I} A_IJ x_J)`` with the newest
    ``x_J``, PyAMG's ``block_gauss_seidel`` update.
    """

    def _sweeps(
        matrix: torch.Tensor, block_size: int, rhs: torch.Tensor, x: torch.Tensor, steps: int
    ) -> torch.Tensor:
        x = x.clone()
        nodes = matrix.shape[0] // block_size
        span = [slice(node * block_size, (node + 1) * block_size) for node in range(nodes)]
        inverses = [torch.linalg.pinv(matrix[rows, rows], rtol=_ORACLE_PINV_RTOL) for rows in span]
        for _ in range(steps):
            for order in (range(nodes), reversed(range(nodes))):
                for node in order:
                    rows = span[node]
                    coupling = matrix[rows] @ x - matrix[rows, rows] @ x[rows]
                    x[rows] = inverses[node] @ (rhs[rows] - coupling)
        return x

    return _sweeps


SCALED_POISSON_GRID = 8
"""Grid side of the symmetrically scaled 2D Poisson fixture (64 unknowns)."""

SCALED_POISSON_DECADES = 2.0
"""The scaling ``D`` spreads over ``10^-2 .. 10^2``, the range that broke the CR rate."""


@pytest.fixture
def symmetrically_scaled_poisson_2d(
    anisotropic_2d_factory: Callable[[int, float], torch.Tensor],
    torch_dtype: torch.dtype,
    test_seed: int,
) -> torch.Tensor:
    """Dense ``D A D``: 8x8 isotropic Poisson scaled by a seeded diagonal ``D``.

    A Euclidean compatible-relaxation rate measured from the first sweep exceeds
    one on this matrix and marks every point coarse; bootstrap AMG must still
    coarsen it.
    """
    generator = torch.Generator().manual_seed(test_seed)
    n = SCALED_POISSON_GRID * SCALED_POISSON_GRID
    exponents = SCALED_POISSON_DECADES * (
        2.0 * torch.rand(n, generator=generator, dtype=torch_dtype) - 1.0
    )
    scaling = 10.0**exponents
    matrix = anisotropic_2d_factory(SCALED_POISSON_GRID, 1.0)
    return scaling[:, None] * matrix * scaling[None, :]


PARITY_ADAPTIVE_SEED = 3
"""NumPy seed of PyAMG's aSA draws, replayed into torchalg by ``replay_draw``."""
PARITY_RHS_SEED = 17


@pytest.fixture(scope="session", params=PARITY_PROBLEM_NAMES)
def parity_problem(request: pytest.FixtureRequest) -> ParityProblem:
    """Each realistic full-hierarchy parity problem in turn (n = 1600 or 1728)."""
    return build_parity_problem(request.param)


@pytest.fixture
def sorted_pyamg_aggregation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make PyAMG's SA and aSA setups aggregate on sorted-index strength graphs.

    PyAMG aggregates a coarse level's strength graph in SciPy's SpGEMM storage order;
    torchalg aggregates in ascending column order (``sorted_aggregation``). Patched only
    for the requesting test.
    """
    for module in (pyamg.aggregation.adaptive, pyamg.aggregation.aggregation):
        monkeypatch.setattr(
            module, "standard_aggregation", sorted_aggregation(module.standard_aggregation)
        )


@pytest.fixture(params=[1, 3], ids=["1-candidate", "3-candidates"])
def asa_num_candidates(request: pytest.FixtureRequest) -> int:
    """``num_candidates`` of the default-option aSA parity runs."""
    return request.param


@pytest.fixture
def pyamg_asa_reference(
    parity_problem: ParityProblem, asa_num_candidates: int, sorted_pyamg_aggregation: None
) -> MultilevelSolver:
    """PyAMG's ``adaptive_sa_solver`` with its defaults, sorted aggregation, seeded.

    Its default cycle smooths with ``gauss_seidel``, symmetric V(1,1), which relaxes
    point by point on the BSR coarse levels too: torchalg's ``GaussSeidelSmoother``.
    """
    np.random.seed(PARITY_ADAPTIVE_SEED)
    solver, _ = pyamg.aggregation.adaptive_sa_solver(
        parity_problem.matrix, num_candidates=asa_num_candidates, keep=True
    )
    return solver


@pytest.fixture
def parity_rhs(parity_problem: ParityProblem) -> torch.Tensor:
    """Seeded standard-normal right-hand side for ``parity_problem``."""
    generator = torch.Generator().manual_seed(PARITY_RHS_SEED)
    return torch.randn(parity_problem.matrix.shape[0], generator=generator, dtype=torch.float64)


@pytest.fixture
def pyamg_rho_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start PyAMG's spectral-radius Arnoldi from torchalg's fixed vector.

    PyAMG draws the start of each ``rho(D^-1 A)`` estimate from ``np.random.rand``;
    torchalg's SA uses one seeded vector (``_jacobi_omega._seeded_draw``, the same in
    both trees). The estimate stops at 1 % accuracy, so the damping ``(4/3) / rho``
    depends on the start.
    """
    monkeypatch.setattr(
        np.random, "rand", lambda *shape: _seeded_draw(shape[0]).numpy().reshape(shape)
    )


@pytest.fixture
def elasticity_2d() -> tuple[torch.Tensor, torch.Tensor]:
    """PyAMG's 2D elasticity on a 12x12 grid: CSR ``A`` and its rigid-body modes ``(n, 3)``."""
    matrix, modes = pyamg.gallery.linear_elasticity((12, 12))
    csr = matrix.tocsr()
    return (
        torch.sparse_csr_tensor(
            torch.from_numpy(csr.indptr).long(),
            torch.from_numpy(csr.indices).long(),
            torch.from_numpy(csr.data).double(),
            size=csr.shape,
            check_invariants=False,
        ),
        torch.from_numpy(modes).double(),
    )


COARSE_GRID_SIDE = 12
"""Side of the square grid of the coarse-space problem: ``n = 144`` unknowns."""
COARSE_RANK = 8
"""Columns of the coarse basis: the lowest eigenvectors of the coarse-space problem."""


@pytest.fixture
def coarse_laplacian_dense(
    anisotropic_2d_factory: Callable[[int, float], torch.Tensor],
) -> torch.Tensor:
    """Dense float64 5-point Laplacian on the ``COARSE_GRID_SIDE`` square grid (SPD)."""
    return anisotropic_2d_factory(COARSE_GRID_SIDE, 1.0)


@pytest.fixture
def coarse_laplacian_csr(coarse_laplacian_dense: torch.Tensor) -> torch.Tensor:
    """``coarse_laplacian_dense`` as float64 CPU CSR: the native contract."""
    return coarse_laplacian_dense.to_sparse_csr()


@pytest.fixture
def coarse_basis(coarse_laplacian_dense: torch.Tensor) -> CoarseBasis:
    """The ``COARSE_RANK`` lowest eigenvectors of the Laplacian as a validated coarse basis."""
    _, vectors = torch.linalg.eigh(coarse_laplacian_dense)
    return CoarseBasis(vectors[:, :COARSE_RANK].contiguous())


@pytest.fixture
def coarse_residual(coarse_laplacian_dense: torch.Tensor, test_seed: int) -> torch.Tensor:
    """Seeded residual vector of the coarse-space problem."""
    generator = torch.Generator().manual_seed(test_seed)
    return torch.randn(
        coarse_laplacian_dense.shape[0], dtype=coarse_laplacian_dense.dtype, generator=generator
    )
