"""Fixtures for ``torchalg.utils`` (numerics/validation/pod_basis) tests.

Modular, composable fixtures per project convention — no inline test data.
Builds on the session-wide ``torch_dtype``/``to_torch`` fixtures from
``tests/conftest.py``.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest
import torch

from tests.support.depth import capped_at
from torchalg.multigrid.amg import AMGPreconditioner
from torchalg.preconditioners.base import Linearity, Preconditioner
from torchalg.preconditioners.implementations.amg.variants import vcycle_amg
from torchalg.preconditioners.implementations.callable import CallablePreconditioner
from torchalg.preconditioners.implementations.jacobi import JacobiPreconditioner
from torchalg.preconditioners.implementations.linear_operator import LinearOperatorPreconditioner
from torchalg.utils import pod_basis as pod_basis_module
from torchalg.utils.pod_basis import BasisRoute, FixedRank, fit_pod
from torchalg.utils.spans import Snapshots

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

# =============================================================================
# pod_basis / dense_transfer fixtures
#
# Deliberately self-contained (derived only from the root
# ``poisson_1d_factory`` fixture, not reused from
# ``tests/solver/preconditioners/conftest.py``'s equivalents): this mirrors
# ``torchalg.utils.pod_basis``/``torchalg.utils.dense_transfer`` themselves
# being dependency-free leaves, so their tests shouldn't reach into the
# preconditioners test tree either.
# =============================================================================


@pytest.fixture
def pod_poisson_1d(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    """20x20 1D Poisson matrix (tridiagonal [-1, 2, -1]) for POD-basis tests.

    Args:
        poisson_1d_factory: Size-parametrized Poisson matrix factory
            (``tests/conftest.py``).

    Returns:
        torch.Tensor: Dense 20x20 SPD tridiagonal matrix.
    """
    return poisson_1d_factory(20)


@pytest.fixture
def poisson_snapshots(pod_poisson_1d: torch.Tensor, test_seed: int) -> torch.Tensor:
    """Snapshot ensemble spanning ``pod_poisson_1d``'s solution space.

    Solves ``pod_poisson_1d @ x = b_i`` for several random RHS vectors, so a
    full-rank POD basis recovers the solution space exactly and a truncated
    basis approximates it.

    Args:
        pod_poisson_1d: The 20x20 Poisson matrix fixture.
        test_seed: Fixed random seed for reproducibility.

    Returns:
        torch.Tensor: Snapshot ensemble, shape (15, 20) - one solution
            vector per row.
    """
    generator = torch.Generator().manual_seed(test_seed)
    n = pod_poisson_1d.shape[0]
    rhs_batch = torch.randn(15, n, dtype=pod_poisson_1d.dtype, generator=generator)
    return torch.linalg.solve(pod_poisson_1d, rhs_batch.T).T


@pytest.fixture
def spanning_snapshots(pod_poisson_1d: torch.Tensor, test_seed: int) -> torch.Tensor:
    """Seeded random snapshots, more rows than dofs, so they span the whole space.

    Returns:
        torch.Tensor: Shape (25, 20).
    """
    generator = torch.Generator().manual_seed(test_seed)
    return torch.randn(25, pod_poisson_1d.shape[0], dtype=pod_poisson_1d.dtype, generator=generator)


@pytest.fixture
def rank_deficient_snapshots(poisson_snapshots: torch.Tensor) -> torch.Tensor:
    """Five independent snapshots, each repeated, plus two zero rows: span dimension 5.

    Returns:
        torch.Tensor: Shape (12, 20), rank 5.
    """
    independent = poisson_snapshots[:5]
    return torch.cat([independent, independent, torch.zeros_like(independent[:2])])


@pytest.fixture
def pod_basis(poisson_snapshots: torch.Tensor) -> torch.Tensor:
    """POD basis (rank 10) built from ``poisson_snapshots``.

    Args:
        poisson_snapshots: Snapshot ensemble fixture.

    Returns:
        torch.Tensor: Phi_r, shape (20, 10).
    """
    return fit_pod(Snapshots(poisson_snapshots), FixedRank(10), BasisRoute.SVD).basis


@pytest.fixture
def snapshot_row_scales(poisson_snapshots: torch.Tensor) -> torch.Tensor:
    """Distinct, strictly positive per-snapshot row scales for weighted-POD tests.

    Args:
        poisson_snapshots: Snapshot ensemble fixture.

    Returns:
        torch.Tensor: Shape (15,), values spread over [0.5, 2.0] so no two
            snapshots carry the same weight.
    """
    return torch.linspace(0.5, 2.0, poisson_snapshots.shape[0], dtype=poisson_snapshots.dtype)


@pytest.fixture
def single_dominant_row_scales(poisson_snapshots: torch.Tensor) -> torch.Tensor:
    """Row scales that leave only the first snapshot with meaningful weight.

    Makes the weighted covariance effectively rank-1, so the leading POD mode
    must align with the first snapshot's direction - the sharpest observable
    consequence of row weighting reaching the SVD.

    Args:
        poisson_snapshots: Snapshot ensemble fixture.

    Returns:
        torch.Tensor: Shape (15,), ``[1.0, 1e-8, 1e-8, ...]``.
    """
    scales = torch.full((poisson_snapshots.shape[0],), 1e-8, dtype=poisson_snapshots.dtype)
    scales[0] = 1.0
    return scales


@pytest.fixture
def rounding_tail_snapshots() -> torch.Tensor:
    """One dominant mode plus a tail whose energy rounds away against it.

    Exactly diagonal, so the singular values are exact: ``1`` and fifteen ``1e-8``. Each
    tail energy ``1e-16`` is below half an ulp of ``1``, so a sequential ``cumsum`` stays
    at ``1.0``, while a reordered ``sum()`` accumulates the tail first and ends near
    ``1 + 1.3e-15``: dividing one by the other never reaches ``1.0``.

    Returns:
        torch.Tensor: Shape ``(16, 200)``, float64.
    """
    snapshots = torch.zeros(16, 200, dtype=torch.float64)
    singular_values = torch.full((16,), 1e-8, dtype=torch.float64)
    singular_values[0] = 1.0
    snapshots[range(16), range(16)] = singular_values
    return snapshots


@pytest.fixture
def snapshots_with_spectrum(test_seed: int) -> Callable[[list[float], int], torch.Tensor]:
    """Factory of float64 snapshot matrices with a prescribed singular spectrum.

    ``S = U diag(sigma) V^T`` with seeded random orthonormal ``U`` (``n_samples`` rows)
    and ``V`` (``n_dofs`` columns), so the spectrum, and with it the Gram matrix's
    conditioning and any rank deficiency, is known exactly.

    Returns:
        Callable: ``(singular_values, n_samples) -> (n_samples, 200)`` snapshots; a
            spectrum shorter than ``min(n_samples, 200)`` is padded with exact zeros.
    """
    n_dofs = 200

    def build(singular_values: list[float], n_samples: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(test_seed)
        modes = min(n_samples, n_dofs)
        u, _ = torch.linalg.qr(torch.randn(n_samples, modes, generator=generator).double())
        v, _ = torch.linalg.qr(torch.randn(n_dofs, modes, generator=generator).double())
        sigma = torch.zeros(modes, dtype=torch.float64)
        sigma[: len(singular_values)] = torch.tensor(singular_values, dtype=torch.float64)
        return (u * sigma) @ v.mT

    return build


@pytest.fixture
def poisson_200(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    """200x200 1D Poisson matrix: the dof count of ``snapshots_with_spectrum``.

    Returns:
        torch.Tensor: Dense 200x200 SPD tridiagonal matrix.
    """
    return poisson_1d_factory(200)


@pytest.fixture
def zero_snapshots(poisson_200: torch.Tensor) -> torch.Tensor:
    """Five all-zero snapshots of the 200-dof space: no direction at all.

    Returns:
        torch.Tensor: Shape (5, 200), zeros.
    """
    return torch.zeros(5, poisson_200.shape[0], dtype=poisson_200.dtype)


@pytest.fixture
def forbid_svd(monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[torch.Tensor, ...]]:
    """Make ``torch.linalg.svd`` raise, proving a code path never reaches it.

    Returns:
        Callable: The real ``torch.linalg.svd``, for building a reference in the same test.
    """
    real_svd = torch.linalg.svd

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("torch.linalg.svd was called")

    monkeypatch.setattr(torch.linalg, "svd", refuse)
    return real_svd


@pytest.fixture(params=["strided", "sparse_csr"])
def energy_weight(request: pytest.FixtureRequest, pod_poisson_1d: torch.Tensor) -> torch.Tensor:
    """``pod_poisson_1d`` as an SPD POD inner product, strided and sparse CSR.

    Args:
        request: Parametrization request carrying the layout name.
        pod_poisson_1d: The 20x20 Poisson matrix fixture.

    Returns:
        torch.Tensor: ``pod_poisson_1d`` in the requested layout.
    """
    return pod_poisson_1d if request.param == "strided" else pod_poisson_1d.to_sparse_csr()


@pytest.fixture
def asymmetric_weight(pod_poisson_1d: torch.Tensor) -> torch.Tensor:
    """``pod_poisson_1d`` with one off-diagonal entry broken, so it is not symmetric.

    Args:
        pod_poisson_1d: The 20x20 Poisson matrix fixture.

    Returns:
        torch.Tensor: Shape (20, 20), entry ``[0, 5]`` set to 100.
    """
    weight = pod_poisson_1d.clone()
    weight[0, 5] = 100.0
    return weight


TINY_MATRIX_SCALE = 1e-12
"""Scale that puts every entry of a Ritz projection far below the absolute ``1e-8`` of ``allclose``."""


@pytest.fixture
def tiny_pod_poisson_1d(pod_poisson_1d: torch.Tensor) -> torch.Tensor:
    """The 20x20 Poisson matrix scaled by ``TINY_MATRIX_SCALE``: symmetric, tiny entries."""
    return TINY_MATRIX_SCALE * pod_poisson_1d


@pytest.fixture
def tiny_asymmetric_weight(asymmetric_weight: torch.Tensor) -> torch.Tensor:
    """``asymmetric_weight`` scaled by ``TINY_MATRIX_SCALE``: nonsymmetric, tiny entries."""
    return TINY_MATRIX_SCALE * asymmetric_weight


@pytest.fixture
def graded_snapshots(
    snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
) -> torch.Tensor:
    """Six snapshots, spectrum ``[1, 0.1, 1e-2, 5e-3, 1e-4, 1e-8]``: the last two are below the cutoff."""
    return snapshots_with_spectrum([1.0, 0.1, 1e-2, 5e-3, 1e-4, 1e-8], 6)


@pytest.fixture
def graded_float32_snapshots(graded_snapshots: torch.Tensor) -> torch.Tensor:
    """``graded_snapshots`` in float32."""
    return graded_snapshots.float()


@pytest.fixture
def trial_limited_snapshots(
    snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
) -> torch.Tensor:
    """Five snapshots, spectrum ``[1, 0.1, 5e-3, 1e-4, 1e-8]``: three modes pass the cutoff."""
    return snapshots_with_spectrum([1.0, 0.1, 5e-3, 1e-4, 1e-8], 5)


@pytest.fixture
def resolved_spectrum_snapshots(
    snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
) -> torch.Tensor:
    """Five snapshots, spectrum ``[1, 0.5, 0.2, 0.1, 0.05]``: every mode passes the cutoff."""
    return snapshots_with_spectrum([1.0, 0.5, 0.2, 0.1, 0.05], 5)


GRID_SIDE = 30
"""Interior points per side of the 2-D Laplacian grid: ``GRID_SIDE ** 2 = 900`` dofs."""

GAUSSIAN_WIDTH = 0.3
"""Standard deviation of the Gaussian sources that generate the graded snapshots."""


@pytest.fixture
def laplacian_2d() -> torch.Tensor:
    """Dense 5-point Laplacian on a ``GRID_SIDE x GRID_SIDE`` interior grid, SPD.

    Returns:
        torch.Tensor: Shape ``(900, 900)``, float64; dof ``i * GRID_SIDE + j`` is grid point
            ``(i + 1, j + 1) / (GRID_SIDE + 1)``.
    """
    side = GRID_SIDE
    identity = torch.eye(side, dtype=torch.float64)
    off_diagonal = torch.ones(side - 1, dtype=torch.float64)
    tridiagonal = 2.0 * identity - torch.diag(off_diagonal, 1) - torch.diag(off_diagonal, -1)
    return torch.kron(tridiagonal, identity) + torch.kron(identity, tridiagonal)


@pytest.fixture
def graded_gaussian_snapshots(laplacian_2d: torch.Tensor, test_seed: int) -> torch.Tensor:
    """64 solutions of ``A u = f`` for Gaussian sources at seeded random centres.

    Smooth sources give a rapidly decaying spectrum: the smallest singular values sit far
    below ``1e-3 * sigma_1``, so the trial-space cutoff is exercised.

    Returns:
        torch.Tensor: Snapshots of shape ``(64, 900)``, float64, one solution per row.
    """
    generator = torch.Generator().manual_seed(test_seed)
    coords = torch.arange(1, GRID_SIDE + 1, dtype=torch.float64) / (GRID_SIDE + 1)
    grid_x, grid_y = torch.meshgrid(coords, coords, indexing="ij")
    points = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)  # (900, 2)
    centres = torch.rand(64, 2, generator=generator, dtype=torch.float64)
    squared = torch.cdist(centres, points).square()  # (64, 900)
    sources = torch.exp(-squared / (2.0 * GAUSSIAN_WIDTH**2))
    return torch.linalg.solve(laplacian_2d, sources.mT).mT


@pytest.fixture
def random_rhs_snapshots(laplacian_2d: torch.Tensor, test_seed: int) -> torch.Tensor:
    """20 solutions of ``A u = b`` for seeded standard-normal right-hand sides.

    Returns:
        torch.Tensor: Snapshots of shape ``(20, 900)``, float64; a well-conditioned spectrum.
    """
    generator = torch.Generator().manual_seed(test_seed)
    rhs = torch.randn(laplacian_2d.shape[0], 20, generator=generator, dtype=torch.float64)
    return torch.linalg.solve(laplacian_2d, rhs).mT


@pytest.fixture
def pod_route_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record, in order, which basis helper each call runs.

    Every helper is wrapped, so a route that falls through to another helper shows up here.

    Returns:
        list[str]: The helper names appended as they are called.
    """
    calls: list[str] = []

    def recording(name: str, real: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        @functools.wraps(real)
        def call(*args: object, **kwargs: object) -> torch.Tensor:
            calls.append(name)
            return real(*args, **kwargs)

        return call

    for name in ("_svd_basis", "_gram_basis", "_gram_trial_basis", "_cholesky_qr"):
        real = getattr(pod_basis_module, name)
        monkeypatch.setattr(pod_basis_module, name, recording(name, real))
    return calls


@pytest.fixture
def nonfinite_snapshots(poisson_snapshots: torch.Tensor) -> torch.Tensor:
    """``poisson_snapshots`` with one entry replaced by NaN."""
    snapshots = poisson_snapshots.clone()
    snapshots[0, 0] = float("nan")
    return snapshots


# =============================================================================
# stable_dot_product fixtures
# =============================================================================


@pytest.fixture
def orthogonal_dot_vectors(torch_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Two small vectors with a hand-computable dot product (11.0).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(a, b)`` with ``a . b == 11.0``.
    """
    a = torch.tensor([1.0, 2.0], dtype=torch_dtype)
    b = torch.tensor([3.0, 4.0], dtype=torch_dtype)
    return a, b


@pytest.fixture
def overflow_cancelling_vectors() -> tuple[torch.Tensor, torch.Tensor]:
    """Vectors whose naive per-element products overflow but whose true dot is 0.

    ``a = [1e200, 1e200]``, ``b = [1e200, -1e200]``: each product
    (``1e200 * 1e200 = 1e400``) exceeds ``float64``'s representable range
    (~1.8e308) and would overflow to ``+-inf`` under a naive
    ``torch.dot``, then to ``nan`` on summation (``inf + -inf``). The
    balanced-scaling algorithm keeps every intermediate finite, so the exact
    mathematical answer (``0.0``, via perfect cancellation) is recovered.
    Deliberately ``float64`` regardless of the session default: the scenario
    is only meaningful relative to ``float64``'s own overflow threshold.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(a, b)`` with true dot product
            ``0.0``, but naive (unscaled) evaluation would overflow to
            ``nan``.
    """
    a = torch.tensor([1e200, 1e200], dtype=torch.float64)
    b = torch.tensor([1e200, -1e200], dtype=torch.float64)
    return a, b


@pytest.fixture
def seeded_dot_vectors(torch_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Two seeded random vectors of ordinary magnitude (stays on the plain-dot path)."""
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(257, generator=generator, dtype=torch_dtype)
    b = torch.randn(257, generator=generator, dtype=torch_dtype)
    return a, b


@pytest.fixture
def huge_times_tiny_vectors() -> tuple[torch.Tensor, torch.Tensor]:
    """Vectors whose entries exceed the overflow scale but whose products stay finite.

    ``a_i = 1e155`` is past ``sqrt(0.1 * finfo(float64).max) ~ 3.2e153``, so the
    rescaled path must still be taken even though a plain dot is finite.
    """
    a = torch.full((16,), 1e155, dtype=torch.float64)
    b = torch.full((16,), 3e-155, dtype=torch.float64)
    return a, b


# =============================================================================
# validate_matrix / validate_rhs_vector / validate_ax_equals_b fixtures
# =============================================================================


@pytest.fixture
def valid_spd_system(
    tridiagonal_system_known_solution: tuple[NDArray, NDArray, NDArray],
    to_torch: Callable[[NDArray], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Torch-tensor (A, b, x_exact) triple satisfying ``A @ x_exact == b``.

    Reuses ``tridiagonal_system_known_solution`` from
    ``tests/solver/conftest.py`` so the validation tests exercise a system
    consistent with the rest of the suite rather than one-off inline data.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ``(A, b, x_exact)``.
    """
    a, b, x_exact = tridiagonal_system_known_solution
    return to_torch(a), to_torch(b), to_torch(x_exact)


@pytest.fixture
def csr_spd_matrix(torch_dtype: torch.dtype) -> torch.Tensor:
    """A finite SPD CSR matrix for sparse solver-validation coverage."""
    matrix = torch.tensor(
        [[2.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 2.0]],
        dtype=torch_dtype,
    )
    return matrix.to_sparse_csr()


@pytest.fixture
def non_square_matrix(torch_dtype: torch.dtype) -> torch.Tensor:
    """A 2x3 matrix - invalid input for ``validate_matrix``.

    Returns:
        torch.Tensor: Non-square matrix, shape ``(2, 3)``.
    """
    return torch.ones((2, 3), dtype=torch_dtype)


@pytest.fixture(params=[(2, 2, "nan"), (0, 3, "inf"), (3, 0, "-inf"), (3, 3, "nan")])
def poisoned_dense_matrix(request: pytest.FixtureRequest) -> torch.Tensor:
    """A 4x4 float64 matrix with one ``nan``/``+-inf`` entry at a varied position."""
    row, col, kind = request.param
    matrix = torch.eye(4, dtype=torch.float64)
    matrix[row, col] = float(kind)
    return matrix


@pytest.fixture
def poisoned_csr_matrix() -> torch.Tensor:
    """A CSR matrix whose stored values include an ``inf``."""
    matrix = torch.eye(4, dtype=torch.float64)
    matrix[1, 2] = float("inf")
    return matrix.to_sparse_csr()


@pytest.fixture
def near_overflow_finite_matrix() -> torch.Tensor:
    """A finite matrix whose entry sum would overflow: must not be rejected."""
    return torch.full((3, 3), 1e308, dtype=torch.float64)


@pytest.fixture
def integer_matrix() -> torch.Tensor:
    """An integer matrix (always finite)."""
    return torch.eye(3, dtype=torch.int64)


@pytest.fixture
def empty_matrix(torch_dtype: torch.dtype) -> torch.Tensor:
    """A 0 x 0 floating matrix: nothing to scan, so nothing non-finite."""
    return torch.empty(0, 0, dtype=torch_dtype)


@pytest.fixture
def non_finite_vector(torch_dtype: torch.dtype) -> torch.Tensor:
    """A length-3 vector containing an ``inf`` entry.

    Returns:
        torch.Tensor: Vector with one non-finite entry.
    """
    return torch.tensor([1.0, float("inf"), 3.0], dtype=torch_dtype)


@pytest.fixture
def finite_solution_vector(torch_dtype: torch.dtype) -> torch.Tensor:
    """A length-3 fully-finite vector.

    Returns:
        torch.Tensor: Finite solution vector.
    """
    return torch.tensor([1.0, 2.0, 3.0], dtype=torch_dtype)


@pytest.fixture
def nan_solution_vector(torch_dtype: torch.dtype) -> torch.Tensor:
    """A length-3 vector containing only a ``nan`` (no ``inf``).

    Returns:
        torch.Tensor: Solution vector with a ``nan`` entry.
    """
    return torch.tensor([1.0, float("nan"), 3.0], dtype=torch_dtype)


@pytest.fixture
def inf_solution_vector(torch_dtype: torch.dtype) -> torch.Tensor:
    """A length-3 vector containing only an ``inf`` (no ``nan``).

    Returns:
        torch.Tensor: Solution vector with an ``inf`` entry.
    """
    return torch.tensor([1.0, float("inf"), 3.0], dtype=torch_dtype)


@pytest.fixture
def nan_and_inf_solution_vector(torch_dtype: torch.dtype) -> torch.Tensor:
    """A length-4 vector containing both a ``nan`` and an ``inf``.

    Returns:
        torch.Tensor: Solution vector with both a ``nan`` and an ``inf``
            entry.
    """
    return torch.tensor([1.0, float("nan"), float("inf"), 3.0], dtype=torch_dtype)


# =============================================================================
# condition_number fixtures
# =============================================================================


@pytest.fixture
def well_conditioned_spd_matrix(torch_dtype: torch.dtype, test_seed: int) -> torch.Tensor:
    """Dense SPD matrix with a modest, hand-verifiable condition number.

    Built as ``Q @ diag([1, 2, 3, 4]) @ Q.T`` for a random orthonormal
    ``Q``, so its exact 2-norm condition number is ``4 / 1 == 4.0``
    regardless of ``Q``, since an orthogonal similarity transform preserves
    eigenvalues.

    Returns:
        torch.Tensor: Symmetric ``(4, 4)`` matrix with condition number
            exactly ``4.0``.
    """
    generator = torch.Generator().manual_seed(test_seed)
    orthonormal_basis, _ = torch.linalg.qr(
        torch.randn(4, 4, generator=generator, dtype=torch_dtype)
    )
    eigenvalues = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch_dtype)
    matrix = orthonormal_basis @ torch.diag(eigenvalues) @ orthonormal_basis.T
    return 0.5 * (matrix + matrix.T)


@pytest.fixture
def heterogeneous_stiffness_matrix(
    torch_dtype: torch.dtype, test_seed: int
) -> tuple[torch.Tensor, float]:
    """Dense SPD matrix mimicking a stiff cube with a 1000x-softer inclusion.

    Half the eigenvalues sit at ``O(1)`` (the stiff bulk material) and half
    at ``O(1e-6)`` (a much softer embedded region, e.g. a soft sphere ~1e3x
    less stiff than the surrounding cube, further compounded by the usual
    mesh-size-driven spread of an FEM stiffness spectrum) — the exact regime
    where naive power-iteration-based condition-number estimators are known
    to fail (see ``torchalg.analysis.spectral``). Built via an orthogonal
    similarity transform of a diagonal matrix, so the true condition number
    is known exactly: it is invariant under conjugation by an orthogonal
    matrix.

    Returns:
        tuple[torch.Tensor, float]: ``(matrix, true_condition_number)``.
    """
    n = 64
    generator = torch.Generator().manual_seed(test_seed)
    orthonormal_basis, _ = torch.linalg.qr(
        torch.randn(n, n, generator=generator, dtype=torch_dtype)
    )
    eigenvalues = torch.empty(n, dtype=torch_dtype)
    eigenvalues[: n // 2] = 1.0 + torch.rand(n // 2, generator=generator, dtype=torch_dtype)
    eigenvalues[n // 2 :] = 1e-6 * (
        1.0 + torch.rand(n - n // 2, generator=generator, dtype=torch_dtype)
    )
    matrix = orthonormal_basis @ torch.diag(eigenvalues) @ orthonormal_basis.T
    matrix = 0.5 * (matrix + matrix.T)
    true_condition_number = float(eigenvalues.max() / eigenvalues.min())
    return matrix, true_condition_number


@pytest.fixture
def singular_matrix(torch_dtype: torch.dtype) -> torch.Tensor:
    """A symmetric matrix with an exact zero eigenvalue (singular, not SPD).

    Returns:
        torch.Tensor: ``diag([0.0, 1.0, 2.0])`` - condition number is
            undefined (infinite).
    """
    return torch.diag(torch.tensor([0.0, 1.0, 2.0], dtype=torch_dtype))


@pytest.fixture
def jacobi_preconditioned_spd_system(
    torch_dtype: torch.dtype, test_seed: int
) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    """A non-diagonal SPD matrix with a diagonal (Jacobi) preconditioner apply.

    Built with a deliberately unbalanced diagonal (large spread, so Jacobi
    preconditioning actually changes the effective conditioning), plus
    random symmetric off-diagonal coupling scaled small enough to keep the
    whole matrix SPD (strictly diagonally dominant).

    Returns:
        tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
            ``(matrix, apply_jacobi)`` where ``apply_jacobi(v) = v /
            diag(matrix)`` elementwise - the callable contract
            ``preconditioned_condition_number`` expects.
    """
    generator = torch.Generator().manual_seed(test_seed)
    n = 6
    diag_values = torch.tensor([1.0, 10.0, 100.0, 2.0, 50.0, 5.0], dtype=torch_dtype)
    off_diagonal = torch.randn(n, n, generator=generator, dtype=torch_dtype)
    off_diagonal = 0.01 * (off_diagonal + off_diagonal.T)
    off_diagonal.fill_diagonal_(0.0)
    matrix = torch.diag(diag_values) + off_diagonal

    def apply_jacobi(vector: torch.Tensor) -> torch.Tensor:
        return vector / diag_values

    return matrix, apply_jacobi


@pytest.fixture
def nonsymmetric_arnoldi_matrix(test_seed: int) -> torch.Tensor:
    """Generic diagonally dominant nonsymmetric matrix: the full-length Krylov path."""
    n = 40
    generator = torch.Generator().manual_seed(test_seed)
    return torch.rand(n, n, generator=generator, dtype=torch.float64) + n * torch.eye(
        n, dtype=torch.float64
    )


@pytest.fixture
def breakdown_arnoldi_matrix() -> torch.Tensor:
    """Three distinct eigenvalues: the Krylov space is exhausted after three steps."""
    n = 40
    return torch.diag(
        torch.tensor([1.0, 2.0, 5.0] * (n // 3) + [1.0] * (n % 3), dtype=torch.float64)
    )


@pytest.fixture(params=["nonsymmetric", "breakdown"])
def budget_arnoldi_matrix(request: pytest.FixtureRequest) -> torch.Tensor:
    """The full-length and the early-exit Krylov paths, for the sync and launch budgets."""
    return request.getfixturevalue(f"{request.param}_arnoldi_matrix")


@pytest.fixture(
    params=["nonsymmetric", "poisson", "breakdown"],
)
def arnoldi_matrix(request: pytest.FixtureRequest, test_seed: int) -> torch.Tensor:
    """Matrices spanning the Arnoldi paths: generic, structured, early breakdown.

    ``breakdown`` has three distinct eigenvalues, so the Krylov space is
    exhausted after three steps and the happy-breakdown branch is taken.
    """
    n = 40
    if request.param == "nonsymmetric":
        return request.getfixturevalue("nonsymmetric_arnoldi_matrix")
    if request.param == "poisson":
        return (
            2.0 * torch.eye(n, dtype=torch.float64)
            - torch.diag(torch.ones(n - 1, dtype=torch.float64), 1)
            - torch.diag(torch.ones(n - 1, dtype=torch.float64), -1)
        )
    return request.getfixturevalue("breakdown_arnoldi_matrix")


@pytest.fixture
def int64_csr_laplacian() -> torch.Tensor:
    """1D Laplacian as a float64 CSR matrix with torch's default int64 indices."""
    n = 60
    dense = (
        2.0 * torch.eye(n, dtype=torch.float64)
        - torch.diag(torch.ones(n - 1, dtype=torch.float64), 1)
        - torch.diag(torch.ones(n - 1, dtype=torch.float64), -1)
    )
    return dense.to_sparse_csr()


# =============================================================================
# typed span API fixtures (spans / span_selection / fit_pod / span_of)
# =============================================================================

SPAN_DOFS = 20
"""Dofs of the dense span fixtures; equal to ``pod_poisson_1d``'s size."""
SPAN_TRIAL_WIDTH = 5
"""Columns of the partial-span fixtures."""
SPAN_RANK = 3
"""Ritz vectors kept in the span-selection tests."""


@pytest.fixture(
    params=["one_dim", "empty", "nan", "inf", "all_zero", "integer", "sparse_csr"],
)
def invalid_snapshot_rows(request: pytest.FixtureRequest) -> torch.Tensor:
    """One tensor per way ``Snapshots`` must refuse its rows."""
    rows = torch.ones(4, 6, dtype=torch.float64)
    match request.param:
        case "one_dim":
            return torch.ones(6, dtype=torch.float64)
        case "empty":
            return torch.empty(0, 6, dtype=torch.float64)
        case "nan":
            rows[1, 2] = float("nan")
            return rows
        case "inf":
            rows[1, 2] = float("inf")
            return rows
        case "all_zero":
            return torch.zeros(4, 6, dtype=torch.float64)
        case "integer":
            return torch.ones(4, 6, dtype=torch.int64)
        case _:
            return rows.to_sparse_csr()


@pytest.fixture
def grad_snapshot_rows() -> torch.Tensor:
    """Snapshot rows that require grad."""
    return torch.ones(4, 6, dtype=torch.float64, requires_grad=True)


@pytest.fixture
def grad_basis() -> torch.Tensor:
    """A tall ``(SPAN_DOFS, SPAN_TRIAL_WIDTH)`` basis that requires grad."""
    return torch.ones(SPAN_DOFS, SPAN_TRIAL_WIDTH, dtype=torch.float64, requires_grad=True)


@pytest.fixture
def grad_square_weight() -> torch.Tensor:
    """A square weight matrix that requires grad."""
    return torch.eye(SPAN_DOFS, dtype=torch.float64, requires_grad=True)


@pytest.fixture
def integer_weight() -> torch.Tensor:
    """A square integer matrix: not a floating-point weight."""
    return torch.eye(SPAN_DOFS, dtype=torch.int64)


@pytest.fixture(params=["wrong_length", "all_zero", "nan"])
def invalid_row_scales(
    request: pytest.FixtureRequest, poisson_snapshots: torch.Tensor
) -> torch.Tensor:
    """Row scales ``Snapshots.scaled`` must refuse: wrong length, or a result that is invalid."""
    n_samples = poisson_snapshots.shape[0]
    match request.param:
        case "wrong_length":
            return torch.ones(n_samples + 1, dtype=poisson_snapshots.dtype)
        case "all_zero":
            return torch.zeros(n_samples, dtype=poisson_snapshots.dtype)
        case _:
            scales = torch.ones(n_samples, dtype=poisson_snapshots.dtype)
            scales[2] = float("nan")
            return scales


@pytest.fixture
def float32_row_scales(snapshot_row_scales: torch.Tensor) -> torch.Tensor:
    """``snapshot_row_scales`` in float32: ``Snapshots.scaled`` casts to the rows' dtype."""
    return snapshot_row_scales.float()


@pytest.fixture
def unit_snapshots() -> torch.Tensor:
    """One snapshot of one dof: ``K = max(N, n) = 1``."""
    return torch.ones(1, 1, dtype=torch.float64)


LARGE_DOFS = 50176
"""Dof count of the ``lap2d-n50176`` benchmark target (``224 ** 2``)."""


@pytest.fixture
def large_snapshots() -> torch.Tensor:
    """One snapshot of ``LARGE_DOFS`` dofs: ``K = LARGE_DOFS``."""
    return torch.ones(1, LARGE_DOFS, dtype=torch.float64)


@pytest.fixture
def two_mode_snapshots_2e7(
    snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
) -> torch.Tensor:
    """Two snapshots of 200 dofs with ``sigma_2 / sigma_1 = 2e-7``: above ``1e-7`` (the floor at
    ``K = 1``) but below the floor at ``K = 200`` (3.8e-7)."""
    return snapshots_with_spectrum([1.0, 2e-7], 2)


@pytest.fixture
def orthonormal_columns(test_seed: int) -> torch.Tensor:
    """Seeded ``(20, 5)`` matrix with orthonormal columns."""
    generator = torch.Generator().manual_seed(test_seed)
    q, _ = torch.linalg.qr(
        torch.randn(SPAN_DOFS, SPAN_TRIAL_WIDTH, dtype=torch.float64, generator=generator)
    )
    return q


@pytest.fixture
def dependent_columns(orthonormal_columns: torch.Tensor) -> torch.Tensor:
    """``orthonormal_columns`` with the last column replaced by a copy of the second."""
    basis = orthonormal_columns.clone()
    basis[:, -1] = basis[:, 1]
    return basis


@pytest.fixture(params=["one_dim", "empty", "sparse_csr"])
def invalid_basis_layout(request: pytest.FixtureRequest) -> torch.Tensor:
    """A basis that is not a non-empty strided 2-D tensor."""
    match request.param:
        case "one_dim":
            return torch.ones(SPAN_DOFS, dtype=torch.float64)
        case "empty":
            return torch.empty(SPAN_DOFS, 0, dtype=torch.float64)
        case _:
            return torch.eye(SPAN_DOFS, dtype=torch.float64).to_sparse_csr()


@pytest.fixture
def wide_basis() -> torch.Tensor:
    """More columns than rows: ``(3, 5)``."""
    return torch.ones(3, SPAN_TRIAL_WIDTH, dtype=torch.float64)


@pytest.fixture(params=[(0, 0, float("nan")), (0, -1, float("inf"))], ids=["nan-first", "inf-last"])
def nonfinite_basis(
    orthonormal_columns: torch.Tensor, request: pytest.FixtureRequest
) -> torch.Tensor:
    """``orthonormal_columns`` with one NaN in the first column or one Inf in the last."""
    row, column, value = request.param
    basis = orthonormal_columns.clone()
    basis[row, column] = value
    return basis


@pytest.fixture
def two_mode_snapshots_1e5(
    snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
) -> torch.Tensor:
    """Two snapshots with ``sigma_2 / sigma_1 = 1e-5``: the old POD Gram guard refused them."""
    return snapshots_with_spectrum([1.0, 1e-5], 2)


@pytest.fixture
def two_mode_snapshots_1e8(
    snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
) -> torch.Tensor:
    """Two snapshots with ``sigma_2 / sigma_1 = 1e-8``: below the Gram floor."""
    return snapshots_with_spectrum([1.0, 1e-8], 2)


@pytest.fixture
def mild_row_scales(mild_snapshots: torch.Tensor) -> torch.Tensor:
    """Distinct positive row scales for ``mild_snapshots``."""
    return torch.linspace(0.5, 2.0, mild_snapshots.shape[0], dtype=mild_snapshots.dtype)


@pytest.fixture
def full_span_basis(test_seed: int) -> torch.Tensor:
    """Seeded orthonormal ``(20, 20)`` basis of the whole space."""
    generator = torch.Generator().manual_seed(test_seed)
    q, _ = torch.linalg.qr(
        torch.randn(SPAN_DOFS, SPAN_DOFS, dtype=torch.float64, generator=generator)
    )
    return q


@pytest.fixture
def skewed_full_span_basis(full_span_basis: torch.Tensor, test_seed: int) -> torch.Tensor:
    """``full_span_basis`` times a seeded invertible upper-triangular matrix: same span, columns
    deliberately neither orthonormal nor equally scaled."""
    generator = torch.Generator().manual_seed(test_seed + 1)
    upper = 0.2 * torch.triu(
        torch.randn(SPAN_DOFS, SPAN_DOFS, dtype=torch.float64, generator=generator), diagonal=1
    )
    upper.diagonal().copy_(torch.linspace(0.5, 3.0, SPAN_DOFS, dtype=torch.float64))
    return full_span_basis @ upper


@pytest.fixture
def lowest_eigenvectors(pod_poisson_1d: torch.Tensor) -> torch.Tensor:
    """The ``SPAN_RANK`` smallest eigenvectors of ``pod_poisson_1d`` from a dense ``eigh``."""
    _, vectors = torch.linalg.eigh(pod_poisson_1d)
    return vectors[:, :SPAN_RANK]


MILD_SAMPLES = 40
"""Snapshot count of the well-conditioned Gram fixtures (their dofs are 200)."""


@pytest.fixture
def mild_spectrum() -> list[float]:
    """Geometric singular values ``0.8**i``: the Gram route's accuracy bound holds."""
    return [0.8**i for i in range(MILD_SAMPLES)]


@pytest.fixture
def mild_snapshots(
    snapshots_with_spectrum: Callable[[list[float], int], torch.Tensor],
    mild_spectrum: list[float],
) -> torch.Tensor:
    """``MILD_SAMPLES`` snapshots of ``mild_spectrum``."""
    return snapshots_with_spectrum(mild_spectrum, MILD_SAMPLES)


@pytest.fixture
def mild_singular_values(mild_snapshots: torch.Tensor) -> torch.Tensor:
    """Singular values of ``mild_snapshots`` from a dense thin SVD (the POD oracle)."""
    return torch.linalg.svdvals(mild_snapshots)


@pytest.fixture
def mild_right_vectors(mild_snapshots: torch.Tensor) -> torch.Tensor:
    """Right singular vectors of ``mild_snapshots`` as columns, shape ``(n, k)`` (dense SVD)."""
    return torch.linalg.svd(mild_snapshots, full_matrices=False).Vh.mT.contiguous()


@pytest.fixture
def scaled_poisson_right_vectors(
    poisson_snapshots: torch.Tensor, snapshot_row_scales: torch.Tensor
) -> torch.Tensor:
    """Right singular vectors of the row-scaled ``poisson_snapshots`` (dense SVD oracle)."""
    scaled = poisson_snapshots * snapshot_row_scales.unsqueeze(-1)
    return torch.linalg.svd(scaled, full_matrices=False).Vh.mT.contiguous()


@pytest.fixture
def poisson_ritz_oracle(
    poisson_snapshots: torch.Tensor, pod_poisson_1d: torch.Tensor
) -> torch.Tensor:
    """The 3 smallest Ritz vectors of ``pod_poisson_1d`` on span(``poisson_snapshots``).

    Independent of the routes: the span basis is a dense QR of ``S^T`` and the Ritz problem a
    dense ``eigh`` of ``Q^T A Q``.
    """
    q, _ = torch.linalg.qr(poisson_snapshots.mT)
    _, vectors = torch.linalg.eigh(q.mT @ pod_poisson_1d @ q)
    return q @ vectors[:, :3]


# =============================================================================
# Ritz metric fixtures (span_selection: Diagonal / Preconditioned)
# =============================================================================

JACOBI_OMEGA = 2.0 / 3.0
"""Damping of the Jacobi smoother whose metric ``D / omega`` the D-Ritz tests use."""


@pytest.fixture
def variable_poisson_1d(test_seed: int) -> torch.Tensor:
    """Dense 20x20 1D diffusion matrix with seeded coefficients ``k_i`` in ``[1, 10]``.

    ``A_ii = k_i + k_{i+1}``, ``A_{i,i+1} = -k_{i+1}``: SPD with a varying diagonal, so the
    eigenvectors of ``D^-1 A`` differ from those of ``A`` (they coincide for the constant
    ``pod_poisson_1d``).
    """
    generator = torch.Generator().manual_seed(test_seed)
    k = 1.0 + 9.0 * torch.rand(SPAN_DOFS + 1, dtype=torch.float64, generator=generator)
    off_diagonal = -k[1:-1]
    return torch.diag(k[:-1] + k[1:]) + torch.diag(off_diagonal, 1) + torch.diag(off_diagonal, -1)


@pytest.fixture
def jacobi_metric_diagonal(variable_poisson_1d: torch.Tensor) -> torch.Tensor:
    """``D / omega`` of ``variable_poisson_1d``: the damped-Jacobi smoother's diagonal."""
    return variable_poisson_1d.diagonal() / JACOBI_OMEGA


@pytest.fixture
def diagonal_ritz_oracle(
    variable_poisson_1d: torch.Tensor, jacobi_metric_diagonal: torch.Tensor
) -> torch.Tensor:
    """The ``SPAN_RANK`` smallest eigenvectors of ``D^-1 A`` from a dense symmetric ``eigh``.

    ``D^-1/2 A D^-1/2 = V L V^T``, so the eigenvectors of ``D^-1 A`` are ``D^-1/2 V``; no
    Cholesky pencil is involved.
    """
    inverse_root = jacobi_metric_diagonal.rsqrt()
    scaled = inverse_root.unsqueeze(-1) * variable_poisson_1d * inverse_root
    _, vectors = torch.linalg.eigh(scaled)
    return inverse_root.unsqueeze(-1) * vectors[:, :SPAN_RANK]


@pytest.fixture
def dense_spd_preconditioner_matrix(test_seed: int) -> torch.Tensor:
    """Seeded dense SPD ``(20, 20)`` matrix ``B B^T / 20 + I / 10``: a non-diagonal ``M``."""
    generator = torch.Generator().manual_seed(test_seed + 2)
    b = torch.randn(SPAN_DOFS, SPAN_DOFS, dtype=torch.float64, generator=generator)
    return b @ b.mT / SPAN_DOFS + 0.1 * torch.eye(SPAN_DOFS, dtype=torch.float64)


@pytest.fixture
def dense_spd_preconditioner(
    dense_spd_preconditioner_matrix: torch.Tensor,
) -> LinearOperatorPreconditioner:
    """``dense_spd_preconditioner_matrix`` as a set-up preconditioner with a block ``apply``."""
    matrix = dense_spd_preconditioner_matrix
    return LinearOperatorPreconditioner(lambda block: matrix @ block).setup()


@pytest.fixture
def preconditioned_ritz_oracle(
    dense_spd_preconditioner_matrix: torch.Tensor, variable_poisson_1d: torch.Tensor
) -> torch.Tensor:
    """The ``SPAN_RANK`` eigenvectors of ``M A`` with the smallest eigenvalues (dense ``eig``).

    ``M A`` is similar to the SPD ``A^1/2 M A^1/2``, so its eigenvalues are real and positive and
    the real parts of a general ``eig`` are exact to rounding.
    """
    values, vectors = torch.linalg.eig(dense_spd_preconditioner_matrix @ variable_poisson_1d)
    order = torch.argsort(values.real)[:SPAN_RANK]
    return vectors[:, order].real.contiguous()


@pytest.fixture
def asymmetric_preconditioner(dense_spd_preconditioner_matrix: torch.Tensor) -> Preconditioner:
    """``dense_spd_preconditioner_matrix`` plus a skew part: a linear but non-symmetric ``M``."""
    skew = torch.triu(torch.ones(SPAN_DOFS, SPAN_DOFS, dtype=torch.float64), diagonal=1)
    matrix = dense_spd_preconditioner_matrix + skew - skew.mT
    return LinearOperatorPreconditioner(lambda block: matrix @ block).setup()


@pytest.fixture
def jacobi_preconditioner(variable_poisson_1d: torch.Tensor) -> JacobiPreconditioner:
    """Jacobi ``M = D^-1`` set up on ``variable_poisson_1d``."""
    return JacobiPreconditioner().setup(variable_poisson_1d)


@pytest.fixture
def unready_preconditioner() -> JacobiPreconditioner:
    """A Jacobi preconditioner that was never set up."""
    return JacobiPreconditioner()


@pytest.fixture
def nonlinear_preconditioner() -> CallablePreconditioner:
    """A set-up preconditioner declared non-linear: it requires flexible CG."""
    return CallablePreconditioner(lambda block: block, Linearity.NONLINEAR).setup()


@pytest.fixture
def laplacian_2d_vcycle(laplacian_2d: torch.Tensor) -> AMGPreconditioner:
    """Two-level SA-AMG V-cycle (symmetric Jacobi smoothing) set up on ``laplacian_2d``."""
    return vcycle_amg(depth=capped_at(2)).setup(laplacian_2d)


@pytest.fixture(
    params=[0.0, -1.0, float("nan"), float("inf")], ids=["zero", "negative", "nan", "inf"]
)
def invalid_metric_diagonal(request: pytest.FixtureRequest) -> torch.Tensor:
    """A length-``SPAN_DOFS`` diagonal with one entry that is not finite and positive."""
    diagonal = torch.ones(SPAN_DOFS, dtype=torch.float64)
    diagonal[3] = request.param
    return diagonal


@pytest.fixture(params=["two_dim", "empty", "integer", "sparse"])
def invalid_metric_diagonal_layout(request: pytest.FixtureRequest) -> torch.Tensor:
    """A diagonal that is not a non-empty strided floating-point vector."""
    match request.param:
        case "two_dim":
            return torch.ones(SPAN_DOFS, 1, dtype=torch.float64)
        case "empty":
            return torch.empty(0, dtype=torch.float64)
        case "integer":
            return torch.ones(SPAN_DOFS, dtype=torch.int64)
        case _:
            return torch.ones(SPAN_DOFS, dtype=torch.float64).to_sparse()


@pytest.fixture
def short_metric_diagonal() -> torch.Tensor:
    """A positive diagonal one entry shorter than ``SPAN_DOFS``."""
    return torch.ones(SPAN_DOFS - 1, dtype=torch.float64)


@pytest.fixture
def grad_metric_diagonal() -> torch.Tensor:
    """A positive diagonal that requires grad."""
    return torch.ones(SPAN_DOFS, dtype=torch.float64, requires_grad=True)


@pytest.fixture
def float32_orthonormal_columns(orthonormal_columns: torch.Tensor) -> torch.Tensor:
    """``orthonormal_columns`` in float32."""
    return orthonormal_columns.float()


@pytest.fixture
def neumann_laplacian_1d() -> torch.Tensor:
    """Dense 20x20 1D Neumann Laplacian: singular, with the constant vector as its null space."""
    off_diagonal = -torch.ones(SPAN_DOFS - 1, dtype=torch.float64)
    diagonal = torch.full((SPAN_DOFS,), 2.0, dtype=torch.float64)
    diagonal[0] = diagonal[-1] = 1.0
    return torch.diag(diagonal) + torch.diag(off_diagonal, 1) + torch.diag(off_diagonal, -1)


@pytest.fixture
def constant_column() -> torch.Tensor:
    """The normalised constant vector as a ``(SPAN_DOFS, 1)`` basis."""
    return torch.full((SPAN_DOFS, 1), SPAN_DOFS**-0.5, dtype=torch.float64)


@pytest.fixture
def float32_underflowing_diagonal() -> torch.Tensor:
    """A float64 diagonal, positive, whose entry ``1e-50`` underflows to 0 in float32."""
    diagonal = torch.ones(SPAN_DOFS, dtype=torch.float64)
    diagonal[4] = 1e-50
    return diagonal
