"""Cost-based CPU/GPU placement policy (``torchalg.placement``)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from torchalg.placement import (
    DENSE_GPU_MIN_N,
    SPMV_GPU_MIN_NNZ,
    PlacementProblem,
    choose_device,
    placement_problem,
)
from torchalg.preconditioners.base import Identity, Placement
from torchalg.preconditioners.implementations.amg.amg import AMGPreconditioner
from torchalg.preconditioners.implementations.pod.variants import pod2g_preconditioner
from torchalg.utils.pod_basis import BasisRoute, FixedRank, fit_pod
from torchalg.utils.spans import Snapshots

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from tests.conftest import ToTorch

CPU = torch.device("cpu")
CUDA = torch.device("cuda")
LATTICE_SIDE = 22
"""22^3 = 10 648 rows: the largest benchmark size, where POD-2G still stays on the CPU."""
POD_RANK = 100
POD_SNAPSHOTS = 200


@pytest.fixture
def tridiagonal_spd_small_torch(tridiagonal_spd_small: NDArray, to_torch: ToTorch) -> torch.Tensor:
    """Small SPD tridiagonal matrix as a float64 dense tensor."""
    return to_torch(tridiagonal_spd_small, dtype=torch.float64)


@pytest.fixture
def lattice_laplacian_csr() -> torch.Tensor:
    """3-D 7-point Laplacian on a ``LATTICE_SIDE``-cube lattice, float64 CSR."""
    index = torch.arange(LATTICE_SIDE**3).reshape(LATTICE_SIDE, LATTICE_SIDE, LATTICE_SIDE)
    diagonal = index.flatten()
    rows, cols, values = [diagonal], [diagonal], [torch.full(diagonal.shape, 6.0)]
    for dim in range(3):
        left = index.narrow(dim, 0, LATTICE_SIDE - 1).flatten()
        right = index.narrow(dim, 1, LATTICE_SIDE - 1).flatten()
        rows += [left, right]
        cols += [right, left]
        values += [torch.full(left.shape, -1.0)] * 2
    n = LATTICE_SIDE**3
    coo = torch.sparse_coo_tensor(
        torch.stack([torch.cat(rows), torch.cat(cols)]),
        torch.cat(values).to(torch.float64),
        (n, n),
        check_invariants=False,
    )
    return coo.coalesce().to_sparse_csr()


@pytest.fixture
def pod2g(test_seed: int) -> AMGPreconditioner:
    """POD-2G fit on seeded random snapshots; placement reads no setup state."""
    generator = torch.Generator().manual_seed(test_seed)
    snapshots = torch.randn(
        POD_SNAPSHOTS, LATTICE_SIDE**3, generator=generator, dtype=torch.float64
    )
    return pod2g_preconditioner(fit_pod(Snapshots(snapshots), FixedRank(POD_RANK), BasisRoute.SVD))


@pytest.fixture
def cuda_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend a CUDA device is visible."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


@pytest.fixture
def cuda_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend no CUDA device is visible."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.mark.usefixtures("cuda_absent")
def test_cpu_when_no_cuda() -> None:
    """Without a GPU, a problem that would win on a GPU still lands on the CPU."""
    problem = PlacementProblem(n=10**7, nnz=10**9, kind=Placement.SPMV_BOUND)
    assert choose_device(problem) == CPU


@pytest.mark.usefixtures("cuda_visible")
@pytest.mark.parametrize("n", [10, 10**7])
def test_sequential_sweep_stays_on_cpu(n: int) -> None:
    """Triangular-solve preconditioners are launch-latency bound on a GPU at any size."""
    problem = PlacementProblem(n=n, nnz=50 * n, kind=Placement.SEQUENTIAL_SWEEP)
    assert choose_device(problem) == CPU


@pytest.mark.usefixtures("cuda_visible")
def test_spmv_bound_switches_at_nnz_threshold() -> None:
    """SpMV-bound work pays for the GPU latency floor only above the nnz threshold."""
    below = PlacementProblem(n=1000, nnz=SPMV_GPU_MIN_NNZ - 1, kind=Placement.SPMV_BOUND)
    above = PlacementProblem(n=1000, nnz=SPMV_GPU_MIN_NNZ, kind=Placement.SPMV_BOUND)
    assert choose_device(below) == CPU
    assert choose_device(above) == CUDA


@pytest.mark.slow
@pytest.mark.usefixtures("cuda_visible")
def test_pod2g_on_csr_up_to_10k_rows_stays_on_cpu(
    lattice_laplacian_csr: torch.Tensor, pod2g: AMGPreconditioner
) -> None:
    """POD-2G's dense coarse step does not pull a 10 648-row CSR solve onto the GPU."""
    problem = placement_problem(lattice_laplacian_csr, pod2g)
    assert problem.kind is Placement.SPMV_BOUND
    assert choose_device(problem) == CPU


@pytest.mark.usefixtures("cuda_visible")
def test_dense_bound_switches_at_row_threshold() -> None:
    """Dense products win on the GPU once the matrix has enough rows."""
    below = PlacementProblem(n=DENSE_GPU_MIN_N - 1, nnz=0, kind=Placement.DENSE_BOUND)
    above = PlacementProblem(n=DENSE_GPU_MIN_N, nnz=0, kind=Placement.DENSE_BOUND)
    assert choose_device(below) == CPU
    assert choose_device(above) == CUDA


def test_problem_from_dense_matrix_is_dense_bound(
    tridiagonal_spd_small_torch: torch.Tensor,
) -> None:
    """A strided system matrix with an SpMV-class preconditioner is classified dense."""
    problem = placement_problem(tridiagonal_spd_small_torch, Identity())
    n = tridiagonal_spd_small_torch.shape[0]
    assert problem == PlacementProblem(n=n, nnz=n * n, kind=Placement.DENSE_BOUND)


def test_problem_from_csr_matrix_counts_stored_entries(
    tridiagonal_spd_small_torch: torch.Tensor,
) -> None:
    """A CSR system matrix contributes its stored entry count and stays SpMV bound."""
    csr = tridiagonal_spd_small_torch.to_sparse_csr()
    problem = placement_problem(csr, Identity())
    assert problem == PlacementProblem(n=csr.shape[0], nnz=csr._nnz(), kind=Placement.SPMV_BOUND)


def test_problem_keeps_sequential_preconditioner_kind(
    tridiagonal_spd_small_torch: torch.Tensor,
) -> None:
    """A preconditioner declaring sequential sweeps wins over the matrix format."""
    ic0 = _SweepPreconditioner()
    problem = placement_problem(tridiagonal_spd_small_torch.to_sparse_csr(), ic0)
    assert problem.kind is Placement.SEQUENTIAL_SWEEP


class _SweepPreconditioner(Identity):
    """Identity that declares a triangular-solve placement."""

    placement = Placement.SEQUENTIAL_SWEEP
