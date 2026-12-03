"""Seeded sparse fixtures for native-kernel parity tests (no files, no network)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager

import pytest
import torch

from torchalg.multigrid import (
    AMGPreconditioner,
    CycleExport,
    MultigridSmoother,
    VCycle,
    WCycle,
    export_registered,
)
from torchalg.preconditioners.base import MatrixSetupPreconditioner
from torchalg.preconditioners.implementations.pod import PODCoarseningStrategy
from torchalg.sparse.preconditioners.amg.coarse_solve import dense_lu_coarse_solver
from torchalg.sparse.preconditioners.amg.smoothers import resolve_jacobi_default
from torchalg.utils.pod_basis import compute_pod_basis


def _laplacian_1d(side: int) -> torch.Tensor:
    off = -torch.ones(side - 1, dtype=torch.float64)
    return (
        torch.diag(torch.full((side,), 2.0, dtype=torch.float64))
        + torch.diag(off, 1)
        + torch.diag(off, -1)
    )


def _kron_sum(*factors: torch.Tensor) -> torch.Tensor:
    """Kronecker sum of 1-D operators: the lattice Laplacian of their product grid."""
    sizes = [f.shape[0] for f in factors]
    total = torch.zeros(torch.Size([int(torch.tensor(sizes).prod())] * 2), dtype=torch.float64)
    for axis, factor in enumerate(factors):
        term = torch.ones(1, 1, dtype=torch.float64)
        for other, size in enumerate(sizes):
            term = torch.kron(
                term, factor if other == axis else torch.eye(size, dtype=torch.float64)
            )
        total += term
    return total


@pytest.fixture
def lap2d_dense() -> torch.Tensor:
    """5-point 2-D Laplacian on a 12 x 12 grid (n = 144)."""
    return _kron_sum(_laplacian_1d(12), _laplacian_1d(12))


@pytest.fixture
def box3d_dense() -> torch.Tensor:
    """7-point 3-D Laplacian on a 6 x 6 x 6 grid (n = 216)."""
    return _kron_sum(_laplacian_1d(6), _laplacian_1d(6), _laplacian_1d(6))


@pytest.fixture
def random_spd_dense() -> torch.Tensor:
    """Seeded random sparse SPD matrix (n = 120): irregular pattern, diagonally dominant."""
    generator = torch.Generator().manual_seed(1234)
    n = 120
    mask = torch.rand(n, n, generator=generator) < 0.05
    weights = torch.rand(n, n, generator=generator, dtype=torch.float64) * mask
    symmetric = -(weights + weights.T)
    return symmetric + torch.diag(symmetric.abs().sum(dim=1) + 1.0)


@pytest.fixture(params=["lap2d", "box3d", "random_spd"])
def spd_dense(request: pytest.FixtureRequest) -> torch.Tensor:
    """Each SPD test matrix in dense float64 form."""
    return request.getfixturevalue(f"{request.param}_dense")


@pytest.fixture(params=[torch.int32, torch.int64], ids=["int32", "int64"])
def index_dtype(request: pytest.FixtureRequest) -> torch.dtype:
    """CSR index width."""
    return request.param


@pytest.fixture
def spd_csr(spd_dense: torch.Tensor, index_dtype: torch.dtype) -> torch.Tensor:
    """``spd_dense`` as CSR with ``index_dtype`` indices."""
    csr = spd_dense.to_sparse_csr()
    return torch.sparse_csr_tensor(
        csr.crow_indices().to(index_dtype),
        csr.col_indices().to(index_dtype),
        csr.values(),
        csr.shape,
        check_invariants=False,
    )


@pytest.fixture
def isolated_csr(index_dtype: torch.dtype) -> torch.Tensor:
    """Path 0-1-2 plus an isolated diagonal-only node 3 and an empty row 4."""
    dense = torch.tensor(
        [
            [2.0, -1.0, 0.0, 0.0, 0.0],
            [-1.0, 2.0, -1.0, 0.0, 0.0],
            [0.0, -1.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    csr = dense.to_sparse_csr()
    return torch.sparse_csr_tensor(
        csr.crow_indices().to(index_dtype),
        csr.col_indices().to(index_dtype),
        csr.values(),
        csr.shape,
        check_invariants=False,
    )


@pytest.fixture
def force_torch_ic0(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty ``IC0_FACTORS_BY_DEVICE`` so every IC(0) factorization takes the torch path."""
    from torchalg.sparse.preconditioners import ic0 as ic0_module

    monkeypatch.setattr(ic0_module, "IC0_FACTORS_BY_DEVICE", {})


@pytest.fixture
def explicit_zero_csr(spd_csr: torch.Tensor) -> torch.Tensor:
    """``spd_csr`` with every seventh off-diagonal value zeroed but still stored."""
    row = torch.repeat_interleave(
        torch.arange(spd_csr.shape[0]), spd_csr.crow_indices().diff().long()
    )
    off_diagonal = spd_csr.col_indices().long() != row
    drop = off_diagonal & (torch.arange(row.numel()) % 7 == 0)
    return torch.sparse_csr_tensor(
        spd_csr.crow_indices(),
        spd_csr.col_indices(),
        spd_csr.values().masked_fill(drop, 0.0),
        spd_csr.shape,
        check_invariants=False,
    )


@pytest.fixture
def indefinite_csr(spd_csr: torch.Tensor) -> torch.Tensor:
    """``spd_csr`` with the diagonal of rows 2 and 9 negated: IC(0) breaks down there or earlier."""
    row = torch.repeat_interleave(
        torch.arange(spd_csr.shape[0]), spd_csr.crow_indices().diff().long()
    )
    flip = (spd_csr.col_indices().long() == row) & ((row == 2) | (row == 9))
    return torch.sparse_csr_tensor(
        spd_csr.crow_indices(),
        spd_csr.col_indices(),
        torch.where(flip, -spd_csr.values(), spd_csr.values()),
        spd_csr.shape,
        check_invariants=False,
    )


@pytest.fixture
def nonsymmetric_dense() -> torch.Tensor:
    """Seeded random nonsymmetric diagonally dominant sparse matrix (n = 120)."""
    generator = torch.Generator().manual_seed(4321)
    n = 120
    mask = torch.rand(n, n, generator=generator) < 0.05
    weights = -torch.rand(n, n, generator=generator, dtype=torch.float64) * mask
    return weights + torch.diag(weights.abs().sum(dim=1) + 1.0)


@pytest.fixture(params=["lap2d", "box3d", "nonsymmetric"])
def ilu_dense(request: pytest.FixtureRequest) -> torch.Tensor:
    """Each ILU(0) test matrix in dense float64 form: symmetric and not."""
    return request.getfixturevalue(f"{request.param}_dense")


@pytest.fixture
def ilu_csr(ilu_dense: torch.Tensor, index_dtype: torch.dtype) -> torch.Tensor:
    """``ilu_dense`` as CSR with ``index_dtype`` indices."""
    csr = ilu_dense.to_sparse_csr()
    return torch.sparse_csr_tensor(
        csr.crow_indices().to(index_dtype),
        csr.col_indices().to(index_dtype),
        csr.values(),
        csr.shape,
        check_invariants=False,
    )


@pytest.fixture
def force_torch_ilu0(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty ``ILU0_FACTORS_BY_DEVICE`` so every ILU(0) factorization takes the torch path."""
    from torchalg.sparse.preconditioners import ilu as ilu_module

    monkeypatch.setattr(ilu_module, "ILU0_FACTORS_BY_DEVICE", {})


@pytest.fixture
def force_library_triangular(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route every CPU triangular solve to MKL ``torch.triangular_solve``, the pre-native path."""
    from torchalg.sparse.kernels import triangular

    monkeypatch.setattr(
        triangular,
        "TRIANGULAR_SOLVER_BY_DEVICE",
        {"cpu": triangular._library_unless_zero_pivot},
    )


_SIDE_10K = 100


@pytest.fixture
def lap2d_10k_csr() -> torch.Tensor:
    """5-point Laplacian on a 100 x 100 grid (n = 10 000) built sparse."""
    n = _SIDE_10K * _SIDE_10K
    node = torch.arange(n)
    ix, iy = node % _SIDE_10K, node // _SIDE_10K
    rows, cols, vals = [node], [node], [torch.full((n,), 4.0, dtype=torch.float64)]
    for mask, shift in [
        (ix > 0, -1),
        (ix < _SIDE_10K - 1, 1),
        (iy > 0, -_SIDE_10K),
        (iy < _SIDE_10K - 1, _SIDE_10K),
    ]:
        rows.append(node[mask])
        cols.append(node[mask] + shift)
        vals.append(torch.full((int(mask.sum()),), -1.0, dtype=torch.float64))
    coo = torch.sparse_coo_tensor(
        torch.stack([torch.cat(rows), torch.cat(cols)]),
        torch.cat(vals),
        (n, n),
        check_invariants=False,
    )
    return coo.coalesce().to_sparse_csr()


@pytest.fixture(
    params=["lap2d", "box3d", pytest.param("lap2d_10k", marks=pytest.mark.slow)],
)
def grid_csr(request: pytest.FixtureRequest) -> torch.Tensor:
    """Sparse SPD grid operator: two small fixtures and n = 10 000 (slow)."""
    if request.param == "lap2d_10k":
        return request.getfixturevalue("lap2d_10k_csr")
    return request.getfixturevalue(f"{request.param}_dense").to_sparse_csr()


@pytest.fixture
def with_threads() -> Iterator[Callable[[int], AbstractContextManager[None]]]:
    """Runs a block under ``torch.set_num_threads(count)``; restores the count after."""
    saved = torch.get_num_threads()

    @contextmanager
    def threads(count: int) -> Iterator[None]:
        torch.set_num_threads(count)
        try:
            yield
        finally:
            torch.set_num_threads(saved)

    yield threads
    torch.set_num_threads(saved)


@pytest.fixture
def spd_rhs(grid_csr: torch.Tensor) -> torch.Tensor:
    """Seeded float64 right-hand side of ``grid_csr``."""
    generator = torch.Generator().manual_seed(21)
    return torch.rand(grid_csr.shape[0], generator=generator, dtype=torch.float64)


@pytest.fixture
def float32_csr(grid_csr: torch.Tensor) -> torch.Tensor:
    """``grid_csr`` with float32 values."""
    return torch.sparse_csr_tensor(
        grid_csr.crow_indices(),
        grid_csr.col_indices(),
        grid_csr.values().float(),
        grid_csr.shape,
        check_invariants=False,
    )


_POD_SNAPSHOTS = 30
_POD_RANK = 12

type Pod2gBuild = Callable[..., AMGPreconditioner]


@pytest.fixture
def pod_basis(grid_csr: torch.Tensor) -> torch.Tensor:
    """POD basis of seeded snapshots; parity needs a dense basis, not a good one."""
    generator = torch.Generator().manual_seed(11)
    snapshots = torch.randn(
        _POD_SNAPSHOTS, grid_csr.shape[0], generator=generator, dtype=torch.float64
    )
    return compute_pod_basis(snapshots, _POD_RANK)


@pytest.fixture
def pod2g(pod_basis: torch.Tensor) -> Pod2gBuild:
    """Builds a hand-built POD-2G ``AMGPreconditioner`` on a matrix, as the benchmark registry.

    No preset and no ``export``: the shared cycle must compile it by itself. The smoother
    defaults to the sparse weighted Jacobi; pass ``smoother=`` to swap it, and
    ``export=keep_torch_cycle`` for the torch-cycle oracle.
    """

    def build(
        matrix: torch.Tensor,
        smoother: MultigridSmoother | None = None,
        export: CycleExport = export_registered,
    ) -> AMGPreconditioner:
        cycle = VCycle(
            resolve_jacobi_default(None, None) if smoother is None else smoother,
            n_pre=2,
            n_post=2,
            coarse_solver_factory=dense_lu_coarse_solver,
            export=export,
        )
        return AMGPreconditioner(
            coarsening=PODCoarseningStrategy(pod_basis), cycle=cycle, n_levels=2, linear=True
        ).setup(matrix)

    return build


def with_cycle_export[P: MatrixSetupPreconditioner](preconditioner: P, export: CycleExport) -> P:
    """``preconditioner``, before ``setup``, with its solve cycle deciding forms by ``export``.

    The presets build their ``VCycle``/``WCycle`` inside; ``export=keep_torch_cycle`` turns
    one into the torch-cycle oracle of a parity test over the hierarchy its setup builds.
    """
    cycle = vars(preconditioner).get("_cycle")
    assert isinstance(cycle, VCycle | WCycle)
    cycle._export = export
    return preconditioner
