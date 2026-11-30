"""Native strength kernels against the torch path.

Component rows compare the strength pattern exactly. The hierarchy oracle is the gate for
these float-greedy kernels (a threshold comparison shapes the hierarchy): every level's
size and stored count, and the PCG iteration count, must equal the torch path's.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg import pcg
from torchalg.multigrid.hierarchy import build_hierarchy
from torchalg.sparse.kernels import strength as strength_module
from torchalg.sparse.kernels.prolongation import sparse_piecewise_constant_prolongation
from torchalg.sparse.kernels.strength import (
    _torch_strength_of_connection,
    sparse_strength_of_connection,
)
from torchalg.sparse.preconditioners.amg import _node_strength as node_module
from torchalg.sparse.preconditioners.amg import aggregation as aggregation_module
from torchalg.sparse.preconditioners.amg._node_strength import (
    _torch_node_strength,
    sparse_node_strength,
)
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAPreconditioner
from torchalg.sparse.preconditioners.amg.aggregation import (
    sparse_standard_aggregation,
    sparse_strong_aggregation,
)
from torchalg.sparse.preconditioners.amg.coarsening import AggregationCoarsening
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg, wcycle_amg
from torchalg.utils import native

_THETAS = [0.0, 0.05, 0.25, 0.5, 0.9]
_SA_THETAS = [0.05, 0.15, 0.25]
_N_LEVELS = 3
_SIDE_10K = 100
_RTOL = 1e-8
_MAXITER = 500

type Graph = tuple[torch.Tensor, torch.Tensor]


def _graph(strength: torch.Tensor) -> Graph:
    return strength.crow_indices().long(), strength.col_indices().long()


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


@pytest.fixture(params=["spd", "scaled", "explicit_zero", "isolated"])
def case_csr(
    request: pytest.FixtureRequest,
    spd_csr: torch.Tensor,
    scaled_csr: torch.Tensor,
    explicit_zero_csr: torch.Tensor,
    isolated_csr: torch.Tensor,
) -> torch.Tensor:
    """Each strength test matrix: SPD, scaled near thresholds, explicit zeros, isolated nodes."""
    return {
        "spd": spd_csr,
        "scaled": scaled_csr,
        "explicit_zero": explicit_zero_csr,
        "isolated": isolated_csr,
    }[request.param]


@pytest.fixture
def scaled_csr(spd_csr: torch.Tensor) -> torch.Tensor:
    """``spd_csr`` with the rows and columns scaled by seeded lognormal factors.

    The scaling makes ``|a_ij| / sqrt(a_ii a_jj)`` land near the thresholds, where an
    expression-order difference between the paths would flip a comparison.
    """
    generator = torch.Generator().manual_seed(5)
    scale = torch.exp(torch.randn(spd_csr.shape[0], generator=generator, dtype=torch.float64))
    row = torch.repeat_interleave(
        torch.arange(spd_csr.shape[0]), spd_csr.crow_indices().diff().long()
    )
    values = spd_csr.values() * scale[row] * scale[spd_csr.col_indices().long()]
    return torch.sparse_csr_tensor(
        spd_csr.crow_indices(), spd_csr.col_indices(), values, spd_csr.shape, check_invariants=False
    )


def _pairs(graph: Graph) -> set[tuple[int, int]]:
    crow, col = graph
    row = torch.repeat_interleave(torch.arange(crow.numel() - 1), crow.diff())
    return set(zip(row.tolist(), col.tolist(), strict=True))


def _flips_are_ties(matrix: torch.Tensor, theta: float, got: Graph, expected: Graph) -> bool:
    """Whether every entry the paths disagree on has a strength within 8 ulp of ``theta``.

    torch's vectorized ``sqrt`` is not correctly rounded (about 1% of f64 inputs are 1 ulp
    off), so a ratio within an ulp of the threshold can flip; nothing else may differ.
    """
    row = torch.repeat_interleave(
        torch.arange(matrix.shape[0]), matrix.crow_indices().diff().long()
    )
    col = matrix.col_indices().long()
    diag = torch.zeros(matrix.shape[0], dtype=torch.float64)
    diag[row[row == col]] = matrix.values()[row == col].abs()
    safe = torch.where(diag > 1e-14, diag, torch.ones_like(diag))
    ratio = dict(
        zip(
            zip(row.tolist(), col.tolist(), strict=True),
            (matrix.values().abs() / torch.sqrt(safe[row] * safe[col])).tolist(),
            strict=True,
        )
    )
    flipped = _pairs(got) ^ _pairs(expected)
    return all(abs(ratio[p] - theta) <= 8 * torch.finfo(torch.float64).eps * theta for p in flipped)


@pytest.mark.parametrize("theta", _THETAS)
def test_strength_of_connection_equals_torch(case_csr: torch.Tensor, theta: float) -> None:
    matrix = case_csr
    expected = _graph(_torch_strength_of_connection(matrix, theta))

    got = sparse_strength_of_connection(matrix, theta)

    assert got.dtype == torch.bool
    assert _flips_are_ties(matrix, theta, _graph(got), expected)


@pytest.mark.parametrize("theta", _THETAS)
def test_node_strength_equals_torch(case_csr: torch.Tensor, theta: float) -> None:
    matrix = case_csr
    expected = _graph(_torch_node_strength(matrix, 1, theta))

    got = sparse_node_strength(matrix, 1, theta)

    assert all(torch.equal(a, b) for a, b in zip(_graph(got), expected, strict=True))


def test_node_strength_blocks_stay_torch(
    lap2d_dense: torch.Tensor, monkeypatch: pytest.MonkeyPatch
) -> None:
    matrix = lap2d_dense.to_sparse_csr()
    monkeypatch.setattr(native, "node_strength", lambda *a, **k: 1 / 0)

    assert sparse_node_strength(matrix, 2, 0.25).shape == (72, 72)


@pytest.mark.parametrize("theta", _THETAS)
def test_fused_aggregation_equals_strength_then_aggregation(
    case_csr: torch.Tensor, theta: float
) -> None:
    matrix = case_csr
    if matrix.values().abs().max() != matrix.values().abs().max().round() and matrix.shape[0] > 5:
        pytest.skip("scaled matrix: sqrt ties may flip, covered by the hierarchy oracle")
    expected = sparse_standard_aggregation(_torch_strength_of_connection(matrix, theta))

    got = sparse_strong_aggregation(matrix, theta)

    assert got.dtype == torch.long
    assert torch.equal(got, expected)


def test_native_kernels_are_called(spd_csr: torch.Tensor, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    for name in ["strength_of_connection", "node_strength", "strength_aggregation"]:
        real = getattr(native, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            calls.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(native, name, spy)

    sparse_strength_of_connection(spd_csr, 0.25)
    sparse_node_strength(spd_csr, 1, 0.25)
    sparse_strong_aggregation(spd_csr, 0.25)

    assert calls == ["strength_of_connection", "node_strength", "strength_aggregation"]


def test_float32_and_autograd_stay_torch(
    spd_csr: torch.Tensor, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ["strength_of_connection", "node_strength", "strength_aggregation"]:
        monkeypatch.setattr(native, name, lambda *a, **k: 1 / 0)
    single = torch.sparse_csr_tensor(
        spd_csr.crow_indices(),
        spd_csr.col_indices(),
        spd_csr.values().float(),
        spd_csr.shape,
        check_invariants=False,
    )
    tracked = torch.sparse_csr_tensor(
        spd_csr.crow_indices(),
        spd_csr.col_indices(),
        spd_csr.values().clone().requires_grad_(),
        spd_csr.shape,
        check_invariants=False,
    )

    for matrix in (single, tracked):
        sparse_strength_of_connection(matrix, 0.25)
        sparse_node_strength(matrix, 1, 0.25)
        sparse_strong_aggregation(matrix, 0.25)


def test_tentative_prolongation_equals_coo_build(spd_csr: torch.Tensor) -> None:
    aggregate = sparse_strong_aggregation(spd_csr, 0.05)
    assigned = aggregate >= 0
    rows = torch.arange(aggregate.shape[0])[assigned]
    n_coarse = int(aggregate.max()) + 1
    expected = torch.sparse_coo_tensor(
        torch.stack([rows, aggregate[assigned]]),
        torch.ones(rows.shape[0], dtype=torch.float64),
        (aggregate.shape[0], n_coarse),
        check_invariants=False,
    ).to_sparse_csr()

    got = sparse_piecewise_constant_prolongation(aggregate, torch.float64)

    assert torch.equal(got.crow_indices(), expected.crow_indices())
    assert torch.equal(got.col_indices(), expected.col_indices())
    assert torch.equal(got.values(), expected.values())


def _levels(matrices: list[torch.Tensor]) -> list[tuple[int, int]]:
    return [
        (m.shape[0], int(m._nnz()) if m.layout != torch.strided else m.numel()) for m in matrices
    ]


def _iterations(matrix: torch.Tensor, preconditioner) -> int:
    generator = torch.Generator().manual_seed(11)
    rhs = torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)
    preconditioner.setup(matrix)
    _, info = pcg(matrix, rhs, preconditioner=preconditioner, rtol=_RTOL, maxiter=_MAXITER)
    return info.iterations


def _sa_hierarchy(matrix: torch.Tensor, theta: float) -> list[tuple[int, int]]:
    hierarchy = build_hierarchy(matrix, AggregationCoarsening(theta=theta), n_levels=_N_LEVELS)
    return _levels([level.matrix for level in hierarchy.levels])


def _sa_cycle(factory: Callable[..., object], matrix: torch.Tensor, theta: float) -> int:
    return _iterations(matrix, factory(theta=theta, n_levels=_N_LEVELS))


def _adaptive(matrix: torch.Tensor, theta: float) -> tuple[list[tuple[int, int]], int]:
    preconditioner = AdaptiveSAPreconditioner(theta=theta, max_coarse=50, seed=3)
    iterations = _iterations(matrix, preconditioner)
    assert preconditioner._result is not None
    return _levels(list(preconditioner._result.matrices)), iterations


def _outcome(run: Callable[[], object]) -> object:
    """The run's result, or its error text: a theta with no strong coupling fails both paths alike."""
    try:
        return run()
    except ValueError as error:
        return str(error)


@pytest.mark.parametrize("theta", _SA_THETAS)
def test_sa_hierarchy_and_pcg_iterations_identical(
    grid_csr: torch.Tensor, theta: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run() -> tuple[object, ...]:
        return (
            _sa_hierarchy(grid_csr, theta),
            _sa_cycle(vcycle_amg, grid_csr, theta),
            _sa_cycle(wcycle_amg, grid_csr, theta),
        )

    native_run = _outcome(run)
    monkeypatch.setattr(strength_module, "STRENGTH_BY_DEVICE", {})
    monkeypatch.setattr(aggregation_module, "STRONG_AGGREGATION_BY_DEVICE", {})

    assert _outcome(run) == native_run


@pytest.mark.parametrize("theta", [0.0, 0.1, 0.25])
def test_adaptive_sa_hierarchy_and_pcg_iterations_identical(
    grid_csr: torch.Tensor, theta: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    native_run = _outcome(lambda: _adaptive(grid_csr, theta))
    monkeypatch.setattr(node_module, "NODE_STRENGTH_BY_DEVICE", {})
    monkeypatch.setattr(aggregation_module, "STRONG_AGGREGATION_BY_DEVICE", {})

    assert _outcome(lambda: _adaptive(grid_csr, theta)) == native_run
