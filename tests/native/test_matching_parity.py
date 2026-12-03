"""Native BootCMatch matching equals the torch round loop exactly (comparisons only)."""

from __future__ import annotations

import pytest
import torch

from torchalg.sparse.kernels import bootcmatch_matching as matching_module
from torchalg.sparse.kernels.bootcmatch_matching import (
    MATCHING_BY_DEVICE,
    _torch_matching,
    bootcmatch_parallel_matching,
)
from torchalg.sparse.kernels.bootcmatch_weights import bootcmatch_edge_weights
from torchalg.sparse.preconditioners.amg.bootcmatch import BootCMatchPreconditioner
from torchalg.utils import native


def _csr_with_index(weights: torch.Tensor, index_dtype: torch.dtype) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        weights.crow_indices().to(index_dtype),
        weights.col_indices().to(index_dtype),
        weights.values(),
        weights.shape,
        check_invariants=False,
    )


def _oracle(weights: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The torch loop on int64 indices: it scatters ``col`` into an int64 buffer."""
    return _torch_matching(_csr_with_index(weights, torch.int64), mask)


def _with_values(weights: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        weights.crow_indices(),
        weights.col_indices(),
        values,
        weights.shape,
        check_invariants=False,
    )


@pytest.fixture
def smooth_vector(spd_csr: torch.Tensor) -> torch.Tensor:
    """Seeded positive test vector, as the BootCMatch caller supplies."""
    generator = torch.Generator().manual_seed(7)
    return torch.rand(spd_csr.shape[0], generator=generator, dtype=torch.float64) + 0.5


@pytest.fixture
def caller_weights(
    spd_csr: torch.Tensor, smooth_vector: torch.Tensor, index_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weights and fine-only mask exactly as ``BootCMatchCoarsening`` produces them."""
    weights, mask = bootcmatch_edge_weights(smooth_vector, spd_csr)
    return _csr_with_index(weights, index_dtype), mask


@pytest.fixture
def tied_weights(caller_weights: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Every stored weight equal: the lowest column must win every row."""
    weights, _ = caller_weights
    return _with_values(weights, torch.ones_like(weights.values()))


@pytest.fixture
def infinite_weights(caller_weights: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Row 3's heaviest stored weight is +inf and row 5's is -inf."""
    weights, _ = caller_weights
    values = weights.values().clone()
    crow = weights.crow_indices()
    values[int(crow[3])] = float("inf")
    values[int(crow[5])] = float("-inf")
    return _with_values(weights, values)


@pytest.fixture
def nan_weights(caller_weights: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """One NaN weight in row 4 and one in row 10."""
    weights, _ = caller_weights
    values = weights.values().clone()
    crow = weights.crow_indices()
    values[int(crow[4])] = float("nan")
    values[int(crow[10]) + 1] = float("nan")
    return _with_values(weights, values)


@pytest.fixture
def pointer_cycle(index_dtype: torch.dtype) -> torch.Tensor:
    """Non-symmetric 3-cycle 0 -> 1 -> 2 -> 0 of heaviest edges, never mutual."""
    return torch.sparse_csr_tensor(
        torch.tensor([0, 2, 4, 6], dtype=index_dtype),
        torch.tensor([1, 2, 0, 2, 0, 1], dtype=index_dtype),
        torch.tensor([3.0, 1.0, 1.0, 3.0, 3.0, 1.0], dtype=torch.float64),
        (3, 3),
        check_invariants=False,
    )


@pytest.fixture
def cycle_mask() -> torch.Tensor:
    return torch.zeros(3, dtype=torch.bool)


@pytest.fixture
def force_torch_matching(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty ``MATCHING_BY_DEVICE`` so every matching takes the torch path."""
    monkeypatch.setattr(matching_module, "MATCHING_BY_DEVICE", {})


def test_cpu_registry_entry_exists() -> None:
    assert "cpu" in MATCHING_BY_DEVICE


def test_native_equals_torch_on_caller_weights(
    caller_weights: tuple[torch.Tensor, torch.Tensor],
) -> None:
    weights, mask = caller_weights

    assert torch.equal(bootcmatch_parallel_matching(weights, mask), _oracle(weights, mask))


@pytest.mark.parametrize("fixture", ["tied_weights", "infinite_weights", "nan_weights"])
def test_native_equals_torch_on_edge_weights(
    fixture: str, request: pytest.FixtureRequest, caller_weights: tuple[torch.Tensor, torch.Tensor]
) -> None:
    weights = request.getfixturevalue(fixture)
    _, mask = caller_weights

    assert torch.equal(bootcmatch_parallel_matching(weights, mask), _oracle(weights, mask))


def test_native_raises_on_pointer_cycle(
    pointer_cycle: torch.Tensor, cycle_mask: torch.Tensor
) -> None:
    with pytest.raises(ValueError, match="no progress"):
        native.bootcmatch_matching(
            pointer_cycle.crow_indices(),
            pointer_cycle.col_indices(),
            pointer_cycle.values(),
            cycle_mask,
        )


def test_native_is_called(
    caller_weights: tuple[torch.Tensor, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = native.bootcmatch_matching

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(native, "bootcmatch_matching", spy)
    bootcmatch_parallel_matching(*caller_weights)

    assert calls == [1]


def test_float32_weights_stay_torch(
    caller_weights: tuple[torch.Tensor, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    weights, mask = caller_weights
    single = _csr_with_index(_with_values(weights, weights.values().float()), torch.int64)
    monkeypatch.setattr(native, "bootcmatch_matching", lambda *a, **k: 1 / 0)

    assert torch.equal(bootcmatch_parallel_matching(single, mask), _oracle(single, mask))


def _hierarchy_sizes(preconditioner: BootCMatchPreconditioner) -> list[list[int]]:
    return [
        [level.matrix.shape[0] for level in h.levels.levels] for h in preconditioner.hierarchies
    ]


@pytest.mark.parametrize("grid", ["lap2d_dense", "box3d_dense"])
def test_hierarchy_and_pcg_iterations_identical(
    grid: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    from torchalg import LoopPolicy, pcg

    matrix = request.getfixturevalue(grid).to_sparse_csr()
    generator = torch.Generator().manual_seed(11)
    rhs = torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)

    def run() -> tuple[list[list[int]], int]:
        preconditioner = BootCMatchPreconditioner(
            seed=3, max_levels=4, max_coarse=4, k_max=4, rho_desired=0.8, max_hierarchies=2
        )
        preconditioner.setup(matrix)
        _, info = pcg(
            matrix,
            rhs,
            preconditioner=preconditioner,
            rtol=1e-8,
            maxiter=300,
            loop=LoopPolicy.TORCH,
        )
        return _hierarchy_sizes(preconditioner), info.iterations

    native_run = run()
    monkeypatch.setattr(matching_module, "MATCHING_BY_DEVICE", {})

    assert run() == native_run
