"""Native symmetric Gauss-Seidel against the torch sweeps (rounding class: rel <= 1e-12)."""

from __future__ import annotations

import copy

import pytest
import torch

from torchalg.sparse.preconditioners.amg import _gauss_seidel as gauss_seidel_module
from torchalg.sparse.preconditioners.amg._gauss_seidel import (
    NativeSymmetricGaussSeidel,
    PreparedSymmetricGaussSeidel,
    SweepProducts,
    prepare_csr_gauss_seidel,
)
from torchalg.utils import native as native_module
from torchalg.utils.device import moved_to

REL_TOL = 1e-12
STEPS = 3


def _close(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    return bool((actual - expected).norm() <= REL_TOL * expected.norm())


@pytest.fixture(params=list(SweepProducts), ids=lambda p: p.name)
def products(request: pytest.FixtureRequest) -> SweepProducts:
    """Both strict-product modes: solve-time and setup-stage sweeps."""
    return request.param


@pytest.fixture(params=["spd", "nonsymmetric"])
def gs_csr(
    request: pytest.FixtureRequest, spd_csr: torch.Tensor, ilu_csr: torch.Tensor
) -> torch.Tensor:
    """SPD and nonsymmetric CSR matrices in both index widths."""
    return spd_csr if request.param == "spd" else ilu_csr


@pytest.fixture
def zero_pivot_csr(spd_csr: torch.Tensor) -> torch.Tensor:
    """``spd_csr`` with the stored diagonal of row 3 zeroed: that row freezes to its target."""
    row = torch.repeat_interleave(
        torch.arange(spd_csr.shape[0]), spd_csr.crow_indices().diff().long()
    )
    zero = (spd_csr.col_indices().long() == row) & (row == 3)
    return torch.sparse_csr_tensor(
        spd_csr.crow_indices(),
        spd_csr.col_indices(),
        spd_csr.values().masked_fill(zero, 0.0),
        spd_csr.shape,
        check_invariants=False,
    )


@pytest.fixture(params=[1, 4], ids=["k1", "k4"])
def block(request: pytest.FixtureRequest, gs_csr: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Seeded ``(rhs, x)`` of shape ``(n, k)``."""
    generator = torch.Generator().manual_seed(11)
    shape = (gs_csr.shape[0], request.param)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float64),
        torch.randn(shape, generator=generator, dtype=torch.float64),
    )


@pytest.fixture
def vector(spd_csr: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Seeded ``(rhs, x)`` of shape ``(n,)`` for ``spd_csr``."""
    generator = torch.Generator().manual_seed(5)
    n = spd_csr.shape[0]
    return (
        torch.randn(n, generator=generator, dtype=torch.float64),
        torch.randn(n, generator=generator, dtype=torch.float64),
    )


@pytest.fixture
def every_third_row(spd_csr: torch.Tensor) -> torch.Tensor:
    """Updatable rows of a masked sweep."""
    return torch.arange(0, spd_csr.shape[0], 3)


def _native(matrix: torch.Tensor, products: SweepProducts) -> NativeSymmetricGaussSeidel:
    prepared = prepare_csr_gauss_seidel(matrix, products)
    assert isinstance(prepared, NativeSymmetricGaussSeidel)
    return prepared


def _torch(matrix: torch.Tensor, products: SweepProducts) -> PreparedSymmetricGaussSeidel:
    prepared = gauss_seidel_module._prepare_torch(matrix, products)
    assert isinstance(prepared, PreparedSymmetricGaussSeidel)
    return prepared


def test_smooth_matches_torch(
    gs_csr: torch.Tensor, block: tuple[torch.Tensor, ...], products: SweepProducts
) -> None:
    rhs, x = block
    expected = _torch(gs_csr, products).smooth(rhs, x, STEPS)
    assert _close(_native(gs_csr, products).smooth(rhs, x, STEPS), expected)


def test_smooth_from_zero_matches_torch(
    gs_csr: torch.Tensor, block: tuple[torch.Tensor, ...], products: SweepProducts
) -> None:
    rhs, _ = block
    expected = _torch(gs_csr, products).smooth_from_zero(rhs, STEPS)
    assert _close(_native(gs_csr, products).smooth_from_zero(rhs, STEPS), expected)


def test_residual_matches_torch(gs_csr: torch.Tensor, block: tuple[torch.Tensor, ...]) -> None:
    rhs, x = block
    native = _native(gs_csr, SweepProducts.FROM_SOLVES)
    assert torch.equal(native.residual(rhs, x), rhs - gs_csr @ x)


def test_vector_keeps_its_shape(spd_csr: torch.Tensor, vector: tuple[torch.Tensor, ...]) -> None:
    rhs, x = vector
    native = _native(spd_csr, SweepProducts.FROM_SOLVES)
    torch_path = _torch(spd_csr, SweepProducts.FROM_SOLVES)
    assert _close(native.smooth(rhs, x, STEPS), torch_path.smooth(rhs, x, STEPS))
    assert _close(native.smooth_from_zero(rhs, STEPS), torch_path.smooth_from_zero(rhs, STEPS))


def test_masked_rows_match_torch(
    spd_csr: torch.Tensor,
    vector: tuple[torch.Tensor, ...],
    every_third_row: torch.Tensor,
    products: SweepProducts,
) -> None:
    rhs, x = vector
    actual = _native(spd_csr, products).smooth(rhs, x, STEPS, rows=every_third_row)
    expected = _torch(spd_csr, products).smooth(rhs, x, STEPS, rows=every_third_row)
    assert _close(actual, expected)
    frozen = torch.ones_like(x, dtype=torch.bool)
    frozen[every_third_row] = False
    assert torch.equal(actual[frozen], x[frozen])


def test_zero_pivot_freezes_like_torch(
    zero_pivot_csr: torch.Tensor,
    vector: tuple[torch.Tensor, ...],
    every_third_row: torch.Tensor,
    products: SweepProducts,
) -> None:
    rhs, x = vector
    native = _native(zero_pivot_csr, products)
    torch_path = _torch(zero_pivot_csr, products)
    assert _close(native.smooth(rhs, x, STEPS), torch_path.smooth(rhs, x, STEPS))
    assert _close(native.smooth_from_zero(rhs, STEPS), torch_path.smooth_from_zero(rhs, STEPS))
    assert _close(
        native.smooth(rhs, x, STEPS, rows=every_third_row),
        torch_path.smooth(rhs, x, STEPS, rows=every_third_row),
    )


def test_zero_steps_return_the_start(
    spd_csr: torch.Tensor, vector: tuple[torch.Tensor, ...]
) -> None:
    rhs, x = vector
    native = _native(spd_csr, SweepProducts.FROM_SOLVES)
    assert torch.equal(native.smooth(rhs, x, 0), x)
    assert torch.equal(native.smooth_from_zero(rhs, 0), torch.zeros_like(rhs))


def test_grad_requiring_rhs_stays_torch_and_backprops(
    spd_csr: torch.Tensor, vector: tuple[torch.Tensor, ...]
) -> None:
    rhs, _ = vector
    rhs = rhs.clone().requires_grad_(True)
    native = _native(spd_csr, SweepProducts.FROM_SOLVES)
    native.smooth_from_zero(rhs, STEPS).sum().backward()
    assert rhs.grad is not None
    assert torch.isfinite(rhs.grad).all()


def test_grad_requiring_values_stay_torch(spd_csr: torch.Tensor) -> None:
    values = spd_csr.values().clone().requires_grad_(True)
    matrix = torch.sparse_csr_tensor(
        spd_csr.crow_indices(), spd_csr.col_indices(), values, spd_csr.shape, check_invariants=False
    )
    prepared = prepare_csr_gauss_seidel(matrix, SweepProducts.FROM_SOLVES)
    assert isinstance(prepared, PreparedSymmetricGaussSeidel)


def test_float32_stays_torch(spd_csr: torch.Tensor) -> None:
    prepared = prepare_csr_gauss_seidel(spd_csr.to(torch.float32), SweepProducts.FROM_SOLVES)
    assert isinstance(prepared, PreparedSymmetricGaussSeidel)


def test_deepcopy_and_copy_share_the_native_handle(spd_csr: torch.Tensor) -> None:
    native = _native(spd_csr, SweepProducts.FROM_SOLVES)
    assert copy.deepcopy(native.handle) is native.handle
    assert copy.copy(native.handle) is native.handle


@pytest.fixture
def native_sweeps(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """Right-hand sides handed to the native sweep."""
    calls: list[torch.Tensor] = []
    real = native_module.gauss_seidel_smooth

    def spy(handle, rhs, x, steps, active=None):
        calls.append(rhs)
        return real(handle, rhs, x, steps, active)

    monkeypatch.setattr(native_module, "gauss_seidel_smooth", spy)
    return calls


def test_single_columns_go_native_and_blocks_stay_torch(
    spd_csr: torch.Tensor, native_sweeps: list[torch.Tensor]
) -> None:
    generator = torch.Generator().manual_seed(2)
    n = spd_csr.shape[0]
    native = _native(spd_csr, SweepProducts.FROM_SOLVES)
    native.smooth_from_zero(torch.randn(n, generator=generator, dtype=torch.float64), 1)
    native.smooth_from_zero(torch.randn(n, 1, generator=generator, dtype=torch.float64), 1)
    assert len(native_sweeps) == 2
    native.smooth_from_zero(torch.randn(n, 4, generator=generator, dtype=torch.float64), 1)
    assert len(native_sweeps) == 2


def test_float32_move_resolves_the_torch_sweeps(
    spd_csr: torch.Tensor, vector: tuple[torch.Tensor, ...]
) -> None:
    rhs, _ = vector
    moved = moved_to(
        _native(spd_csr, SweepProducts.FROM_SOLVES), torch.device("cpu"), torch.float32
    )
    assert isinstance(moved, PreparedSymmetricGaussSeidel)
    expected = _torch(spd_csr.to(torch.float32), SweepProducts.FROM_SOLVES)
    assert torch.equal(
        moved.smooth_from_zero(rhs.float(), STEPS), expected.smooth_from_zero(rhs.float(), STEPS)
    )


def test_float64_host_move_resolves_the_native_sweeps(
    spd_csr: torch.Tensor, vector: tuple[torch.Tensor, ...]
) -> None:
    rhs, x = vector
    torch_path = _torch(spd_csr, SweepProducts.FROM_SOLVES)
    moved = moved_to(torch_path, torch.device("cpu"), torch.float64)
    assert isinstance(moved, NativeSymmetricGaussSeidel)
    assert _close(moved.smooth(rhs, x, STEPS), torch_path.smooth(rhs, x, STEPS))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_move_resolves_the_torch_sweeps(
    spd_csr: torch.Tensor, vector: tuple[torch.Tensor, ...]
) -> None:
    rhs, x = vector
    native = _native(spd_csr, SweepProducts.FROM_SOLVES)
    moved = moved_to(native, torch.device("cuda"), torch.float64)
    assert isinstance(moved, PreparedSymmetricGaussSeidel)
    assert _close(moved.smooth(rhs.cuda(), x.cuda(), STEPS).cpu(), native.smooth(rhs, x, STEPS))
