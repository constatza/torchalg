"""Native Arnoldi Krylov loop against the torch modified Gram-Schmidt loop (rounding only)."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg.utils import native, spectral
from torchalg.utils.csr_index import compact_csr_indices
from torchalg.utils.spectral import approximate_spectral_radius

KRYLOV_DIMENSION = 15
LOOP_RTOL = 1e-9
"""Normwise bound: rounding in the products and dots compounds over the 15 steps (2.5e-10
absolute in the last column of the random SPD case), and entries that vanish in exact
arithmetic differ relatively by O(1), so the comparison is on the whole array."""
ESTIMATE_RTOL = 1e-10


def _seeded_draw(seed: int) -> Callable[[int], torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return lambda n: torch.rand(n, generator=generator, dtype=torch.float64)


@pytest.fixture
def breakdown_csr() -> torch.Tensor:
    """Diagonal with three distinct eigenvalues: the Krylov space is exhausted after three steps."""
    values = torch.tensor([1.0, 2.0, 5.0], dtype=torch.float64).repeat(10)
    return torch.diag(values).to_sparse_csr()


@pytest.fixture
def first_vector(spd_csr: torch.Tensor, test_seed: int) -> torch.Tensor:
    """Normalized seeded start vector, as ``_arnoldi`` hands it to the loop."""
    start = _seeded_draw(test_seed)(spd_csr.shape[0])
    return start / torch.linalg.norm(start)


@pytest.fixture
def force_torch_krylov(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every device runs the torch Krylov loop."""
    monkeypatch.setattr(spectral, "KRYLOV_BY_DEVICE", {})


@pytest.fixture
def native_calls(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """Matrices handed to the native Krylov loop."""
    calls: list[torch.Tensor] = []
    real = native.arnoldi

    def spy(matrix: torch.Tensor, first: torch.Tensor, steps: int):
        calls.append(matrix)
        return real(matrix, first, steps)

    monkeypatch.setattr(native, "arnoldi", spy)
    return calls


def test_krylov_loop_matches_torch_loop(spd_csr: torch.Tensor, first_vector: torch.Tensor) -> None:
    matrix = compact_csr_indices(spd_csr)
    steps = min(matrix.shape[0], KRYLOV_DIMENSION)
    expected_basis, expected_hessenberg = spectral._torch_krylov(
        matrix, first_vector, steps, spectral._modified_gram_schmidt
    )

    basis, hessenberg = native.arnoldi(matrix, first_vector, steps)

    for got, expected in [(hessenberg, expected_hessenberg), (basis, expected_basis)]:
        assert got.shape == expected.shape
        assert torch.linalg.norm(got - expected) <= LOOP_RTOL * torch.linalg.norm(expected)


def test_estimate_matches_torch_path(
    spd_csr: torch.Tensor, test_seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = approximate_spectral_radius(spd_csr, _seeded_draw(test_seed))
    monkeypatch.setattr(spectral, "KRYLOV_BY_DEVICE", {})

    expected = approximate_spectral_radius(spd_csr, _seeded_draw(test_seed))

    torch.testing.assert_close(got, expected, rtol=ESTIMATE_RTOL, atol=0.0)


def test_breakdown_estimate_matches_torch_path(
    breakdown_csr: torch.Tensor, test_seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = approximate_spectral_radius(breakdown_csr, _seeded_draw(test_seed))
    monkeypatch.setattr(spectral, "KRYLOV_BY_DEVICE", {})

    expected = approximate_spectral_radius(breakdown_csr, _seeded_draw(test_seed))

    torch.testing.assert_close(got, expected, rtol=ESTIMATE_RTOL, atol=0.0)


def test_float64_csr_goes_native(
    spd_csr: torch.Tensor, test_seed: int, native_calls: list[torch.Tensor]
) -> None:
    approximate_spectral_radius(spd_csr, _seeded_draw(test_seed), restart=0)

    assert len(native_calls) == 1


def test_restarts_stay_native_in_real_dtype(
    spd_csr: torch.Tensor, test_seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real Ritz pair restarts from a float64 vector, so no pass falls back to torch."""
    starts: list[torch.Tensor] = []
    real_arnoldi = spectral._arnoldi

    def spy_arnoldi(matrix: torch.Tensor, start: torch.Tensor, maxiter: int, *args):
        starts.append(start)
        return real_arnoldi(matrix, start, maxiter, *args)

    def forbidden(*args: object) -> None:
        raise AssertionError("torch Krylov fallback ran")

    monkeypatch.setattr(spectral, "_arnoldi", spy_arnoldi)
    monkeypatch.setattr(spectral, "_default_torch_krylov", forbidden)

    approximate_spectral_radius(spd_csr, _seeded_draw(test_seed), maxiter=3, tol=1e-14, restart=2)

    assert len(starts) >= 2
    assert {start.dtype for start in starts} == {torch.float64}


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param(lambda m: m.to(torch.float32), id="float32"),
        pytest.param(lambda m: m.to_dense(), id="dense"),
    ],
)
def test_ineligible_matrices_stay_torch(
    spd_csr: torch.Tensor,
    test_seed: int,
    native_calls: list[torch.Tensor],
    variant: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    approximate_spectral_radius(variant(spd_csr), _seeded_draw(test_seed), restart=0)

    assert native_calls == []


def test_grad_requiring_matrix_stays_torch(
    spd_csr: torch.Tensor, test_seed: int, native_calls: list[torch.Tensor]
) -> None:
    values = spd_csr.values().clone().requires_grad_()
    matrix = torch.sparse_csr_tensor(
        spd_csr.crow_indices(), spd_csr.col_indices(), values, spd_csr.shape, check_invariants=False
    )

    approximate_spectral_radius(matrix, _seeded_draw(test_seed), restart=0)

    assert native_calls == []


@pytest.mark.slow
def test_native_loop_is_thread_count_independent(lap2d_10k_csr: torch.Tensor) -> None:
    matrix = compact_csr_indices(lap2d_10k_csr)
    start = _seeded_draw(0)(matrix.shape[0])
    first = start / torch.linalg.norm(start)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = native.arnoldi(matrix, first, KRYLOV_DIMENSION)
        torch.set_num_threads(4)
        four = native.arnoldi(matrix, first, KRYLOV_DIMENSION)
    finally:
        torch.set_num_threads(threads)

    assert torch.equal(one[0], four[0])
    assert torch.equal(one[1], four[1])
