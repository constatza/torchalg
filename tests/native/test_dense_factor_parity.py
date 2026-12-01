"""Native dense IC(0) / ILU(0) against the torch path (values rel <= 1e-12) and dispatch."""

from __future__ import annotations

import pytest
import torch

from torchalg import factories
from torchalg.preconditioners.implementations import ILUPreconditioner
from torchalg.preconditioners.implementations import _masked_factorization as masked
from torchalg.preconditioners.implementations.ic0 import IC0Preconditioner
from torchalg.utils import native

REL_TOL = 1e-12


@pytest.fixture
def nonsymmetric_dense() -> torch.Tensor:
    """Seeded sparse, nonsymmetric, diagonally dominant matrix (n = 120)."""
    generator = torch.Generator().manual_seed(4321)
    n = 120
    mask = torch.rand(n, n, generator=generator) < 0.06
    weights = torch.randn(n, n, generator=generator, dtype=torch.float64) * mask
    weights.fill_diagonal_(0.0)
    return weights + torch.diag(weights.abs().sum(dim=1) + 1.0)


@pytest.fixture
def indefinite_dense() -> torch.Tensor:
    """Symmetric matrix whose third IC(0) pivot is negative."""
    return torch.tensor([[4.0, 1.0, 0.0], [1.0, 4.0, 3.0], [0.0, 3.0, 1.0]], dtype=torch.float64)


@pytest.fixture
def force_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty both dense registries so every factorization takes the torch path."""
    monkeypatch.setattr(masked, "DENSE_IC0_BY_DEVICE", {})
    monkeypatch.setattr(masked, "DENSE_ILU0_BY_DEVICE", {})


@pytest.fixture
def native_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Names of the native dense kernels that ran."""
    calls: list[str] = []
    for name in ("dense_ic0_factor", "dense_ilu0_factor"):
        real = getattr(native, name)

        def spy(matrix: torch.Tensor, _real=real, _name=name) -> torch.Tensor:
            calls.append(_name)
            return _real(matrix)

        monkeypatch.setattr(native, name, spy)
    return calls


def _assert_close(native_out: torch.Tensor, oracle: torch.Tensor) -> None:
    scale = oracle.abs().clamp_min(torch.finfo(torch.float64).tiny)
    assert ((native_out - oracle).abs() / scale).max() <= REL_TOL
    assert torch.equal(native_out == 0, oracle == 0)


def test_ic0_matches_torch_path(spd_dense: torch.Tensor, request: pytest.FixtureRequest) -> None:
    result = masked.dense_ic0(spd_dense)
    request.getfixturevalue("force_torch")

    _assert_close(result, masked.dense_ic0(spd_dense))


def test_ilu0_matches_torch_path(spd_dense: torch.Tensor, request: pytest.FixtureRequest) -> None:
    result = masked.dense_ilu0(spd_dense)
    request.getfixturevalue("force_torch")

    _assert_close(result, masked.dense_ilu0(spd_dense))


def test_ilu0_nonsymmetric_matches_torch_path(
    nonsymmetric_dense: torch.Tensor, request: pytest.FixtureRequest
) -> None:
    result = masked.dense_ilu0(nonsymmetric_dense)
    request.getfixturevalue("force_torch")

    _assert_close(result, masked.dense_ilu0(nonsymmetric_dense))


def test_ilu0_zero_pivot_propagates_like_torch(request: pytest.FixtureRequest) -> None:
    singular = torch.tensor([[0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    result = masked.dense_ilu0(singular)
    request.getfixturevalue("force_torch")

    assert torch.equal(result, masked.dense_ilu0(singular))


def test_ic0_breakdown_matches_torch_path(
    indefinite_dense: torch.Tensor, request: pytest.FixtureRequest
) -> None:
    with pytest.raises(ValueError, match="IC\\(0\\) breakdown") as native_error:
        masked.dense_ic0(indefinite_dense)
    request.getfixturevalue("force_torch")
    with pytest.raises(ValueError, match="IC\\(0\\) breakdown") as oracle:
        masked.dense_ic0(indefinite_dense)

    assert type(native_error.value) is type(oracle.value)
    assert str(native_error.value) == str(oracle.value)


def test_ic0_missing_diagonal_matches_torch_path(request: pytest.FixtureRequest) -> None:
    zero_diagonal = torch.tensor([[0.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="IC\\(0\\) breakdown") as native_error:
        masked.dense_ic0(zero_diagonal)
    request.getfixturevalue("force_torch")
    with pytest.raises(ValueError, match="IC\\(0\\) breakdown") as oracle:
        masked.dense_ic0(zero_diagonal)

    assert str(native_error.value) == str(oracle.value)


def test_cpu_registry_entries_exist() -> None:
    assert "cpu" in masked.DENSE_IC0_BY_DEVICE
    assert "cpu" in masked.DENSE_ILU0_BY_DEVICE


def test_float64_goes_native(spd_dense: torch.Tensor, native_calls: list[str]) -> None:
    masked.dense_ic0(spd_dense)
    masked.dense_ilu0(spd_dense)

    assert native_calls == ["dense_ic0_factor", "dense_ilu0_factor"]


def test_grad_requiring_matrix_stays_torch_and_keeps_the_graph(
    lap2d_dense: torch.Tensor, native_calls: list[str]
) -> None:
    matrix = lap2d_dense.clone().requires_grad_()

    assert masked.dense_ic0(matrix).requires_grad
    assert masked.dense_ilu0(matrix).requires_grad
    assert native_calls == []


def test_float32_stays_torch(lap2d_dense: torch.Tensor, native_calls: list[str]) -> None:
    single = lap2d_dense.float()

    assert masked.dense_ic0(single).dtype == torch.float32
    assert masked.dense_ilu0(single).dtype == torch.float32
    assert native_calls == []


@pytest.mark.parametrize(
    "preconditioner", [IC0Preconditioner, ILUPreconditioner], ids=["ic0", "ilu"]
)
@pytest.mark.parametrize("fixture", ["lap2d_dense", "box3d_dense"])
def test_pcg_iteration_count_matches_torch_path(
    preconditioner: type[IC0Preconditioner | ILUPreconditioner],
    fixture: str,
    request: pytest.FixtureRequest,
) -> None:
    matrix = request.getfixturevalue(fixture)
    rhs = torch.ones(matrix.shape[0], dtype=torch.float64)

    _, result = factories.pcg(matrix, rhs, preconditioner=preconditioner().setup(matrix))
    request.getfixturevalue("force_torch")
    _, oracle = factories.pcg(matrix, rhs, preconditioner=preconditioner().setup(matrix))

    assert result.converged
    assert result.iterations == oracle.iterations
