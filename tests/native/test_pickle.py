"""A pickled triangular preconditioner rebuilds its native copies on load and applies the same."""

from __future__ import annotations

import pickle
from collections.abc import Callable

import pytest
import torch

from torchalg.preconditioners.base import MatrixSetupPreconditioner
from torchalg.sparse.kernels.triangular import NativeTriangularSolve
from torchalg.sparse.preconditioners.ic0 import IC0Preconditioner, sparse_ic0
from torchalg.sparse.preconditioners.icholesky import ICholeskyPreconditioner
from torchalg.sparse.preconditioners.ilu import ILUPreconditioner
from torchalg.utils import native

type Triangular = IC0Preconditioner | ILUPreconditioner | ICholeskyPreconditioner

_BUILDERS: dict[str, Callable[[torch.Tensor], Triangular]] = {
    "ic0": lambda matrix: IC0Preconditioner().setup(matrix),
    "ilu0": lambda matrix: ILUPreconditioner().setup(matrix),
    "icholesky": lambda matrix: ICholeskyPreconditioner().setup(sparse_ic0(matrix)),
}


@pytest.fixture(params=list(_BUILDERS), ids=list(_BUILDERS))
def triangular(request: pytest.FixtureRequest, spd_csr: torch.Tensor) -> Triangular:
    return _BUILDERS[request.param](spd_csr)


@pytest.fixture
def rhs(spd_csr: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(11)
    return torch.rand(spd_csr.shape[0], generator=generator, dtype=torch.float64)


def _round_trip[T: MatrixSetupPreconditioner](preconditioner: T) -> T:
    return pickle.loads(pickle.dumps(preconditioner))


def test_round_trip_applies_the_same(triangular: Triangular, rhs: torch.Tensor) -> None:
    loaded = _round_trip(triangular)

    assert torch.equal(loaded.apply(rhs), triangular.apply(rhs))


def test_round_trip_rebuilds_the_native_copies(triangular: Triangular) -> None:
    solves = _round_trip(triangular)._state().solves

    for half in (solves.forward_solve, solves.backward_solve):
        assert isinstance(half, NativeTriangularSolve)
        assert half.native_copy is not None
    assert isinstance(_round_trip(triangular).native_pcg_preconditioner(), native.PcgTriangularPair)
