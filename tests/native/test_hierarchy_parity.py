"""Hierarchy oracle for the float-greedy native setup rows S16 and S17.

The smoothed prolongation (S16) and the Galerkin product (S17) feed the next level's
strength threshold, so a rounding difference could move an aggregate. Each row passes only
when, with that row native and every other setup step as shipped, every preset builds a
hierarchy whose every reachable tensor has the torch path's shape and stored count, and
PCG takes the same number of iterations. The cases are the benchmark grids at n = 2744 and
10 000 with int32 and int64 indices.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import product

import pytest
import torch

from torchalg import pcg
from torchalg.preconditioners.base import MatrixSetupPreconditioner
from torchalg.sparse.kernels import galerkin
from torchalg.sparse.preconditioners.amg import aggregation
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAPreconditioner
from torchalg.sparse.preconditioners.amg.bootcmatch import BootCMatchPreconditioner
from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner
from torchalg.sparse.preconditioners.amg.smoothers import GaussSeidelSmoother
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg

pytestmark = pytest.mark.slow

_SEED = 0
_N_LEVELS = 3
_THETA = 0.02
_BOOTCMATCH_MAX_LEVELS = 5
_RTOL = 1e-8
_MAXITER = 500
_RHS_SEED = 11
_BOX_DIAGONAL_MARGIN = 0.5
"""Added to the 26 neighbour weights so the 27-point box is strictly diagonally dominant."""

_LAP2D_SIDES = {"n2704": 52, "n10000": 100}
_BOX3D_SIDES = {"n2744": 14, "n10648": 22}

_PRESETS: dict[str, Callable[[], MatrixSetupPreconditioner]] = {
    "sa": lambda: vcycle_amg(n_levels=_N_LEVELS, theta=_THETA),
    "sa_gs": lambda: vcycle_amg(n_levels=_N_LEVELS, theta=_THETA, smoother=GaussSeidelSmoother()),
    "adaptive_sa": lambda: AdaptiveSAPreconditioner(seed=_SEED),
    "adaptive_sa_gs": lambda: AdaptiveSAPreconditioner(seed=_SEED, smoother=GaussSeidelSmoother()),
    "bootstrap": lambda: BootstrapAMGPreconditioner(seed=_SEED),
    "bootstrap_gs": lambda: BootstrapAMGPreconditioner(seed=_SEED, smoother=GaussSeidelSmoother()),
    "bootcmatch": lambda: BootCMatchPreconditioner(seed=_SEED, max_levels=_BOOTCMATCH_MAX_LEVELS),
}

_S16 = (aggregation, "SMOOTHED_PROLONGATION_BY_DEVICE")
_S17 = (galerkin, "GALERKIN_BY_DEVICE")
_ROWS = {"S16": [_S16], "S17": [_S17], "S16+S17": [_S16, _S17]}
"""Registries each case routes native; the torch side empties both."""

type Structure = list[tuple[tuple[int, ...], int]]
type Outcome = tuple[Structure, int] | str


def _grid_operator(side: int, offsets: list[tuple[int, ...]], diagonal: float) -> torch.Tensor:
    """``diagonal`` on every node and ``-1`` to each in-grid neighbour at ``offsets``."""
    dims = len(offsets[0])
    n = side**dims
    node = torch.arange(n)
    coords = [(node // side**axis) % side for axis in range(dims)]
    rows, cols = [node], [node]
    vals = [torch.full((n,), diagonal, dtype=torch.float64)]
    for offset in offsets:
        inside = torch.ones(n, dtype=torch.bool)
        shift = 0
        for axis, step in enumerate(offset):
            inside &= (coords[axis] + step >= 0) & (coords[axis] + step < side)
            shift += step * side**axis
        rows.append(node[inside])
        cols.append(node[inside] + shift)
        vals.append(torch.full((int(inside.sum()),), -1.0, dtype=torch.float64))
    coo = torch.sparse_coo_tensor(
        torch.stack([torch.cat(rows), torch.cat(cols)]),
        torch.cat(vals),
        (n, n),
        check_invariants=False,
    )
    return coo.coalesce().to_sparse_csr()


def _lap2d(side: int) -> torch.Tensor:
    return _grid_operator(side, [(1, 0), (-1, 0), (0, 1), (0, -1)], 4.0)


def _box3d(side: int) -> torch.Tensor:
    offsets = [o for o in product((-1, 0, 1), repeat=3) if any(o)]
    return _grid_operator(side, offsets, len(offsets) + _BOX_DIAGONAL_MARGIN)


_GRIDS: dict[str, Callable[[], torch.Tensor]] = {
    **{f"lap2d-{size}": (lambda s=side: _lap2d(s)) for size, side in _LAP2D_SIDES.items()},
    **{f"box3d-{size}": (lambda s=side: _box3d(s)) for size, side in _BOX3D_SIDES.items()},
}


@pytest.fixture(scope="module", params=list(_GRIDS))
def grid(request: pytest.FixtureRequest) -> torch.Tensor:
    """Benchmark grid operator with int64 indices."""
    return _GRIDS[request.param]()


@pytest.fixture(params=[torch.int32, torch.int64], ids=["int32", "int64"])
def operator(grid: torch.Tensor, request: pytest.FixtureRequest) -> torch.Tensor:
    """``grid`` with int32 or int64 indices."""
    return torch.sparse_csr_tensor(
        grid.crow_indices().to(request.param),
        grid.col_indices().to(request.param),
        grid.values(),
        grid.shape,
        check_invariants=False,
    )


@pytest.fixture
def rhs(grid: torch.Tensor) -> torch.Tensor:
    """Seeded right-hand side of the PCG solve."""
    generator = torch.Generator().manual_seed(_RHS_SEED)
    return torch.rand(grid.shape[0], generator=generator, dtype=torch.float64)


def _structure(obj: object, seen: set[int], out: Structure) -> Structure:
    """Shapes and stored counts of every tensor reachable from ``obj``, in attribute order."""
    if id(obj) in seen:
        return out
    seen.add(id(obj))
    match obj:
        case torch.Tensor():
            stored = obj._nnz() if obj.layout == torch.sparse_csr else -1
            out.append((tuple(obj.shape), int(stored)))
        case dict():
            for value in obj.values():
                _structure(value, seen, out)
        case list() | tuple():
            for value in obj:
                _structure(value, seen, out)
        case _:
            names = list(getattr(obj, "__dict__", {}))
            for cls in type(obj).__mro__:
                names += [s for s in getattr(cls, "__slots__", ()) if isinstance(s, str)]
            for name in names:
                if not name.startswith("__") and hasattr(obj, name):
                    _structure(getattr(obj, name), seen, out)
    return out


def _outcome(preset: str, matrix: torch.Tensor, rhs: torch.Tensor) -> Outcome:
    """Hierarchy structure and PCG iterations, or the error both paths must share."""
    preconditioner = _PRESETS[preset]()
    try:
        preconditioner.setup(matrix)
    except ValueError as error:
        return str(error)
    _, info = pcg(matrix, rhs, preconditioner=preconditioner, rtol=_RTOL, maxiter=_MAXITER)
    return _structure(preconditioner, set(), []), info.iterations


@pytest.mark.parametrize("row", list(_ROWS))
@pytest.mark.parametrize("preset", list(_PRESETS))
def test_hierarchy_and_iterations_identical(
    preset: str,
    row: str,
    operator: torch.Tensor,
    rhs: torch.Tensor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_registries = {(module, name): getattr(module, name) for module, name in (_S16, _S17)}
    for module, name in native_registries:
        monkeypatch.setattr(module, name, {})
    expected = _outcome(preset, operator, rhs)
    for module, name in _ROWS[row]:
        monkeypatch.setattr(module, name, native_registries[module, name])

    got = _outcome(preset, operator, rhs)

    assert got == expected
