"""The shared depth rule: SA, adaptive SA and the learned local prolongator stop on coarse rows."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg.multigrid import build_hierarchy
from torchalg.multigrid.depth import CoarseSizeLimit, LevelCount
from torchalg.multigrid.protocols import CoarseningStrategy
from torchalg.preconditioners.implementations.pod.generators import SmoothedOperator
from torchalg.preconditioners.implementations.pod.local_prolongator import (
    LocalProlongatorCoarsening,
    RelativeFloor,
    fit_local_prolongator,
)
from torchalg.sparse.preconditioners.amg.adaptive import adaptive_sa_hierarchy
from torchalg.sparse.preconditioners.amg.transfer import SparseTransferOperator
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.utils.tentative import NoCoarseNodeError

THETA = 0.08
WEAK_RATIO = 3e-2
MAX_COARSE = 40
ADAPTIVE_CANDIDATES = 2
SIDES = (16, 24)

LevelRows = Callable[[torch.Tensor, CoarseSizeLimit], list[int]]


def _sa_rows(matrix: torch.Tensor, depth: CoarseSizeLimit) -> list[int]:
    hierarchy = build_hierarchy(matrix, vcycle_amg(theta=THETA).coarsening, depth)
    return [level.matrix.shape[0] for level in hierarchy.levels]


def _adaptive_rows(matrix: torch.Tensor, depth: CoarseSizeLimit) -> list[int]:
    result = adaptive_sa_hierarchy(
        matrix, num_candidates=ADAPTIVE_CANDIDATES, theta=THETA, depth=depth
    )
    return [level.shape[0] for level in result.matrices]


def _local_prolongator_rows(matrix: torch.Tensor, depth: CoarseSizeLimit) -> list[int]:
    smoothed = SmoothedOperator(matrix, vcycle_amg(theta=THETA, depth=depth).setup(matrix))
    fit = fit_local_prolongator([smoothed], 2, RelativeFloor(0.3), THETA)
    hierarchy = LocalProlongatorCoarsening(fit).build_hierarchy(matrix, depth)
    return [level.matrix.shape[0] for level in hierarchy.levels]


@pytest.fixture
def anisotropic(request: pytest.FixtureRequest) -> torch.Tensor:
    """CSR 5-point operator ``-u_xx - WEAK_RATIO u_yy`` on a square of the requested side."""
    side = request.param
    line = 2 * torch.eye(side, dtype=torch.float64)
    line -= torch.diag(torch.ones(side - 1, dtype=torch.float64), 1)
    line -= torch.diag(torch.ones(side - 1, dtype=torch.float64), -1)
    eye = torch.eye(side, dtype=torch.float64)
    return (torch.kron(line, eye) + WEAK_RATIO * torch.kron(eye, line)).to_sparse_csr()


class _IdentityCoarsening:
    """A coarsening that never reduces: the coarse level is the fine one."""

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, SparseTransferOperator]:
        eye = torch.eye(A.shape[0], dtype=A.dtype).to_sparse_csr()
        return A, SparseTransferOperator(eye)


@pytest.fixture
def identity_coarsening() -> CoarseningStrategy:
    return _IdentityCoarsening()


@pytest.mark.parametrize("anisotropic", SIDES, indirect=True)
@pytest.mark.parametrize(
    "level_rows", [_sa_rows, _adaptive_rows, _local_prolongator_rows], ids=["sa", "asa", "pod-sa"]
)
def test_hierarchy_stops_at_the_first_level_within_the_row_limit(
    anisotropic: torch.Tensor, level_rows: LevelRows
) -> None:
    rows = level_rows(anisotropic, CoarseSizeLimit(max_coarse=MAX_COARSE))

    assert len(rows) >= 2
    assert rows[-1] <= MAX_COARSE
    assert all(count > MAX_COARSE for count in rows[:-1])


@pytest.mark.parametrize("anisotropic", SIDES[:1], indirect=True)
def test_a_stalled_coarsening_ends_the_hierarchy(
    anisotropic: torch.Tensor, identity_coarsening: CoarseningStrategy
) -> None:
    stalled = build_hierarchy(anisotropic, identity_coarsening, CoarseSizeLimit(max_coarse=1))
    counted = build_hierarchy(anisotropic, identity_coarsening, LevelCount(3))

    assert len(stalled.levels) == 1
    assert len(counted.levels) == 3


@pytest.mark.parametrize("anisotropic", SIDES[:1], indirect=True)
def test_the_level_cap_ends_a_hierarchy_above_the_row_limit(anisotropic: torch.Tensor) -> None:
    rows = _sa_rows(anisotropic, CoarseSizeLimit(max_coarse=1, max_levels=2))

    assert len(rows) == 2
    assert rows[-1] > 1


def test_a_coarse_level_without_strong_connections_ends_the_hierarchy() -> None:
    """A size limit stops on a level nothing aggregates on; a level count asks for it and fails."""
    off = torch.ones(59, dtype=torch.float64)
    matrix = 4 * torch.eye(60, dtype=torch.float64) - torch.diag(off, 1) - torch.diag(off, -1)
    coarsening = vcycle_amg().coarsening

    limited = build_hierarchy(matrix.to_sparse_csr(), coarsening, CoarseSizeLimit(max_coarse=1))

    assert [level.matrix.shape[0] for level in limited.levels] == [60, 20]
    with pytest.raises(NoCoarseNodeError):
        build_hierarchy(matrix.to_sparse_csr(), coarsening, LevelCount(3))


@pytest.mark.parametrize(
    "build",
    [
        lambda: CoarseSizeLimit(max_coarse=0),
        lambda: CoarseSizeLimit(max_levels=1),
        lambda: LevelCount(0),
    ],
    ids=["no-coarse-rows", "no-coarse-level", "no-level"],
)
def test_depth_rules_reject_impossible_bounds(build: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        build()
