"""The shared depth rule: SA, adaptive SA and the learned local prolongator stop on coarse rows.

Every hierarchy also says why it stopped, so one that ended above the row limit is told apart.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg.multigrid import AMGPreconditioner, build_hierarchy
from torchalg.multigrid.depth import (
    TWO_GRID,
    CoarseningStop,
    CoarseSizeLimit,
    HierarchyDepth,
    LevelCount,
)
from torchalg.multigrid.protocols import CoarseningStrategy
from torchalg.preconditioners.implementations.pod.generators import (
    PreconditionedCGErrors,
    SmoothedOperator,
)
from torchalg.preconditioners.implementations.pod.local_prolongator import (
    LocalProlongatorCoarsening,
    RelativeFloor,
    fit_local_prolongator,
    local_prolongator_amg,
)
from torchalg.sparse.preconditioners.amg.adaptive import (
    AdaptiveSAPreconditioner,
    adaptive_sa_hierarchy,
)
from torchalg.sparse.preconditioners.amg.transfer import SparseTransferOperator
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.utils.tentative import NoCoarseNodeError

THETA = 0.08
SOURCE = PreconditionedCGErrors(steps=10, snapshots_per_member=64)
"""Snapshot source of the learned prolongator's fits."""
SEED = 0
WEAK_RATIO = 3e-2
MAX_COARSE = 40
ADAPTIVE_CANDIDATES = 2
SIDES = (16, 24)
WEAK_ROWS = 60
WEAK_THETA = 0.25
"""Accepts the couplings of ``tridiag(-1, 4, -1)`` and none of its first coarse level."""
ISOLATING_THETA = 0.9
"""Accepts no coupling of ``tridiag(-1, 4, -1)`` itself."""

LevelRows = Callable[[torch.Tensor, CoarseSizeLimit], list[int]]
Setup = Callable[[torch.Tensor, CoarseSizeLimit], AMGPreconditioner]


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
    fit = fit_local_prolongator([smoothed], SOURCE, 2, RelativeFloor(0.3), THETA, seed=SEED)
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
    assert stalled.stop is CoarseningStop.STALLED
    assert len(counted.levels) == 3
    assert counted.stop is CoarseningStop.LEVEL_COUNT


@pytest.mark.parametrize("anisotropic", SIDES[:1], indirect=True)
def test_the_level_cap_ends_a_hierarchy_above_the_row_limit(anisotropic: torch.Tensor) -> None:
    rows = _sa_rows(anisotropic, CoarseSizeLimit(max_coarse=1, max_levels=2))

    assert len(rows) == 2
    assert rows[-1] > 1


@pytest.fixture
def weakly_coupled_coarse_level() -> torch.Tensor:
    """CSR ``tridiag(-1, 4, -1)``: SA and adaptive SA find no strong connection on its first coarse level."""
    off = torch.ones(WEAK_ROWS - 1, dtype=torch.float64)
    dense = 4 * torch.eye(WEAK_ROWS, dtype=torch.float64) - torch.diag(off, 1) - torch.diag(off, -1)
    return dense.to_sparse_csr()


def _sa(matrix: torch.Tensor, depth: CoarseSizeLimit) -> AMGPreconditioner:
    return vcycle_amg(theta=WEAK_THETA, depth=depth).setup(matrix)


def _adaptive(matrix: torch.Tensor, depth: CoarseSizeLimit) -> AMGPreconditioner:
    return AdaptiveSAPreconditioner(theta=WEAK_THETA, depth=depth).setup(matrix)


def _local_prolongator(matrix: torch.Tensor, depth: CoarseSizeLimit) -> AMGPreconditioner:
    fit = fit_local_prolongator(
        [SmoothedOperator(matrix, _sa(matrix, depth))],
        SOURCE,
        1,
        RelativeFloor(0.3),
        WEAK_THETA,
        seed=SEED,
    )
    return local_prolongator_amg(fit, depth).setup(matrix)


@pytest.mark.parametrize("setup", [_sa, _adaptive, _local_prolongator], ids=["sa", "asa", "pod-sa"])
def test_a_coarse_level_without_strong_connections_ends_the_hierarchy_above_the_limit(
    weakly_coupled_coarse_level: torch.Tensor, setup: Setup
) -> None:
    facts = setup(weakly_coupled_coarse_level, CoarseSizeLimit(max_coarse=1)).hierarchy_facts

    assert facts.stop is CoarseningStop.NO_STRONG_CONNECTION
    assert len(facts.levels) >= 2
    assert facts.levels[-1].rows > 1


def test_a_level_without_strong_connections_is_an_error_where_it_was_asked_for(
    weakly_coupled_coarse_level: torch.Tensor,
) -> None:
    """A level count asks for the level below; on the finest matrix nothing was coarsened."""
    with pytest.raises(NoCoarseNodeError):
        build_hierarchy(weakly_coupled_coarse_level, vcycle_amg().coarsening, LevelCount(3))
    with pytest.raises(NoCoarseNodeError):
        adaptive_sa_hierarchy(weakly_coupled_coarse_level, theta=ISOLATING_THETA)


@pytest.mark.parametrize("anisotropic", SIDES[:1], indirect=True)
@pytest.mark.parametrize(
    ("depth", "stop"),
    [
        (CoarseSizeLimit(max_coarse=MAX_COARSE), CoarseningStop.SIZE_LIMIT),
        (CoarseSizeLimit(max_coarse=1, max_levels=2), CoarseningStop.LEVEL_CAP),
        (TWO_GRID, CoarseningStop.LEVEL_COUNT),
    ],
    ids=["size-limit", "level-cap", "two-grid"],
)
def test_a_hierarchy_the_depth_rule_ended_reports_which_bound_did(
    anisotropic: torch.Tensor, depth: HierarchyDepth, stop: CoarseningStop
) -> None:
    hierarchy = build_hierarchy(anisotropic, vcycle_amg(theta=THETA).coarsening, depth)

    assert hierarchy.stop is stop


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
