"""Hierarchy facts: per-level rows and entries, and the complexities derived from them."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg.multigrid import AMGPreconditioner, HierarchyFacts, LevelFacts
from torchalg.multigrid.depth import CoarseningStop, CoarseSizeLimit
from torchalg.preconditioners.base import PreconditionerNotReadyError
from torchalg.preconditioners.implementations.amg import adaptive as dense_adaptive
from torchalg.preconditioners.implementations.amg import bootstrap as dense_bootstrap
from torchalg.preconditioners.implementations.amg import variants as dense_variants
from torchalg.preconditioners.implementations.pod.generators import (
    PreconditionedCGErrors,
    SmoothedOperator,
)
from torchalg.preconditioners.implementations.pod.local_prolongator import (
    RelativeFloor,
    fit_local_prolongator,
    local_prolongator_amg,
)
from torchalg.sparse.preconditioners.amg import adaptive as sparse_adaptive
from torchalg.sparse.preconditioners.amg import bootstrap as sparse_bootstrap
from torchalg.sparse.preconditioners.amg import variants as sparse_variants

ROWS = 81
DEPTH = CoarseSizeLimit(max_coarse=10)
LOCAL_RITZ_VECTORS = 2
LOCAL_FLOOR = RelativeFloor(0.3)
LOCAL_SOURCE = PreconditionedCGErrors(steps=10, snapshots_per_member=64)
LOCAL_SEED = 0
THETA = 0.25

Build = Callable[[torch.Tensor], AMGPreconditioner]


def _local_prolongator(matrix: torch.Tensor) -> AMGPreconditioner:
    smoothed = SmoothedOperator(
        matrix, sparse_variants.vcycle_amg(theta=THETA, depth=DEPTH).setup(matrix)
    )
    fit = fit_local_prolongator(
        [smoothed], LOCAL_SOURCE, LOCAL_RITZ_VECTORS, LOCAL_FLOOR, THETA, seed=LOCAL_SEED
    )
    return local_prolongator_amg(fit, DEPTH)


SPARSE_KINDS: dict[str, Build] = {
    "sa_v": lambda _: sparse_variants.vcycle_amg(depth=DEPTH),
    "sa_w": lambda _: sparse_variants.wcycle_amg(depth=DEPTH),
    "adaptive_sa": lambda _: sparse_adaptive.AdaptiveSAPreconditioner(depth=DEPTH),
    "local_prolongator": _local_prolongator,
    "bootstrap": lambda _: sparse_bootstrap.BootstrapAMGPreconditioner(),
}
DENSE_KINDS: dict[str, Build] = {
    "sa_v": lambda _: dense_variants.vcycle_amg(depth=DEPTH),
    "sa_w": lambda _: dense_variants.wcycle_amg(depth=DEPTH),
    "adaptive_sa": lambda _: dense_adaptive.AdaptiveSAPreconditioner(depth=DEPTH),
    "bootstrap": lambda _: dense_bootstrap.BootstrapAMGPreconditioner(),
}


@pytest.fixture
def poisson_dense(poisson_1d_factory: Callable[[int], torch.Tensor]) -> torch.Tensor:
    return poisson_1d_factory(ROWS).to(torch.float64)


@pytest.fixture
def poisson_csr(poisson_dense: torch.Tensor) -> torch.Tensor:
    return poisson_dense.to_sparse_csr()


@pytest.fixture
def hand_checked() -> HierarchyFacts:
    """Three levels: 8 rows with 20 entries, 4 with 10, 2 with 4."""
    return HierarchyFacts(
        (LevelFacts(8, 20), LevelFacts(4, 10), LevelFacts(2, 4)), CoarseningStop.SIZE_LIMIT
    )


def test_complexities_are_the_level_sums_over_the_finest(hand_checked: HierarchyFacts) -> None:
    assert hand_checked.operator_complexity == (20 + 10 + 4) / 20
    assert hand_checked.grid_complexity == (8 + 4 + 2) / 8


@pytest.mark.parametrize(
    "build",
    [
        lambda: LevelFacts(rows=0, nnz=0),
        lambda: LevelFacts(rows=3, nnz=2),
        lambda: HierarchyFacts((), CoarseningStop.SIZE_LIMIT),
    ],
)
def test_impossible_facts_are_rejected(build: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        build()


def test_smoothed_aggregation_on_1d_poisson_has_the_analytic_complexity(
    poisson_csr: torch.Tensor,
) -> None:
    """Aggregates of three nodes keep every level tridiagonal: both sums approach 3 / 2."""
    facts = sparse_variants.vcycle_amg(depth=DEPTH).setup(poisson_csr).hierarchy_facts

    assert facts.levels[0] == LevelFacts(rows=ROWS, nnz=3 * ROWS - 2)
    assert 1.3 < facts.operator_complexity < 1.7
    assert 1.3 < facts.grid_complexity < 1.7


@pytest.mark.parametrize(
    ("build", "sparse"),
    [(build, True) for build in SPARSE_KINDS.values()]
    + [(build, False) for build in DENSE_KINDS.values()],
    ids=[f"sparse-{kind}" for kind in SPARSE_KINDS] + [f"dense-{kind}" for kind in DENSE_KINDS],
)
def test_every_multilevel_kind_reports_its_levels(
    build: Build, sparse: bool, poisson_dense: torch.Tensor, poisson_csr: torch.Tensor
) -> None:
    matrix = poisson_csr if sparse else poisson_dense
    preconditioner = build(matrix)
    with pytest.raises(PreconditionerNotReadyError):
        _ = preconditioner.hierarchy_facts

    facts = preconditioner.setup(matrix).hierarchy_facts

    fine_nnz = 3 * ROWS - 2 if sparse else ROWS * ROWS
    assert facts.levels[0] == LevelFacts(rows=ROWS, nnz=fine_nnz)
    assert len(facts.levels) == preconditioner.n_levels
    rows = [level.rows for level in facts.levels]
    assert rows == sorted(rows, reverse=True)
    assert facts.operator_complexity > 1
    assert facts.grid_complexity > 1
