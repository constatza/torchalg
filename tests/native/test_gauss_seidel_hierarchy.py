"""Hierarchy oracle for the native Gauss-Seidel sweeps.

Solve-time sweeps (A2) are a rounding-class component: the PCG iteration count of a
Gauss-Seidel V-cycle must equal the torch sweeps'. Setup stages relax with ``EXPLICIT``
sweeps whose rounding the coarsening and fitting amplify (S14, float-greedy), so adaptive
smoothed aggregation and bootstrap AMG (whose coarsening runs compatible relaxation) must
also build hierarchies with identical level sizes and stored counts.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from torchalg import LoopPolicy, pcg
from torchalg.multigrid import keep_torch_cycle
from torchalg.sparse.preconditioners.amg import _gauss_seidel as gauss_seidel_module
from torchalg.sparse.preconditioners.amg.adaptive import AdaptiveSAPreconditioner
from torchalg.sparse.preconditioners.amg.bootstrap import BootstrapAMGPreconditioner
from torchalg.sparse.preconditioners.amg.smoothers import GaussSeidelSmoother
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg

from .conftest import with_cycle_export

_N_LEVELS = 3
_THETA = 0.02
_RTOL = 1e-8
_MAXITER = 500

type Levels = list[tuple[int, int]]


def _iterations(matrix: torch.Tensor, preconditioner, loop: LoopPolicy) -> int:
    generator = torch.Generator().manual_seed(11)
    rhs = torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)
    if loop is LoopPolicy.TORCH:
        # The torch sweeps have no native form: the oracle's cycle is the torch one by design.
        with_cycle_export(preconditioner, keep_torch_cycle)
    preconditioner.setup(matrix)
    _, info = pcg(
        matrix, rhs, preconditioner=preconditioner, rtol=_RTOL, maxiter=_MAXITER, loop=loop
    )
    return info.iterations


def _levels(matrices: list[torch.Tensor]) -> Levels:
    return [(m.shape[0], int(m._nnz())) for m in matrices]


def _gs_vcycle(matrix: torch.Tensor, loop: LoopPolicy) -> int:
    smoother = GaussSeidelSmoother()
    return _iterations(
        matrix, vcycle_amg(n_levels=_N_LEVELS, theta=_THETA, smoother=smoother), loop
    )


def _adaptive(matrix: torch.Tensor, loop: LoopPolicy) -> tuple[Levels, int]:
    preconditioner = AdaptiveSAPreconditioner(max_coarse=50, seed=3)
    iterations = _iterations(matrix, preconditioner, loop)
    assert preconditioner._result is not None
    return _levels(list(preconditioner._result.matrices)), iterations


def _bootstrap(matrix: torch.Tensor, loop: LoopPolicy) -> tuple[Levels, int]:
    preconditioner = BootstrapAMGPreconditioner(
        k_r=6, eta=2, nu=3, caliber=3, max_levels=_N_LEVELS, max_coarse=4, seed=5
    )
    iterations = _iterations(matrix, preconditioner, loop)
    assert preconditioner._result is not None
    return _levels(list(preconditioner._result.matrices)), iterations


def _outcome(
    run: Callable[[torch.Tensor, LoopPolicy], object], matrix: torch.Tensor, loop: LoopPolicy
) -> object:
    """The run's result, or its error text: a grid too small to coarsen fails both paths alike."""
    try:
        return run(matrix, loop)
    except ValueError as error:
        return str(error)


@pytest.mark.parametrize(
    "run", [_gs_vcycle, _adaptive, _bootstrap], ids=["amg_gs", "adaptive_sa", "bootstrap"]
)
def test_hierarchy_and_pcg_iterations_identical(
    grid_csr: torch.Tensor,
    run: Callable[[torch.Tensor, LoopPolicy], object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_run = _outcome(run, grid_csr, LoopPolicy.AUTO)
    monkeypatch.setattr(gauss_seidel_module, "GAUSS_SEIDEL_BY_DEVICE", {})

    assert _outcome(run, grid_csr, LoopPolicy.TORCH) == native_run
