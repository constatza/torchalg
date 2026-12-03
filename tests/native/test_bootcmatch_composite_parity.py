"""Parity and dispatch of BootCMatch's native composite (A3, rounding class).

On the native contract every hierarchy of the composite compiles (``NativeCycle``) and the
composite compiles over them (``NativeCycle`` over the composite handle): one extension call sweeps the cycles in
the torch composite's order, each on ``r - A x``. One apply must equal the torch composite
over the same hierarchies to ``rel <= 1e-12``; PCG must take the same iterations as the
torch loop over the torch composite and reach the same solution to ``rel <= 1e-10``; the
batched loop runs it too, column ``j`` bitwise its one-column apply. A composite of
K-cycles compiles the same way; flexible CG over it must take the torch composite's
iterations. Off the contract the torch composite runs. The torch oracle is the same
hierarchies with a kept torch form (``TorchCycleCause.KEPT``).
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from dataclasses import replace
from typing import NoReturn

import pytest
import torch

from torchalg import BatchedPCGSolver, LoopPolicy, _native_pcg, flexible_cg, pcg
from torchalg.models.execution import NativeApply, NativeLoop, RefusalReason
from torchalg.multigrid import Compiled, KCycleGamma, TorchCycle, VCycle, keep_torch_cycle
from torchalg.multigrid.hierarchy import PreparedHierarchy, TorchCycleCause
from torchalg.multigrid.protocols import MultigridSmoother
from torchalg.preconditioners.base import PreconditionerNotReadyError
from torchalg.sparse.preconditioners.amg._native_cycle import NativeCycle
from torchalg.sparse.preconditioners.amg.bootcmatch import BootCMatchPreconditioner
from torchalg.sparse.preconditioners.amg.smoothers import (
    ForwardBackwardGaussSeidelSmoother,
    GaussSeidelSmoother,
)
from torchalg.utils import native
from torchalg.utils.bootcmatch_options import SolveCycle

_APPLY_REL_TOL = 1e-12
_SOLUTION_REL_TOL = 1e-10
_SOLVE_RTOL = 1e-10
_MAXITER = 500
_HIERARCHIES = 3
_BATCH_ITERATIONS = 10
_COLUMNS = 3

type Build = Callable[[], BootCMatchPreconditioner]


def _ones(n: int) -> torch.Tensor:
    return torch.ones(n, dtype=torch.float64)


def _bootcmatch(
    smoother: MultigridSmoother | None = None,
    solve_cycle: SolveCycle = SolveCycle.V_CYCLE,
    hierarchies: int = _HIERARCHIES,
) -> BootCMatchPreconditioner:
    """A composite of ``hierarchies``: a rate target no composite meets keeps adding."""
    return BootCMatchPreconditioner(
        draw=_ones,
        # The default 40 n^(1/3) coarse bound leaves these n <= 216 grids a single level.
        max_coarse=10,
        rho_desired=1e-6,
        max_hierarchies=hierarchies,
        smoother=smoother,
        solve_cycle=solve_cycle,
    )


_BUILDS: dict[str, Build] = {
    "bootcmatch": _bootcmatch,
    "bootcmatch_gs": lambda: _bootcmatch(smoother=GaussSeidelSmoother()),
    "bootcmatch_fbgs": lambda: _bootcmatch(smoother=ForwardBackwardGaussSeidelSmoother()),
}


@pytest.fixture(params=list(_BUILDS))
def build(request: pytest.FixtureRequest) -> Build:
    """The weighted-Jacobi (default), Gauss-Seidel and forward/backward Gauss-Seidel solve cycles."""
    return _BUILDS[request.param]


@pytest.fixture
def matrix(grid_csr: torch.Tensor, index_dtype: torch.dtype) -> torch.Tensor:
    return torch.sparse_csr_tensor(
        grid_csr.crow_indices().to(index_dtype),
        grid_csr.col_indices().to(index_dtype),
        grid_csr.values(),
        grid_csr.shape,
        check_invariants=False,
    )


@pytest.fixture
def rhs(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(5)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)


@pytest.fixture
def block(matrix: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(13)
    return torch.rand(matrix.shape[0], _COLUMNS, generator=generator, dtype=torch.float64)


@pytest.fixture
def native_bcm(build: Build, matrix: torch.Tensor) -> BootCMatchPreconditioner:
    preconditioner = build().setup(matrix)
    assert len(preconditioner.hierarchies) == _HIERARCHIES
    return preconditioner


@pytest.fixture
def torch_bcm(native_bcm: BootCMatchPreconditioner) -> BootCMatchPreconditioner:
    return _torch_composite(native_bcm)


def _torch_composite(native_bcm: BootCMatchPreconditioner) -> BootCMatchPreconditioner:
    """The torch composite over the very hierarchies ``native_bcm`` built.

    A separate setup could differ: the bootstrap applies its compiled cycles, so rounding
    can change a later hierarchy.
    """
    kept = TorchCycle(TorchCycleCause.KEPT)
    preconditioner = pickle.loads(pickle.dumps(native_bcm))
    preconditioner._hierarchies = tuple(h.levels.exported(kept) for h in native_bcm.hierarchies)
    preconditioner._form = kept
    return preconditioner


@pytest.fixture
def torch_setup_bcm(build: Build, matrix: torch.Tensor) -> BootCMatchPreconditioner:
    """The same build with the solve cycle also kept torch, so the bootstrap is all torch."""
    preconditioner = build()
    solve_cycle = vars(preconditioner)["_cycle"]
    assert isinstance(solve_cycle, VCycle)
    solve_cycle._export = keep_torch_cycle
    preconditioner._bootcmatch_setup = replace(preconditioner._bootcmatch_setup, cycle=solve_cycle)
    return preconditioner.setup(matrix)


def _refuse(*_args: object) -> NoReturn:
    raise AssertionError("the native composite must not run here")


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


def test_composite_compiles_and_exports(
    native_bcm: BootCMatchPreconditioner, torch_bcm: BootCMatchPreconditioner
) -> None:
    form = native_bcm.cycle_form()
    assert isinstance(form, Compiled)
    assert isinstance(form.cycle, NativeCycle)
    assert isinstance(form.cycle.handle, native.MultigridComposite)
    assert isinstance(_native_pcg.preconditioner_export(native_bcm), native.PcgMultigrid)
    assert _native_pcg.preconditioner_export(torch_bcm) is RefusalReason.TORCH_CYCLE_KEPT


def test_one_apply_matches_the_torch_composite(
    native_bcm: BootCMatchPreconditioner, torch_bcm: BootCMatchPreconditioner, rhs: torch.Tensor
) -> None:
    assert _relative(native_bcm.apply(rhs), torch_bcm.apply(rhs)) <= _APPLY_REL_TOL


def test_block_columns_equal_one_column_applies_bitwise(
    native_bcm: BootCMatchPreconditioner, torch_bcm: BootCMatchPreconditioner, block: torch.Tensor
) -> None:
    got = native_bcm.apply(block)
    assert got.shape == block.shape
    for j in range(_COLUMNS):
        assert torch.equal(got[:, j], native_bcm.apply(block[:, j].contiguous()))
    assert _relative(got, torch_bcm.apply(block)) <= _APPLY_REL_TOL


def test_native_pcg_matches_the_torch_loop(
    native_bcm: BootCMatchPreconditioner,
    torch_bcm: BootCMatchPreconditioner,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
) -> None:
    x_native, got = pcg(matrix, rhs, preconditioner=native_bcm, rtol=_SOLVE_RTOL, maxiter=_MAXITER)
    x_torch, want = pcg(
        matrix,
        rhs,
        preconditioner=torch_bcm,
        rtol=_SOLVE_RTOL,
        maxiter=_MAXITER,
        loop=LoopPolicy.TORCH,
    )
    assert got.execution.loop == NativeLoop(NativeApply.CYCLE)
    assert got.converged
    assert got.iterations == want.iterations
    assert _relative(x_native, x_torch) <= _SOLUTION_REL_TOL


def test_batched_pcg_runs_the_native_composite(
    native_bcm: BootCMatchPreconditioner,
    torch_bcm: BootCMatchPreconditioner,
    matrix: torch.Tensor,
    block: torch.Tensor,
) -> None:
    plan = _native_pcg.batched_pcg_plan(matrix=matrix, b=block, preconditioner=native_bcm)
    assert isinstance(plan, _native_pcg.BatchedPcgPlan)
    got = BatchedPCGSolver(native_bcm).solve(matrix, block, iterations=_BATCH_ITERATIONS)
    want = BatchedPCGSolver(torch_bcm).solve(
        matrix, block, iterations=_BATCH_ITERATIONS, loop=LoopPolicy.TORCH
    )
    assert _relative(got, want) <= _SOLUTION_REL_TOL


@pytest.fixture(params=[None, ForwardBackwardGaussSeidelSmoother()], ids=["jacobi", "fbgs"])
def k_cycle_bcm(request: pytest.FixtureRequest, matrix: torch.Tensor) -> BootCMatchPreconditioner:
    """Several K-cycle hierarchies: the bootstrap runs its torch setup cycle, the solve native.

    Smoothed by the default weighted Jacobi, and by TOMS 2018's forward/backward Gauss-Seidel.
    """
    smoother: MultigridSmoother | None = request.param
    preconditioner = _bootcmatch(smoother=smoother, solve_cycle=SolveCycle.K_CYCLE).setup(matrix)
    assert len(preconditioner.hierarchies) == _HIERARCHIES
    return preconditioner


class TestKCycleComposite:
    """A composite of K-cycles compiles like one of V-cycles; flexible CG is its solver."""

    def test_composite_compiles(self, k_cycle_bcm: BootCMatchPreconditioner) -> None:
        form = k_cycle_bcm.cycle_form()
        assert isinstance(form, Compiled)
        assert isinstance(form.cycle, NativeCycle)
        assert isinstance(form.cycle.handle, native.MultigridComposite)
        assert isinstance(form.cycle.shape.gamma, KCycleGamma)

    def test_one_apply_matches_the_torch_composite(
        self, k_cycle_bcm: BootCMatchPreconditioner, rhs: torch.Tensor
    ) -> None:
        want = _torch_composite(k_cycle_bcm).apply(rhs)
        assert _relative(k_cycle_bcm.apply(rhs), want) <= _APPLY_REL_TOL

    def test_flexible_cg_matches_the_torch_composite(
        self, k_cycle_bcm: BootCMatchPreconditioner, matrix: torch.Tensor, rhs: torch.Tensor
    ) -> None:
        x_native, got = flexible_cg(
            matrix, rhs, preconditioner=k_cycle_bcm, rtol=_SOLVE_RTOL, maxiter=_MAXITER
        )
        x_torch, want = flexible_cg(
            matrix,
            rhs,
            preconditioner=_torch_composite(k_cycle_bcm),
            rtol=_SOLVE_RTOL,
            maxiter=_MAXITER,
        )
        assert got.converged
        assert got.iterations == want.iterations
        assert _relative(x_native, x_torch) <= _SOLUTION_REL_TOL


def test_default_k_cycle_bootcmatch_solves_natively(
    matrix: torch.Tensor, rhs: torch.Tensor
) -> None:
    """The default ``max_hierarchies`` (5) with the K-cycle: compiled, and FCG converges."""
    preconditioner = BootCMatchPreconditioner(
        draw=_ones, max_coarse=10, solve_cycle=SolveCycle.K_CYCLE
    ).setup(matrix)
    assert isinstance(preconditioner.cycle_form(), Compiled)
    _, result = flexible_cg(
        matrix, rhs, preconditioner=preconditioner, rtol=_SOLVE_RTOL, maxiter=_MAXITER
    )
    assert result.converged


def test_off_contract_runs_the_torch_composite(
    native_bcm: BootCMatchPreconditioner, rhs: torch.Tensor, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved = native_bcm.to(torch.float32)
    assert isinstance(moved.cycle_form(), TorchCycle)
    monkeypatch.setattr(native, "multigrid_apply", _refuse)
    assert torch.isfinite(moved.apply(rhs.to(torch.float32))).all()


def _csr_parts(matrix: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return matrix.crow_indices(), matrix.col_indices(), matrix.values()


def _level_matrices(preconditioner: BootCMatchPreconditioner) -> list[tuple[torch.Tensor, ...]]:
    return [
        _csr_parts(level.matrix)
        for hierarchy in preconditioner.hierarchies
        for level in hierarchy.levels.levels
    ]


def test_setup_runs_a_separate_kept_torch_cycle(native_bcm: BootCMatchPreconditioner) -> None:
    setup_cycle = native_bcm._bootcmatch_setup.cycle
    assert setup_cycle is not native_bcm._cycle
    assert isinstance(setup_cycle, VCycle)
    assert setup_cycle._export is keep_torch_cycle


def test_setup_is_bitwise_the_all_torch_setup(
    native_bcm: BootCMatchPreconditioner,
    torch_setup_bcm: BootCMatchPreconditioner,
    matrix: torch.Tensor,
    rhs: torch.Tensor,
) -> None:
    assert len(native_bcm.hierarchies) == len(torch_setup_bcm.hierarchies) == _HIERARCHIES
    got, want = _level_matrices(native_bcm), _level_matrices(torch_setup_bcm)
    assert [parts[0].numel() for parts in got] == [parts[0].numel() for parts in want]
    assert all(torch.equal(a, b) for g, w in zip(got, want, strict=True) for a, b in zip(g, w))
    _, native_result = pcg(
        matrix, rhs, preconditioner=native_bcm, rtol=_SOLVE_RTOL, maxiter=_MAXITER
    )
    _, torch_result = pcg(
        matrix,
        rhs,
        preconditioner=torch_setup_bcm,
        rtol=_SOLVE_RTOL,
        maxiter=_MAXITER,
        loop=LoopPolicy.TORCH,
    )
    assert native_result.iterations == torch_result.iterations


def test_setup_hierarchies_are_prepared_by_the_solve_cycle(
    native_bcm: BootCMatchPreconditioner,
) -> None:
    assert all(isinstance(h, PreparedHierarchy) for h in native_bcm.hierarchies)
    assert all(isinstance(h.form, Compiled) for h in native_bcm.hierarchies)


def test_unready_pickle_without_a_form_is_not_ready(build: Build) -> None:
    """A pickle from before the form existed lacks ``_form``; it must not raise AttributeError."""
    unready = build()
    del unready.__dict__["_form"]
    restored = pickle.loads(pickle.dumps(unready))
    with pytest.raises(PreconditionerNotReadyError):
        restored.cycle_form()
