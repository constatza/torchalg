"""Shared building blocks for sparse prebuilt-hierarchy preconditioner presets.

Sparse-CSR sibling of
``preconditioners.implementations.amg._presets`` (dense; kept unmodified for
comparison).
Same algorithm, separate implementation, tested against the dense result: the
sparse tree never imports the dense tree (enforced by ``tach.toml``). ``adaptive.py``'s
sparse alpha-SA port follows the same preset shape as the dense one: run a
setup algorithm in ``setup()``, then wrap the resulting fixed hierarchy in
a ``torchalg.multigrid.AMGPreconditioner`` subclass whose ``setup`` is
overridden to ``_commit`` that hierarchy, so the engine never asks a
``CoarseningStrategy`` for a level.
That shape needs the same shared seeded randomness, setup-cycle wiring,
solve-cycle wiring, and placeholder ``CoarseningStrategy`` - built here from
this package's own sparse ``GaussSeidelMemo``/``dense_pseudo_inverse_
coarse_solver`` instead of the dense ``GaussSeidelSmoother``/
``pseudo_inverse_coarse_solver``.

No hierarchy-construction formula lives here, only wiring shared by the
sparse presets that need it.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from torchalg.multigrid import (
    DEFAULT_TRIAL_SWEEPS,
    CycleExport,
    TrialSweeps,
    VCycle,
    export_registered,
    keep_torch_cycle,
)
from torchalg.multigrid.coarse_solve import CoarseSolverFactory
from torchalg.multigrid.protocols import MultigridSmoother

from .coarse_solve import dense_pseudo_inverse_coarse_solver
from .smoothers import GaussSeidelMemo
from .transfer import SparseTransferOperator


def gs_setup_cycle(stage: GaussSeidelMemo, sweeps: TrialSweeps = DEFAULT_TRIAL_SWEEPS) -> VCycle:
    """GS V(``sweeps``) cycle used only inside sparse hierarchy setup, bound to one stage.

    PyAMG's adaptive candidate construction requires the algorithm-specific
    GS relaxation. The cycle's smoother is the setup stage's own
    ``GaussSeidelMemo``, so preparing the many sub-hierarchies a stage cycles
    through builds each level matrix's level schedules once; a cycle built from
    a fresh stage per setup run therefore never shares prepared state across
    runs. Public solve-time cycles are built separately (``prebuilt_cycle``) so
    changing their smoother cannot perturb setup, and this one keeps the torch cycle
    (``keep_torch_cycle``) so setup stays bitwise what it was. ``dense_pseudo_inverse_coarse_solver``
    because the coarsest-level matrix here is still sparse CSR until that one
    deliberate densification.

    Cost:
        Setup:
            constructing the cycle object, ``W = 0``, ``Q = 0``, ``D = 1``, ``L = 0``, ``S = 0``
            (the hierarchy and its smoothers are prepared later, by the engine).

            Complexity: O(1) time and memory.

            Roofline: no data is touched (W = 0, Q = 0); not a flop roofline.

            Work-depth: W/D = 0, trivial.
        Apply, per call with ``k`` columns:
            one V(``a``, ``b``) cycle (``a = sweeps.pre``, ``b = sweeps.post``, Gauss-Seidel sweeps) over ``L_l`` levels (``z_l``,
            ``n_l`` the nnz and order of level ``l``, ``p_l`` the nnz of its prolongator, ``C_op = Σ
            z_l / z_0``, ``C_g = Σ n_l / n_0``, ``c`` the coarse order): per level ``a`` pre and
            ``b`` post sweeps, one residual, one restriction, one prolongation and a correction,
            then the coarse solve. ``W = k {Σ_l [(a + b) W_sweep,l + 2z_l + 4p_l + n_l] + 2c^2}``,
            about ``(a + b) C_op + 2 sum_l nnz(P_l) / z_0`` WU plus the transfers (``1 WU = 2 z_0
            k``, one fine SpMV), ``Q = Σ_l [(a + b) Q_sweep,l + 2 (z_l + p_l)(V + w)] + V c^2`` (the
            sum of the kernels' bytes, one matrix read per use), ``D = Σ_l [(a + b) D_sweep,l +
            O(log m)] + 2c`` (levels in sequence), ``L = Σ_l [(a + b) L_sweep,l + 6] + 1``
            (``L_sweep,l`` the smoother's launches, 6 for the residual and transfers; unverified)
            and ``S = 0`` (in the apply).

            Complexity: O(C_op z_0 k) time, O(C_g n_0 k) memory (workspace).

            Roofline: W/Q = ΣW / ΣQ over the cycle's kernels, about 0.15 flops per
            byte (memory-bound).

            Work-depth: W/D = W / D, level-limited for Gauss-Seidel sweeps and large
            for Jacobi; the levels are sequential.

    Args:
        stage (GaussSeidelMemo): The stage's Gauss-Seidel memo.
        sweeps (TrialSweeps): Pre- and post-smoothing sweeps; V(1, 1) by default.

    Returns:
        VCycle: GS V(``sweeps.pre``, ``sweeps.post``) with a densifying pseudo-inverse coarse solve.
    """
    return VCycle(
        stage,
        n_pre=sweeps.pre,
        n_post=sweeps.post,
        coarse_solver_factory=dense_pseudo_inverse_coarse_solver,
        export=keep_torch_cycle,
    )


def prebuilt_cycle(
    smoother: MultigridSmoother,
    n_pre: int = 1,
    n_post: int = 1,
    coarse_solver_factory: CoarseSolverFactory = dense_pseudo_inverse_coarse_solver,
    export: CycleExport = export_registered,
) -> VCycle:
    """Build the solve-time cycle for a sparse prebuilt-hierarchy preset, V(1,1) by default.

    Sparse-CSR sibling of the dense ``_presets.prebuilt_cycle`` - same
    default and rationale, ``dense_pseudo_inverse_coarse_solver`` coarse solver. Like every
    ``VCycle`` it exports through the device registry (``multigrid.cycle.export_registered``):
    on the CPU a Gauss-Seidel smoothed float64 hierarchy runs as one extension call.

    Cost:
        Setup:
            constructing the cycle object, ``W = 0``, ``Q = 0``, ``D = 1``, ``L = 0``, ``S = 0``
            (the engine prepares the levels and, through ``export``, compiles the cycle later).

            Complexity: O(1) time and memory.

            Roofline: no data is touched (W = 0, Q = 0); not a flop roofline.

            Work-depth: W/D = 0, trivial.
        Apply, per call with ``k`` columns:
            one V(``a``, ``b``) cycle over ``L_l`` levels (``z_l``, ``n_l`` the nnz and order of
            level ``l``, ``p_l`` the nnz of its prolongator, ``C_op = Σ z_l / z_0``, ``C_g = Σ n_l /
            n_0``, ``c`` the coarse order): per level ``a`` pre and ``b`` post sweeps, one residual,
            one restriction, one prolongation and a correction, then the coarse solve. ``W = k {Σ_l
            [(a + b) W_sweep,l + 2z_l + 4p_l + n_l] + 2c^2}``, about ``(a + b) C_op + 2 sum_l
            nnz(P_l) / z_0`` WU plus the transfers (``1 WU = 2 z_0 k``, one fine SpMV), ``Q = Σ_l
            [(a + b) Q_sweep,l + 2 (z_l + p_l)(V + w)] + V c^2`` (the sum of the kernels' bytes, one
            matrix read per use), ``D = Σ_l [(a + b) D_sweep,l + O(log m)] + 2c`` (levels in
            sequence), ``L = Σ_l [(a + b) L_sweep,l + 6] + 1`` (``L_sweep,l`` the smoother's
            launches, 6 for the residual and transfers; unverified) and ``S = 0`` (in the apply).

            Complexity: O(C_op z_0 k) time, O(C_g n_0 k) memory (workspace).

            Roofline: W/Q = ΣW / ΣQ over the cycle's kernels, about 0.15 flops per
            byte (memory-bound).

            Work-depth: W/D = W / D, level-limited for Gauss-Seidel sweeps and large
            for Jacobi; the levels are sequential.

    Args:
        smoother (MultigridSmoother): Solve-time smoothing strategy.
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        coarse_solver_factory (CoarseSolverFactory): Coarsest-level solve.
        export (CycleExport): Decides the cycle's form at ``prepare``; ``keep_torch_cycle``
            for a setup-time cycle.

    Returns:
        VCycle: Symmetric-step cycle with a densifying pseudo-inverse
            coarse solve.
    """
    return VCycle(
        smoother,
        n_pre=n_pre,
        n_post=n_post,
        coarse_solver_factory=coarse_solver_factory,
        export=export,
    )


def seeded_draw(seed: int) -> Callable[[int], torch.Tensor]:
    """Stateful uniform ``[0, 1)`` source seeded for reproducibility.

    Trivial duplicate of the dense ``_presets.seeded_draw`` - same precedent
    as this package's other small, entangled boilerplate duplication (see
    ``bootstrap.py``'s module docstring) rather than a cross-tree import for
    one function this small.

    Args:
        seed (int): Generator seed.

    Returns:
        Callable[[int], torch.Tensor]: ``n -> float64`` tensor of length ``n``.
    """
    generator = torch.Generator().manual_seed(seed)
    return lambda n: torch.rand(n, generator=generator, dtype=torch.float64)


class PrebuiltCoarsening:
    """Placeholder ``CoarseningStrategy``: the levels are prebuilt, never built by the engine.

    Sparse-CSR sibling of the dense ``_presets.PrebuiltCoarsening`` - same
    refusal behavior, own copy per this tree's "no dense import" rule.

    Args:
        algorithm (str): Name of the setup algorithm that owns the prebuilt
            levels; appears in the error message.
    """

    def __init__(self, algorithm: str) -> None:
        """Store the algorithm name used in the refusal message.

        Args:
            algorithm (str): Name of the setup algorithm that owns the
                prebuilt levels.
        """
        self._algorithm = algorithm

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, SparseTransferOperator]:
        """Always raises: the hierarchy is prebuilt by the preset's setup algorithm.

        Cost:
            ``W = 0``, ``Q = 0``, ``D = 1``, ``L = 0``, ``S = 0`` (raises before
            touching ``A``).

            Complexity: O(1) time and memory.

            Roofline: no data is touched (W = 0, Q = 0); not a flop roofline.

            Work-depth: W/D = 0, trivial.

        Args:
            A (torch.Tensor): Unused.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError(
            f"{self._algorithm} levels are prebuilt; the engine must not rebuild them"
        )
