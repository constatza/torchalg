"""Shared building blocks for the prebuilt-hierarchy preconditioner presets.

``adaptive.py`` (alpha-SA) and ``bootstrap.py`` (BAMG) follow the same
preset shape: run a setup algorithm in ``setup()``, then wrap the resulting
fixed hierarchy in an ``AMGPreconditioner`` subclass whose ``setup`` is
overridden to ``_commit`` that hierarchy, so the engine never asks a
``CoarseningStrategy`` for a level.
That shape needs shared seeded randomness, setup-cycle wiring, solve-cycle
wiring, and a placeholder ``CoarseningStrategy`` that refuses to build
anything. They live here once instead of being copied per preset.

No hierarchy-construction formula lives here, only wiring shared by both
presets.

References:
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). Bootstrap
      AMG. SIAM J. Sci. Comput. 33(2), 612-632. Cited as [BAMG11].
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2015). Bootstrap
      algebraic multigrid: status report, open problems, and outlook. Numer.
      Math. Theor. Meth. Appl. 8(1), 112-135. arXiv:1406.1819. Cited as
      [STATUS14]: Table 1 (two-grid results with two pre- and two
      post-smoothing steps).
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from torchalg.multigrid import DEFAULT_TRIAL_SWEEPS, CycleExport, TrialSweeps, export_registered
from torchalg.multigrid.coarse_solve import CoarseSolverFactory, pseudo_inverse_coarse_solver

from .cycle import VCycle
from .protocols import MultigridSmoother
from .smoothers import GaussSeidelSmoother
from .transfer import DenseTransferOperator

GS_SETUP_SMOOTHER = GaussSeidelSmoother()
"""Smoother of ``GS_SETUP_CYCLE``, for setup stages that prepare a replaced level themselves."""


def gs_setup_cycle(sweeps: TrialSweeps) -> VCycle:
    """GS V(``sweeps``) cycle used only inside adaptive/bootstrap hierarchy setup.

    PyAMG's adaptive candidate construction and [BAMG11]'s test-vector
    improvement require the algorithm-specific GS relaxation. Public solve-time
    cycles are built separately so changing their smoother cannot perturb setup.

    Args:
        sweeps (TrialSweeps): Pre- and post-smoothing sweeps.

    Returns:
        VCycle: GS V(``sweeps.pre``, ``sweeps.post``) over ``GS_SETUP_SMOOTHER`` with a
            pseudo-inverse coarse solve.
    """
    return VCycle(
        GS_SETUP_SMOOTHER,
        n_pre=sweeps.pre,
        n_post=sweeps.post,
        coarse_solver_factory=pseudo_inverse_coarse_solver,
    )


GS_SETUP_CYCLE = gs_setup_cycle(DEFAULT_TRIAL_SWEEPS)
"""The V(1,1) setup cycle: bootstrap AMG's, and adaptive SA's at its default sweeps."""


def prebuilt_cycle(
    smoother: MultigridSmoother,
    n_pre: int = 1,
    n_post: int = 1,
    coarse_solver_factory: CoarseSolverFactory = pseudo_inverse_coarse_solver,
    export: CycleExport = export_registered,
) -> VCycle:
    """Build the solve-time cycle for a prebuilt hierarchy preset, V(1,1) by default.

    [STATUS14] treats pre/post sweep counts as experiment-specific rather
    than mandated (its Table 1 reports two-grid methods with two pre- and
    two post-smoothing steps while it varies the test-vector relaxation
    count eta = 2, 4, 6, 8; V(2,2) is a reported configuration, not a
    required setting) - callers may override the historical V(1,1) default.

    Cost:
        ``W = 0``, ``Q = 0``, ``D = 0``, ``L = 0``, ``S = 0``: the cycle only stores its
        configuration; the matrix-dependent work happens in its ``prepare``.

        Complexity: ``O(1)`` time, ``O(1)`` memory.

        Roofline: no work (``W = 0``); not a flop roofline.

        Work-depth: ``W/D = 0``; nothing runs.

    Args:
        smoother (MultigridSmoother): Solve-time smoothing strategy.
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        coarse_solver_factory (CoarseSolverFactory): Coarsest-level solve.
        export (CycleExport): Decides the cycle's form at ``prepare``.

    Returns:
        VCycle: Symmetric-step cycle with a pseudo-inverse coarse solve.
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

    Cost:
        Per draw of length ``n``: ``W = 0``, ``I = O(n)`` (host random numbers),
        ``Q = 8 n`` bytes written, ``D = 1``, ``L = 0`` (a host generator), ``S = 0``.

        Complexity: ``O(n)`` time, ``O(n)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(n)``); not a flop roofline.

        Work-depth: ``W/D = 0``; sequential generator.

    Args:
        seed (int): Generator seed.

    Returns:
        Callable[[int], torch.Tensor]: ``n -> float64`` tensor of length ``n``.
    """
    generator = torch.Generator().manual_seed(seed)
    return lambda n: torch.rand(n, generator=generator, dtype=torch.float64)


class PrebuiltCoarsening:
    """Placeholder ``CoarseningStrategy``: the levels are prebuilt, never built by the engine.

    Presets that override ``setup`` and ``_commit`` their own hierarchy never
    let the engine ask a strategy for a level, so this one always raises rather than silently
    returning something the preset did not compute.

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

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, DenseTransferOperator]:
        """Always raises: the hierarchy is prebuilt by the preset's setup algorithm.

        Cost:
            ``W = 0``, ``Q = 0``, ``D = 0``, ``L = 0``, ``S = 0``: raises before any work.

            Complexity: ``O(1)`` time and memory.

            Roofline: no work (``W = 0``); not a flop roofline.

            Work-depth: ``W/D = 0``; nothing runs.

        Args:
            A (torch.Tensor): Unused.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError(
            f"{self._algorithm} levels are prebuilt; the engine must not rebuild them"
        )
