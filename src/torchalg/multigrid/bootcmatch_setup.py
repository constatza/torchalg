"""BootCMatch's outer bootstrap loop (TOMS Section 5), shared by both trees.

Format-agnostic (see the package docstring): this module only ever calls
``CoarseningStrategy.build_transfer``/``MultigridCycle.apply`` and plain
``matrix @ x`` products - it never reads ``A.is_sparse_csr`` - so one copy
serves the dense ``BootCMatchCoarsening`` and the sparse-CSR
``BootCMatchCoarsening`` sibling identically, the same promotion precedent
as ``bootstrap_setup.py``.

Unlike ``BootstrapSetup`` (``BootstrapAMGPreconditioner``/CR-coarsening's
outer loop, which refines one hierarchy's test vectors in place and
rebuilds it repeatedly), BootCMatch's bootstrap process builds a sequence of
**independent** hierarchies, each seeded from a different smooth vector,
and the actual preconditioner is their multiplicative composition
``B = B_0 o B_1 o B_2 o ...`` (by default symmetrized, ``... o B_1 o B_0``) - see ``D'Ambra, Filippone, Vassilevski,
"BootCMatch: a Software Package for Bootstrap AMG Based on Graph Weighted
Matching"`` (ACM TOMS 44(4), 2018), Section 5. ``run`` below implements that
outer loop; ``_build_hierarchy`` implements TOMS Algorithm 2's inner
per-hierarchy coarsening loop (simpler than ``BootstrapSetup``'s
``_build_levels``: no test-vector relaxation/level-vectors bookkeeping, just
one smooth vector carried level-to-level by the coarsening strategy itself).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch

from torchalg.utils.bootcmatch_options import TOMS_MAX_LEVELS, CoarseBound, CoarseSizeRule
from torchalg.utils.energy import energy_dot

from .depth import CoarseningStop
from .hierarchy import (
    MultigridCoarsestLevel,
    MultigridFineLevel,
    MultigridHierarchy,
    PreparedHierarchy,
)
from .protocols import CoarseningStrategy, MultigridCycle


class BoundedCoarsening(CoarseningStrategy, Protocol):
    """A ``CoarseningStrategy`` that reports its sweeps to a coarse-size bound it exposes.

    ``_build_hierarchy`` reads the bound's current limit after every level: the bound is
    immutable, so the coarsening, which advances it, is where the current one lives.
    """

    @property
    def bound(self) -> CoarseBound:
        """The coarse-size bound after every sweep reported so far."""
        ...


TOMS_MAX_COARSE_FACTOR = 40
"""``maxcoarseset`` of TOMS Section 7: the coarsest size is this multiple of ``n^(1/3)``."""


def toms_max_coarse(n: int) -> int:
    """Coarsest-level size bound ``40 n^(1/3)`` of TOMS Section 7.

    The paper sizes the coarsest grid so that its direct solve costs no more than one
    fine-level product; the reference driver truncates the product to an integer,
    and so does this.

    Args:
        n (int): Finest-level dimension.

    Returns:
        int: ``floor(40 n^(1/3))``, as the reference software computes it.
    """
    return int(TOMS_MAX_COARSE_FACTOR * n ** (1 / 3))


class _CoarseningFactory(Protocol):
    """Builds a fresh, finest-level-seeded ``BootCMatchCoarsening`` (dense or sparse).

    ``bound`` is keyword-only so the coarsening class itself, or a ``partial`` of it,
    is a factory.
    """

    def __call__(self, w: torch.Tensor, *, bound: CoarseBound) -> BoundedCoarsening:
        """Seed a coarsening with ``w``, reporting its sweeps to the hierarchy's ``bound``."""
        ...


def _build_hierarchy(
    matrix: torch.Tensor,
    coarsening: BoundedCoarsening,
    max_levels: int,
) -> MultigridHierarchy:
    """Coarsen ``matrix`` down to ``max_levels``/``bound`` (TOMS Algorithm 2's outer while).

    Mirrors ``bootstrap_setup.BootstrapSetup._build_levels``'s degenerate-
    coarsening guard: a coarsening pass is discarded, and the loop stops
    with ``current`` standing as the final, coarsest level, whenever the
    produced coarse matrix is empty or no smaller than the current level.

    Args:
        matrix (torch.Tensor): Finest-level matrix.
        coarsening (BoundedCoarsening): Coarsening strategy, already seeded with the
            finest-level smooth vector; the hierarchy stops coarsening at its
            ``bound.limit`` coarse nodes, which the coarsening may raise while it builds
            a level.
        max_levels (int): Maximum number of levels, including the finest.

    Returns:
        MultigridHierarchy: Levels from finest to coarsest.
    """
    fine: list[MultigridFineLevel] = []
    current = matrix
    while len(fine) < max_levels - 1 and current.shape[0] > coarsening.bound.limit:
        coarse_matrix, transfer = coarsening.build_transfer(current)
        if coarse_matrix.shape[0] == 0 or coarse_matrix.shape[0] >= current.shape[0]:
            stop = CoarseningStop.STALLED
            break
        fine.append(MultigridFineLevel(matrix=current, transfer=transfer))
        current = coarse_matrix
    else:
        # Read after the loop: the coarsening may have raised its bound while it built.
        within_bound = current.shape[0] <= coarsening.bound.limit
        stop = CoarseningStop.SIZE_LIMIT if within_bound else CoarseningStop.LEVEL_CAP
    return MultigridHierarchy(
        fine=tuple(fine), coarsest=MultigridCoarsestLevel(matrix=current), stop=stop
    )


def _a_norm(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """``||vector||_A = sqrt(vector^T A vector)``, reusing the shared energy primitive.

    Args:
        matrix (torch.Tensor): SPD operator A.
        vector (torch.Tensor): Vector, shape ``(n,)``.

    Returns:
        torch.Tensor: 0-d A-norm.
    """
    return torch.sqrt(energy_dot(vector, vector, matrix).clamp_min(0.0))


@dataclass(frozen=True, slots=True)
class BootCMatchSetup:
    """BootCMatch's outer bootstrap loop (TOMS Section 5).

    Builds a sequence of independent multigrid hierarchies, each seeded
    from a smooth vector obtained by power-iterating the homogeneous system
    through the composite of every hierarchy built so far, stopping once
    the composite's measured asymptotic convergence rate ``rho`` is good
    enough or ``max_hierarchies`` is reached.

    Args:
        coarsening_factory (_CoarseningFactory): Builds a fresh
            ``BootCMatchCoarsening`` (dense or sparse) seeded with a smooth
            vector ``w`` - the caller's own closure captures whatever
            constructor arguments it wants.
        cycle (MultigridCycle): Shared multigrid cycle applied to every
            hierarchy in the composite (one instance, many hierarchies -
            ``MultigridCycle.apply`` takes the hierarchy as a parameter).
        draw (Callable[[int], torch.Tensor]): Uniform ``[0, 1)``
            random-vector source for each power-iteration restart.
        max_levels (int): Maximum number of levels per hierarchy.
        max_coarse (int | None): Stop coarsening at this many coarse nodes;
            ``None`` applies ``toms_max_coarse`` to the finest dimension.
        k_max (int): Power-iteration sweeps per outer-loop round.
        rho_desired (float): Target asymptotic convergence rate; the loop
            stops adding hierarchies once the composite meets it. Default
            0.8 matches the paper's own composite-AMG experiments (Section
            7.3: "a bootstrap AMG when a convergence ratio p = 0.8 is
            prescribed"), looser than this package's prior 0.7 default -
            which was tighter than anything the paper itself used, and
            therefore tended to burn through ``max_hierarchies`` on harder
            problems instead of stopping early.
        max_hierarchies (int): Hard cap on the number of hierarchies in the
            composite, regardless of ``rho_desired``.
        coarse_size_rule (CoarseSizeRule): How each hierarchy's coarse-size bound
            evolves while it is built.

    References:
        - D'Ambra, Filippone, Vassilevski (2018). BootCMatch: a Software
          Package for Bootstrap AMG Based on Graph Weighted Matching.
          ACM TOMS 44(4). Sections 5, 7.3.
    """

    coarsening_factory: _CoarseningFactory
    cycle: MultigridCycle
    draw: Callable[[int], torch.Tensor]
    max_levels: int = TOMS_MAX_LEVELS
    max_coarse: int | None = None
    k_max: int = 10
    rho_desired: float = 0.8
    max_hierarchies: int = 5
    coarse_size_rule: CoarseSizeRule = CoarseSizeRule.FIXED

    def run(
        self, matrix: torch.Tensor, seed_vector: torch.Tensor | None = None
    ) -> tuple[PreparedHierarchy, ...]:
        """Run the BootCMatch bootstrap outer loop.

        Cost:
            ``r`` hierarchies (``r <= max_hierarchies``, data dependent: the loop stops
            once the composite's rate meets ``rho_desired``), ``z = nnz(A)`` (``n^2``
            dense), ``m`` the largest row count, ``V = 8`` bytes. Per hierarchy: one
            ``_build_hierarchy`` (``N_j - 1`` ``BootCMatchCoarsening.build_transfer``
            calls, ``bt``) and one ``cycle.prepare`` (``prep``). Round ``j``
            (``j = 1 .. R``) runs ``k_max`` power-iteration sweeps through all ``j``
            hierarchies built so far, each one product ``A x`` and one ``cycle.apply``
            (``W_cyc``, ``D_cyc``, ``L_cyc``, the cycle's Apply Cost), plus two A-norms
            (``2z + 2n`` each). ``R = r`` rate rounds, or ``R = r - 1`` once
            ``r = max_hierarchies`` (a full composite skips its last round; none for
            ``max_hierarchies = 1``), so ``C = k_max R (R + 1) / 2`` cycles in all.
            ``W = sum_j (W_bt,j + W_prep,j) + C (2z + n + W_cyc) + R (4z + 4n)``,
            ``Q = sum_j (Q_bt,j + Q_prep,j) + C (z (V + w) + Q_cyc)``,
            ``D = sum_j (D_bt,j + D_prep,j) + C (D_cyc + ceil(log2 m) + 2) + O(R log n)``
            (each sweep starts from the previous one's iterate),
            ``L = sum_j (L_bt,j + L_prep,j) + C (L_cyc + 2) + 12 R`` and
            ``S = sum_j (S_bt,j + S_prep,j) + R`` (one read of the measured rate per round,
            for the stopping test). The setup is the sum of ``r`` hierarchy builds, so its
            hierarchy part is ``r`` times one AMG setup; the power iteration adds
            ``C`` cycles, each about ``(a + b) C_op`` WU (``1 WU = 2 z k``).

            Complexity: O(sum_j T_bt,j + C (C_op z)) time, O(r C_op z) memory (all
            hierarchies are stored).

            Roofline: ΣW / ΣQ over the kernels is below 1 flop per byte (memory-bound);
            the matching is integer-bound (W = 0); not a flop roofline.

            Work-depth: the ``C`` cycles are a single dependent chain, so the power
            iteration is as latency-bound as ``C`` preconditioner applies; the coarsening
            itself (matching and Galerkin products) dominates ``W`` only for small ``r``.

        Args:
            matrix (torch.Tensor): SPD system matrix, shape ``(n, n)``
                (dense or sparse CSR).
            seed_vector (torch.Tensor | None): Initial smooth vector
                ``w_0``; ``None`` takes the constant vector, the reference
                software's choice (its drivers call
                ``bcm_VectorSetConstantValues(w, 1.0)``). A random ``w_0`` leaves
                the first hierarchy blind to the near-null space of a Laplacian,
                and the composite then meets ``rho_desired`` without a second one.

        Returns:
            tuple[PreparedHierarchy, ...]: The composite's hierarchies,
            ``B_0, B_1, ..., B_{r-1}``, in application order.
        """
        n = matrix.shape[0]
        w = (
            seed_vector
            if seed_vector is not None
            else torch.ones(n, dtype=matrix.dtype, device=matrix.device)
        )
        max_coarse = self.max_coarse if self.max_coarse is not None else toms_max_coarse(n)
        hierarchies = [self.cycle.prepare(self._hierarchy(matrix, w, max_coarse))]

        # A full composite skips the rate measurement: its only use is to stop adding.
        while len(hierarchies) < self.max_hierarchies:
            rho, x = self._measure_rate(matrix, hierarchies)
            if rho <= self.rho_desired:
                break

            hierarchies.append(self.cycle.prepare(self._hierarchy(matrix, x, max_coarse)))

        return tuple(hierarchies)

    def _measure_rate(
        self, matrix: torch.Tensor, hierarchies: list[PreparedHierarchy]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Power-iterate the homogeneous system through the composite built so far.

        Args:
            matrix (torch.Tensor): SPD system matrix.
            hierarchies (list[PreparedHierarchy]): The composite's hierarchies, in order.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The asymptotic convergence rate ``rho``
                and the smoothed iterate, the next hierarchy's seed.
        """
        n = matrix.shape[0]
        eps = torch.finfo(matrix.dtype).eps
        x = self.draw(n).to(dtype=matrix.dtype, device=matrix.device)
        norm_before = _a_norm(matrix, x)
        for _ in range(self.k_max):
            for hierarchy in hierarchies:
                x = x - self.cycle.apply(hierarchy, matrix @ x)

        norm_now = _a_norm(matrix, x)
        return (norm_now / norm_before.clamp_min(eps)) ** (1.0 / self.k_max), x

    def _hierarchy(
        self, matrix: torch.Tensor, w: torch.Tensor, max_coarse: int
    ) -> MultigridHierarchy:
        """Build one hierarchy seeded with ``w`` under a fresh coarse-size bound.

        Args:
            matrix (torch.Tensor): Finest-level matrix.
            w (torch.Tensor): Smooth vector seeding the coarsening.
            max_coarse (int): Base coarse-size bound.

        Returns:
            MultigridHierarchy: Levels from finest to coarsest.
        """
        bound = CoarseBound(max_coarse=max_coarse, rule=self.coarse_size_rule)
        return _build_hierarchy(matrix, self.coarsening_factory(w, bound=bound), self.max_levels)
