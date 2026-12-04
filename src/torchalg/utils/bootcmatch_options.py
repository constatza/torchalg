"""BootCMatch variant choices shared by the dense and sparse trees.

Each enum names one point where this package's BootCMatch and the method of D'Ambra,
Filippone and Vassilevski (ACM TOMS 44(4), 2018) differ, so both variants stay
selectable and are measured against each other. Format-agnostic: the dense and sparse
``BootCMatchCoarsening`` classes, the shared setup loop and both preconditioners read
the same values.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from enum import Enum, auto

import torch

__all__ = [
    "SLOW_COARSENING_FACTOR",
    "SLOW_COARSENING_RATIO",
    "TOMS2018_KRYLOV",
    "TOMS_MAX_LEVELS",
    "UNBOUNDED",
    "CoarseBound",
    "CoarseSizeRule",
    "CompositeOrder",
    "KrylovSettings",
    "MatchingWeights",
    "SolveCycle",
    "matching_weight_values",
]


class MatchingWeights(Enum):
    """How the eq. (10) edge weights ``a_hat_ij`` enter the matching.

    Attributes:
        RAW: The weights as computed; the matching favours a large sum of ``a_hat_ij``.
        LOG_PRODUCT: ``log |a_hat_ij|``, TOMS Section 4.1's transform (eq. 6), so the
            matching favours a large product. The reference code
            (``bcm_CSRMatrixAhat``, Preis matching) takes
            ``log(|a_hat_ij| / (0.999 min |a_hat|))``; the global shift changes no
            comparison, so it is left out. The locally dominant matching compares the
            weights of one vertex only, so any strictly increasing transform of positive
            weights returns the same matching: on an SPD matrix ``|a_ij| <
            sqrt(a_ii a_jj)`` puts every ``a_hat_ij`` in ``(0, 2)``, and the two
            variants differ only where rounding merges two logarithms.
    """

    RAW = auto()
    LOG_PRODUCT = auto()


def matching_weight_values(values: torch.Tensor, weights: MatchingWeights) -> torch.Tensor:
    """Apply ``weights``' transform to edge-weight values, keeping ``-inf`` non-edges.

    Args:
        values (torch.Tensor): Edge weights ``a_hat_ij``; ``-inf`` marks a non-edge (the
            dense tree's sentinel), any shape.
        weights (MatchingWeights): The transform.

    Returns:
        torch.Tensor: Transformed values, same shape; ``-inf`` entries stay ``-inf``.
    """
    match weights:
        case MatchingWeights.RAW:
            return values
        case MatchingWeights.LOG_PRODUCT:
            return torch.where(values == float("-inf"), values, torch.log(values.abs()))


SLOW_COARSENING_RATIO = 1.2
"""A pairwise sweep that divides the size by at most this counts as slow coarsening."""

SLOW_COARSENING_FACTOR = 10
"""The coarse bound's multiplier after slow coarsening: TOMS Section 7 raises
``maxcoarseset`` from 40 to 400. The reference code multiplies by 100 instead
(``ftcoarse`` in ``bcm_CSRMatchingAgg``); the paper's number is the documented one."""


class CoarseSizeRule(Enum):
    """When a BootCMatch hierarchy stops coarsening.

    Attributes:
        FIXED: Coarsen while the level is above the bound; every level runs all its
            matching sweeps.
        SLOW_COARSENING: TOMS Section 7: a level's sweeps stop once the size is within
            the bound, and a sweep that coarsens by ``SLOW_COARSENING_RATIO`` or less
            multiplies the bound by ``SLOW_COARSENING_FACTOR`` for the rest of the
            hierarchy.
    """

    FIXED = auto()
    SLOW_COARSENING = auto()


@dataclass(frozen=True, slots=True)
class CoarseBound:
    """Coarse-size bound of one hierarchy under build.

    Immutable: ``sweep_done`` returns the bound the next sweep sees, and the coarsening
    that reports its sweeps holds the current one.

    Attributes:
        max_coarse (int): The base bound, ``40 n^(1/3)`` by default.
        rule (CoarseSizeRule): How the bound evolves.
        factor (int): Current multiplier of ``max_coarse``; starts at 1.
    """

    max_coarse: int
    rule: CoarseSizeRule
    factor: int = 1

    @property
    def limit(self) -> int:
        """Current bound: the hierarchy coarsens while a level is larger.

        Returns:
            int: ``factor * max_coarse``.
        """
        return self.factor * self.max_coarse

    def sweep_done(self, n_fine: int, n_coarse: int) -> tuple[CoarseBound, bool]:
        """Record one pairwise sweep from ``n_fine`` to ``n_coarse`` rows.

        Args:
            n_fine (int): Rows before the sweep.
            n_coarse (int): Rows after the sweep.

        Returns:
            tuple[CoarseBound, bool]: The bound after the sweep, and whether the level
                stops its remaining sweeps.
        """
        match self.rule:
            case CoarseSizeRule.FIXED:
                return self, False
            case CoarseSizeRule.SLOW_COARSENING:
                slowed = (
                    replace(self, factor=SLOW_COARSENING_FACTOR)
                    if n_fine <= SLOW_COARSENING_RATIO * n_coarse
                    else self
                )
                return slowed, n_coarse <= slowed.limit


UNBOUNDED = CoarseBound(max_coarse=sys.maxsize, rule=CoarseSizeRule.FIXED)
"""The bound of a coarsening built without one: never stops a level's sweeps."""


class SolveCycle(Enum):
    """Cycle a BootCMatch hierarchy applies at solve time.

    Attributes:
        V_CYCLE: Linear V(n_pre, n_post) cycle; plain PCG.
        K_CYCLE: Notay's K-cycle (TOMS Section 7, Notay 2010 Algorithm 3.2): two inner
            flexible-CG steps per intermediate level. Nonlinear, so flexible CG.
    """

    V_CYCLE = auto()
    K_CYCLE = auto()


@dataclass(frozen=True, slots=True)
class KrylovSettings:
    """Outer Krylov settings of a published experiment.

    Attributes:
        fcg_window (int): Flexible-CG orthogonalization window (``m_max``).
        rtol (float): Relative residual tolerance ``||r|| / ||r_0||``.
        maxiter (int): Iteration cap.
    """

    fcg_window: int
    rtol: float
    maxiter: int


TOMS_MAX_LEVELS = 40
"""TOMS Section 7's level cap per hierarchy."""

TOMS2018_KRYLOV = KrylovSettings(fcg_window=1, rtol=1e-6, maxiter=1000)
"""TOMS Section 7: FCG(1) (Notay 2000), ``||r||_2 / ||r_0||_2 <= 1e-6``, at most 1000."""


class CompositeOrder(Enum):
    """Order in which a composite applies its ``r`` hierarchies ``B_0 .. B_{r-1}``.

    Attributes:
        MULTIPLICATIVE: ``B_0, ..., B_{r-1}``, one pass.
        SYMMETRIZED: ``B_0, ..., B_{r-1}, ..., B_0`` (TOMS Section 7.3, reference
            ``solver_type = 1``): symmetric when every cycle is, at ``r - 1`` extra cycles.
            Equal to ``MULTIPLICATIVE`` for one hierarchy.
    """

    MULTIPLICATIVE = auto()
    SYMMETRIZED = auto()
