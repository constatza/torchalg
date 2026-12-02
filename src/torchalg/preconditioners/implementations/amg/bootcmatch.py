"""BootCMatch preconditioner, dense sibling.

Wires ``torchalg.multigrid.bootcmatch_setup.BootCMatchSetup`` (Component E,
the TOMS Section 5 outer bootstrap loop) with this tree's own
``BootCMatchCoarsening`` (dense, ``bootcmatch_coarsening.py``) to build a
composite of independent multigrid hierarchies in ``setup()``, then applies
their multiplicative composition as a fixed linear preconditioner -
``z = B_0(r) + B_1(r - A z_0) + ...``, like multiplicative Schwarz.

Deliberately does **not** subclass ``torchalg.multigrid.AMGPreconditioner``:
that class hard-assumes exactly one ``(hierarchy, cycle)`` pair (its
``apply`` is literally ``self._cycle.apply(self._hierarchy, residual)``,
singular), while this one owns a tuple of hierarchies.
Instead this class implements ``MatrixSetupPreconditioner`` + ``nn.Module`` directly,
the established pattern for any preconditioner owning precomputed tensor
state (``JacobiPreconditioner``, etc.): the constructor takes configuration only,
``register_buffer`` holds the bound matrix for ``.to(device/dtype)`` propagation,
never ``register_parameter`` since none of this is learnable.

Device/dtype moves: a ``.to()`` call moves the registered ``_matrix`` buffer, and the
``_apply`` override then moves every prepared hierarchy with ``utils.device.moved_to``,
once, so a preconditioner set up on the CPU stays ready after a move without
rebuilding the composite bootstrap loop (it is multiple multigrid setups, not a cheap
recompute).
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch
from torch import nn

from torchalg.multigrid import PreparedHierarchy, VCycle
from torchalg.multigrid.bootcmatch_setup import BootCMatchSetup
from torchalg.preconditioners.base import (
    MatrixSetupPreconditioner,
    PreconditionerContext,
)
from torchalg.utils.device import moved_to

from ._presets import prebuilt_cycle, seeded_draw
from .bootcmatch_coarsening import BootCMatchCoarsening
from .smoothers import resolve_jacobi_default

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Self

    from .protocols import MultigridSmoother

__all__ = ["BootCMatchPreconditioner"]


class BootCMatchPreconditioner(MatrixSetupPreconditioner, nn.Module):
    """BootCMatch preconditioner (TOMS Sections 4-5), dense.

    Runs ``BootCMatchSetup.run`` in ``setup()`` to build a composite of
    independent multigrid hierarchies, then applies their multiplicative
    composition as the preconditioner. A fixed linear composite of fixed
    linear cycles, so plain PCG is valid (same reasoning as
    ``BootstrapAMGPreconditioner``).

    Cost:
        Dense ``(n, n)`` matrix, ``h`` the hierarchies built
        (``1 <= h <= max_hierarchies``, data dependent), dense level dimensions
        ``n_l`` and coarsest ``c`` per hierarchy, ``nu = n_pre + n_post``, weighted
        Jacobi by default. One cycle of one hierarchy costs
        ``W_cyc = sum_l [2 nu n_l^2 + 4n_l n_{l+1} + 3 nu n_l] + 2c^2``,
        ``D_cyc = sum_l (nu + 3)(ceil(log2 n_l) + 4) + ceil(log2 c) + 1`` and
        ``L_cyc = sum_l (4 nu + 2) + 1`` (the V-cycle of ``vcycle_amg``'s cost, with
        the pseudo-inverse coarse solve). One hierarchy build costs ``W_build`` =
        ``sum_l`` of ``BootCMatchCoarsening.build_transfer`` plus a Jacobi ``prepare``
        per level (an unshared ``rho(D^-1 A_l)`` estimate ``W_rho,l``) plus the coarse
        inverse (``~ c^3`` on the SPD path, ``~ 24c^3`` through ``pinv``).
        Setup, ``BootCMatchSetup.run``: ``h`` builds and ``h`` power-iteration rounds;
        round ``j`` runs ``k_max`` sweeps of ``j`` cycles, each with a matvec on ``A``,
        and two ``A``-norms: ``W = h W_build + k_max h(h + 1) / 2 (W_cyc + 2n^2 + n)
        + 4hn^2``, ``D = h D_build + k_max h(h + 1) / 2 (D_cyc + ceil(log2 n) + 2)``,
        ``L = h L_build + k_max h(h + 1) / 2 (L_cyc + 3) + O(h)`` and
        ``S = h S_build + h`` (one ``rho`` comparison read per round). The power
        iteration, quadratic in ``h``, dominates once ``h`` exceeds 2.
        Apply, the multiplicative composite: per hierarchy one matvec on ``A``, a
        subtraction, one cycle and an addition: ``W = h(W_cyc + 2n^2 + 2n)``,
        ``Q`` about ``h V(n^2 + Q_cyc / V)``, ``D = h(D_cyc + ceil(log2 n) + 3)``,
        ``L = 1 + h(L_cyc + 3)`` and ``S = 0``.
        Roofline: apply is memory-bound (dense matvecs).
        Work-depth: the ``h`` cycles are sequential (each corrects the previous
        residual), so ``D`` grows linearly with ``h``.

    Args:
        seed (int): Seed of the default random-vector source.
        draw (Callable[[int], torch.Tensor] | None): Explicit uniform
            ``[0, 1)`` source overriding ``seed``.
        max_levels (int): Maximum number of levels per hierarchy.
        max_coarse (int | None): Stop coarsening at this many coarse nodes;
            ``None`` takes TOMS Section 7's ``40 n^(1/3)``
            (``bootcmatch_setup.toms_max_coarse``).
        matching_sweeps (int): Pairwise matchings composed into one level; the
            default 2 builds the double pairwise aggregates of TOMS Section 7 (a
            coarsening ratio up to 4).
        k_max (int): Power-iteration sweeps per outer-loop round.
        rho_desired (float): Target asymptotic convergence rate.
        max_hierarchies (int): Hard cap on the number of hierarchies in the
            composite.
        smoother (MultigridSmoother | None): Explicit solve-time smoother;
            ``None`` selects weighted Jacobi.
        smoother_omega (float | None): Damping for the default
            weighted-Jacobi solve smoother; ``None`` selects
            ``1 / rho(D^-1 A)`` per level.
        n_pre (int): Solve-time pre-smoothing sweeps.
        n_post (int): Solve-time post-smoothing sweeps.

    References:
        - D'Ambra, Filippone, Vassilevski (2018). BootCMatch: a Software
          Package for Bootstrap AMG Based on Graph Weighted Matching.
          ACM TOMS 44(4). Sections 4-5.
    """

    def __init__(
        self,
        seed: int = 0,
        draw: Callable[[int], torch.Tensor] | None = None,
        max_levels: int = 10,
        max_coarse: int | None = None,
        matching_sweeps: int = 2,
        k_max: int = 10,
        rho_desired: float = 0.8,
        max_hierarchies: int = 5,
        smoother: MultigridSmoother | None = None,
        smoother_omega: float | None = None,
        n_pre: int = 1,
        n_post: int = 1,
    ) -> None:
        """Store setup hyperparameters; ``setup()`` runs the BootCMatch bootstrap loop.

        Args:
            seed (int): Seed of the default random-vector source.
            draw (Callable[[int], torch.Tensor] | None): Explicit uniform
                ``[0, 1)`` source overriding ``seed``.
            max_levels (int): Maximum number of levels per hierarchy.
            max_coarse (int | None): Stop coarsening at this many coarse nodes,
                or ``None`` for ``40 n^(1/3)``.
            matching_sweeps (int): Pairwise matchings composed into one level.
            k_max (int): Power-iteration sweeps per outer-loop round.
            rho_desired (float): Target asymptotic convergence rate.
            max_hierarchies (int): Hard cap on the number of hierarchies in
                the composite.
            smoother (MultigridSmoother | None): Explicit solve-time
                smoother, or ``None`` for weighted Jacobi.
            smoother_omega (float | None): Damping for the default
                weighted-Jacobi solve smoother.
            n_pre (int): Solve-time pre-smoothing sweeps.
            n_post (int): Solve-time post-smoothing sweeps.
        """
        nn.Module.__init__(self)
        self._cycle: VCycle = prebuilt_cycle(
            resolve_jacobi_default(smoother, smoother_omega), n_pre=n_pre, n_post=n_post
        )
        self.placement = self._cycle.placement
        self._bootcmatch_setup = BootCMatchSetup(
            coarsening_factory=partial(BootCMatchCoarsening, matching_sweeps=matching_sweeps),
            cycle=self._cycle,
            draw=draw if draw is not None else seeded_draw(seed),
            max_levels=max_levels,
            max_coarse=max_coarse,
            k_max=k_max,
            rho_desired=rho_desired,
            max_hierarchies=max_hierarchies,
        )
        self._hierarchies: tuple[PreparedHierarchy, ...] = ()
        self._matrix: torch.Tensor
        self.register_buffer("_matrix", None)

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Run the BootCMatch bootstrap loop and store its composite hierarchies.

        Args:
            matrix (torch.Tensor): SPD system matrix A (n x n).
            context (PreconditionerContext | None): Ignored.

        Returns:
            Self: This preconditioner, now ready for ``apply()``.
        """
        self._hierarchies = self._bootcmatch_setup.run(matrix)
        self._matrix = matrix
        return self

    @property
    def is_ready(self) -> bool:
        """Whether ``setup()`` has bound a matrix and built its hierarchies.

        Returns:
            bool: ``True`` once the ``_matrix`` buffer is set.
        """
        return self._matrix is not None

    def _apply(self, fn: Callable, recurse: bool = True) -> Self:
        """Re-bind the prepared hierarchies when the matrix buffer changes device/dtype.

        ``nn.Module.to()`` moves the ``_matrix`` buffer but not the hierarchies built from
        it, so a real move moves every prepared hierarchy (level matrices, transfers,
        smoothers, coarse factorization) with ``utils.device.moved_to``, once, here.

        Args:
            fn (Callable): Conversion applied to each parameter/buffer.
            recurse (bool): Whether to recurse into submodules.

        Returns:
            Self: This module.
        """
        before = None if self._matrix is None else (self._matrix.device, self._matrix.dtype)
        result = super()._apply(fn, recurse=recurse)
        if before is not None and (self._matrix.device, self._matrix.dtype) != before:
            self._hierarchies = moved_to(self._hierarchies, self._matrix.device, self._matrix.dtype)
        return result

    @property
    def hierarchies(self) -> tuple[PreparedHierarchy, ...]:
        """The composite's hierarchies, in application order.

        Returns:
            tuple[PreparedHierarchy, ...]: ``B_0, B_1, ..., B_{r-1}``.
        """
        return self._hierarchies

    @property
    def requires_flexible_cg(self) -> bool:
        """Whether Flexible CG is required.

        Returns:
            bool: ``False`` - a fixed linear composite of fixed linear
                cycles, same as ``BootstrapAMGPreconditioner``.
        """
        return False

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Apply the multiplicative composite correction.

        Args:
            residual (torch.Tensor): Current residual vector r_k.
            context (PreconditionerContext | None): Ignored (the composite
                is stateless w.r.t. solver iteration).

        Returns:
            torch.Tensor: Approximate solution to ``A z = r`` from sweeping
            every hierarchy's cycle once, multiplicative-Schwarz style.
        """
        x = torch.zeros_like(residual)
        for hierarchy in self._hierarchies:
            x = x + self._cycle.apply(hierarchy, residual - self._matrix @ x)
        return x

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: e.g. ``"BootCMatch(n_hierarchies=2)"``.
        """
        return f"BootCMatch(n_hierarchies={len(self._hierarchies)})"
