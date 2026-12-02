"""BootCMatch preconditioner, sparse-CSR sibling.

Sparse-CSR counterpart of
``preconditioners.implementations.amg.bootcmatch.BootCMatchPreconditioner``
(dense; kept unmodified for comparison) - see that module's docstring for
the full design rationale (composite-of-hierarchies construction, why this
does not subclass ``torchalg.multigrid.AMGPreconditioner``, and the
device-move handling). Every change from the dense class follows directly
from storage format, not a different algorithm: this tree's own
``BootCMatchCoarsening`` (sparse CSR, ``bootcmatch_coarsening.py``) and
``_presets.prebuilt_cycle``/``smoothers.resolve_jacobi_default`` (sparse
Jacobi default, ``dense_pseudo_inverse_solve`` coarse solver) in place of
the dense tree's equivalents.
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

    from torchalg.multigrid.protocols import MultigridSmoother

__all__ = ["BootCMatchPreconditioner"]


class BootCMatchPreconditioner(MatrixSetupPreconditioner, nn.Module):
    """BootCMatch preconditioner (TOMS Sections 4-5), sparse-CSR sibling.

    Runs ``BootCMatchSetup.run`` in ``setup()`` to build a composite of
    independent multigrid hierarchies.

    Cost:
        ``r`` composite hierarchies, ``z = nnz(A)``, ``m`` the largest row count, ``k``
        right-hand-side columns; per hierarchy ``j`` its levels ``l`` with ``z_l``,
        ``n_l`` and prolongator entries ``p_l``, coarsest dimension ``c_j``.
        Setup is ``BootCMatchSetup.run`` (its Cost: ``r`` hierarchy builds and
        preparations, ``k_max r(r + 1) / 2`` power-iteration cycles, ``S`` one rate
        read per round plus the coarsening reads), with the sparse
        ``BootCMatchCoarsening.build_transfer`` per level and the solve-time cycle's
        preparation (Jacobi: one diagonal and one Arnoldi estimate per level):
        ``W = sum_j (W_bt,j + W_prep,j) + C (2z + n + W_cyc)``,
        ``D = sum_j (D_bt,j + D_prep,j) + C (D_cyc + ceil(log2 m) + 2)``,
        ``L = sum_j (L_bt,j + L_prep,j) + C (L_cyc + 2) + 12 r`` and
        ``S = sum_j (S_bt,j + S_prep,j) + r``, with ``C = k_max r(r + 1) / 2`` and
        ``bt`` summed over the levels of hierarchy ``j``.
        Apply: one multiplicative sweep over the ``r`` hierarchies, each a product
        ``A x``, a subtraction, one cycle and a correction (the first product is on
        the zero iterate). With the default Jacobi V(1,1),
        ``W_cyc,j = sum_l (4z_l + 6n_l + 4p_l)k + 2c_j^2 k``, so
        ``W = r(2z + 2n)k + sum_j W_cyc,j``,
        ``D = sum_j [D_cyc,j + ceil(log2 m) + 3]`` (the hierarchies are applied in
        sequence), ``L = 1 + sum_j (3 + L_cyc,j)`` with ``L_cyc,j = 10 N_j - 9``
        (``N_j`` levels) and ``S = 0``.
        Roofline and work-depth: as ``AMGPreconditioner`` per hierarchy
        (memory-bound SpMVs); the composite multiplies the depth by ``r``.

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
        rho_desired (float): Target asymptotic convergence rate; see
            ``BootCMatchSetup``'s docstring for the 0.8 default's rationale.
        max_hierarchies (int): Hard cap on the number of hierarchies in the
            composite.
        smoother (MultigridSmoother | None): Explicit solve-time smoother;
            ``None`` selects weighted Jacobi.
        smoother_omega (float | None): Damping for the default
            weighted-Jacobi solve smoother.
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
            matrix (torch.Tensor): SPD sparse CSR system matrix A (n x n).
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
