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
Jacobi default, ``dense_lu_coarse_solver`` coarse solver) in place of
the dense tree's equivalents.

On the native contract the composite compiles once every hierarchy has (``cycle_form``
``Compiled(NativeCycle)`` over the composite handle, ``_native_cycle.compile_native_composite``): one extension
call sweeps the cycles in ``composite_order``, so PCG and the batched loop apply it
natively. One hierarchy that is ``Refused`` (a user smoother with no native form)
refuses the whole composite, never a half-native one; off the contract the torch
composite runs.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, assert_never

import torch
from torch import nn

from torchalg.multigrid import KCycle, PreparedHierarchy, keep_torch_cycle
from torchalg.multigrid.bootcmatch_setup import BootCMatchSetup
from torchalg.multigrid.cycle import compiled_for, cycle_export
from torchalg.multigrid.hierarchy import (
    Compiled,
    CycleForm,
    DecidedForm,
    Refused,
    TorchCycle,
    Undecided,
)
from torchalg.multigrid.protocols import CompilesCycle
from torchalg.preconditioners.base import (
    MatrixSetupPreconditioner,
    PreconditionerContext,
    PreconditionerNotReadyError,
)
from torchalg.utils import native
from torchalg.utils.bootcmatch_options import (
    TOMS_MAX_LEVELS,
    CoarseSizeRule,
    CompositeOrder,
    MatchingWeights,
    SolveCycle,
)
from torchalg.utils.device import moved_to
from torchalg.utils.grad_mode import reject_autograd_outside_inference

from ._native_cycle import compile_native_composite
from ._presets import prebuilt_cycle, seeded_draw
from .bootcmatch_coarsening import BootCMatchCoarsening
from .coarse_solve import dense_lu_coarse_solver
from .smoothers import ForwardBackwardGaussSeidelSmoother, resolve_jacobi_default

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Self

    from torchalg.multigrid.coarse_solve import CoarseSolverFactory
    from torchalg.multigrid.protocols import CompiledCycle, MultigridCycle, MultigridSmoother

__all__ = ["BootCMatchPreconditioner", "toms2018_preconditioner"]


class BootCMatchPreconditioner(MatrixSetupPreconditioner, nn.Module):
    """BootCMatch preconditioner (TOMS Sections 4-5), sparse-CSR sibling.

    Runs ``BootCMatchSetup.run`` in ``setup()`` to build a composite of
    independent multigrid hierarchies.

    Cost:
        ``r`` composite hierarchies, ``z = nnz(A)``, ``m`` the largest row count, ``k``
        right-hand-side columns; per hierarchy ``j`` its levels ``l`` with ``z_l``,
        ``n_l`` and prolongator entries ``p_l``, coarsest dimension ``c_j``.
        Setup is ``BootCMatchSetup.run`` (its Cost: ``r`` hierarchy builds and
        preparations, ``R`` power-iteration rounds of ``C`` cycles in all, ``S`` one
        rate read per round plus the coarsening reads), with the sparse
        ``BootCMatchCoarsening.build_transfer`` per level and the solve-time cycle's
        preparation (Jacobi: one diagonal and one Arnoldi estimate per level; the
        coarsest level's LU factorization):
        ``W = sum_j (W_bt,j + W_prep,j) + C (2z + n + W_cyc)``,
        ``D = sum_j (D_bt,j + D_prep,j) + C (D_cyc + ceil(log2 m) + 2)``,
        ``L = sum_j (L_bt,j + L_prep,j) + C (L_cyc + 2) + 12 R`` and
        ``S = sum_j (S_bt,j + S_prep,j) + R``, with ``R = r``, or ``R = r - 1`` once
        ``r = max_hierarchies`` (a full composite skips its rate round),
        ``C = k_max R(R + 1) / 2`` and ``bt`` summed over the levels of hierarchy ``j``.
        Apply: one sweep over the ``s`` cycles of ``composite_order`` (``s = 2r - 1``
        symmetrized, the default; ``s = r`` multiplicative), each a product ``A x``, a
        subtraction, one cycle and a correction (the first product is on the zero
        iterate). With the default Jacobi V(1,1) and LU coarse solve,
        ``W_cyc,j = sum_l (4z_l + 6n_l + 4p_l)k + 2c_j^2 k``, so
        ``W = s(2z + 2n)k + sum W_cyc,j`` over the ``s`` cycles,
        ``D = sum [D_cyc,j + ceil(log2 m) + 3]`` over the ``s`` cycles (applied in
        sequence; the LU coarse solve puts ``2c_j`` in ``D_cyc,j``),
        ``L = 1 + sum (3 + L_cyc,j)`` with ``L_cyc,j = 10 N_j - 9`` (``N_j`` levels)
        and ``S = 0``.
        Roofline and work-depth: as ``AMGPreconditioner`` per hierarchy
        (memory-bound SpMVs); the composite multiplies the depth by ``s``.

    Args:
        seed (int): Seed of the default random-vector source.
        draw (Callable[[int], torch.Tensor] | None): Explicit uniform
            ``[0, 1)`` source overriding ``seed``.
        max_levels (int): Maximum number of levels per hierarchy; the default is TOMS
            Section 7's 40.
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
        matching_weights (MatchingWeights): Transform of the edge weights before
            matching.
        coarse_size_rule (CoarseSizeRule): How each hierarchy's coarse-size bound
            evolves (TOMS Section 7's slow-coarsening rule or a fixed bound).
        coarse_solver (CoarseSolverFactory): Coarsest-level solve; the default
            ``dense_lu_coarse_solver`` is TOMS Section 7's direct solve, ``dense_pseudo_inverse_coarse_solver``
            the robust choice for a singular coarsest level.
        solve_cycle (SolveCycle): V-cycle (linear, PCG) or K-cycle (flexible CG).
        composite_order (CompositeOrder): Order of the composite's hierarchies.

    References:
        - D'Ambra, Filippone, Vassilevski (2018). BootCMatch: a Software
          Package for Bootstrap AMG Based on Graph Weighted Matching.
          ACM TOMS 44(4). Sections 4-5.
    """

    def __init__(
        self,
        seed: int = 0,
        draw: Callable[[int], torch.Tensor] | None = None,
        max_levels: int = TOMS_MAX_LEVELS,
        max_coarse: int | None = None,
        matching_sweeps: int = 2,
        k_max: int = 10,
        rho_desired: float = 0.8,
        max_hierarchies: int = 5,
        smoother: MultigridSmoother | None = None,
        smoother_omega: float | None = None,
        n_pre: int = 1,
        n_post: int = 1,
        matching_weights: MatchingWeights = MatchingWeights.LOG_PRODUCT,
        coarse_size_rule: CoarseSizeRule = CoarseSizeRule.FIXED,
        coarse_solver: CoarseSolverFactory = dense_lu_coarse_solver,
        solve_cycle: SolveCycle = SolveCycle.V_CYCLE,
        composite_order: CompositeOrder = CompositeOrder.SYMMETRIZED,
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
            matching_weights (MatchingWeights): Transform of the edge weights.
            coarse_size_rule (CoarseSizeRule): How the coarse-size bound evolves.
            coarse_solver (CoarseSolverFactory): Coarsest-level solve.
            solve_cycle (SolveCycle): V-cycle or K-cycle.
            composite_order (CompositeOrder): Order of the composite's hierarchies.
        """
        nn.Module.__init__(self)
        self._solve_cycle = solve_cycle
        self._composite_order = composite_order
        self._cycle: MultigridCycle = _build_cycle(
            solve_cycle,
            resolve_jacobi_default(smoother, smoother_omega),
            n_pre,
            n_post,
            coarse_solver,
        )
        self.placement = self._cycle.placement
        # The bootstrap's power iteration applies cycles whose rounding picks the later
        # hierarchies, so it runs the torch cycle and only the solve-time composite is native.
        setup_cycle = _build_setup_cycle(
            solve_cycle,
            resolve_jacobi_default(smoother, smoother_omega),
            n_pre,
            n_post,
            coarse_solver,
        )
        self._bootcmatch_setup = BootCMatchSetup(
            coarsening_factory=partial(
                BootCMatchCoarsening, matching_sweeps=matching_sweeps, weights=matching_weights
            ),
            cycle=setup_cycle,
            draw=draw if draw is not None else seeded_draw(seed),
            max_levels=max_levels,
            max_coarse=max_coarse,
            k_max=k_max,
            rho_desired=rho_desired,
            max_hierarchies=max_hierarchies,
            coarse_size_rule=coarse_size_rule,
        )
        self._hierarchies: tuple[PreparedHierarchy, ...] = ()
        self._form: CycleForm = Undecided()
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
        self._hierarchies = tuple(
            self._cycle.prepare(hierarchy) for hierarchy in self._bootcmatch_setup.run(matrix)
        )
        self._matrix = matrix
        self._form = self._composite_form()
        return self

    def _composite_form(self) -> DecidedForm:
        """The composite's form, decided from its hierarchies' forms.

        ``Refused`` when any hierarchy is (or the cycle exposes no form); ``Compiled`` when
        every hierarchy compiled and the composite over them does; otherwise the first
        hierarchy's ``TorchCycle``.

        Returns:
            DecidedForm: How ``apply`` and the native loops run the composite.
        """
        if not isinstance(self._cycle, CompilesCycle):
            return Refused()
        forms = [self._cycle.form(hierarchy) for hierarchy in self._hierarchies]
        compiled: list[CompiledCycle] = []
        torch_form: TorchCycle | None = None
        for form in forms:
            match form:
                case Refused():
                    return Refused()
                case Compiled(cycle=cycle):
                    compiled.append(cycle)
                case TorchCycle():
                    torch_form = torch_form or form
                case unreachable:
                    assert_never(unreachable)
        if torch_form is not None:
            return torch_form
        order = _application_order(tuple(range(len(forms))), self._composite_order)
        return compile_native_composite(self._matrix, compiled, order)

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
        smoothers, coarse factorization) with ``utils.device.moved_to``, once, here, and the
        cycle decides each one's form again (``cycle.prepare``, levels reused).

        Args:
            fn (Callable): Conversion applied to each parameter/buffer.
            recurse (bool): Whether to recurse into submodules.

        Returns:
            Self: This module.
        """
        before = None if self._matrix is None else (self._matrix.device, self._matrix.dtype)
        result = super()._apply(fn, recurse=recurse)
        if before is not None and (self._matrix.device, self._matrix.dtype) != before:
            moved = moved_to(self._hierarchies, self._matrix.device, self._matrix.dtype)
            self._hierarchies = tuple(self._cycle.prepare(hierarchy) for hierarchy in moved)
            self._form = self._composite_form()
        return result

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore a pickled preconditioner and let its cycle decide each loaded form again.

        A pickle carries no compiled copy (``Compiled.__reduce__`` leaves ``Undecided``);
        ``cycle.prepare`` on the loaded levels compiles it again on the native contract.

        Args:
            state (dict[str, object]): The pickled ``__dict__``.
        """
        super().__setstate__(state)
        self._hierarchies = tuple(self._cycle.prepare(hierarchy) for hierarchy in self._hierarchies)
        self._form = self._composite_form() if self.is_ready else Undecided()

    @property
    def hierarchies(self) -> tuple[PreparedHierarchy, ...]:
        """The composite's hierarchies, in application order.

        Returns:
            tuple[PreparedHierarchy, ...]: ``B_0, B_1, ..., B_{r-1}``.
        """
        return self._hierarchies

    def cycle_form(self) -> DecidedForm:
        """How ``apply`` runs, for a solver loop to apply the compiled composite directly.

        Returns:
            DecidedForm: ``Compiled(NativeCycle)``, ``TorchCycle`` or ``Refused``.

        Raises:
            PreconditionerNotReadyError: If ``setup()`` has not been called.
        """
        match self._form:
            case Undecided():
                raise PreconditionerNotReadyError(
                    f"{type(self).__name__}.setup() must be called before cycle_form()."
                )
            case Compiled() | TorchCycle() | Refused() as form:
                return form

    def native_pcg_preconditioner(self) -> native.PcgExport:
        """The native PCG loop's form of the composite, or why it has none.

        Returns:
            native.PcgExport: The compiled composite's export, else the refusal.

        Raises:
            PreconditionerNotReadyError: If ``setup()`` has not been called.
        """
        return cycle_export(self.cycle_form())

    @property
    def requires_flexible_cg(self) -> bool:
        """Whether Flexible CG is required.

        Returns:
            bool: ``True`` for the K-cycle, which is nonlinear; ``False`` for the
                V-cycle, a fixed linear composite of fixed linear cycles.
        """
        return self._solve_cycle is SolveCycle.K_CYCLE

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Apply the composite correction, hierarchies in ``composite_order``.

        Args:
            residual (torch.Tensor): Current residual vector r_k.
            context (PreconditionerContext | None): Ignored (the composite
                is stateless w.r.t. solver iteration).

        Returns:
            torch.Tensor: Approximate solution to ``A z = r`` from sweeping
            every cycle of the composite order once, multiplicative-Schwarz style.

        Raises:
            NativeLoopUnavailable: ``NO_EXPORT`` when the composite is ``Refused`` and
                ``residual`` is float64 on the CPU.
        """
        reject_autograd_outside_inference(residual)
        compiled = compiled_for(self.cycle_form(), residual)
        if compiled is not None:
            return compiled(residual)
        x = torch.zeros_like(residual)
        for hierarchy in _application_order(self._hierarchies, self._composite_order):
            x = x + self._cycle.apply(hierarchy, residual - self._matrix @ x)
        return x

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: e.g. ``"BootCMatch(n_hierarchies=2)"``.
        """
        return f"BootCMatch(n_hierarchies={len(self._hierarchies)})"


def _build_cycle(
    solve_cycle: SolveCycle,
    smoother: MultigridSmoother,
    n_pre: int,
    n_post: int,
    coarse_solver: CoarseSolverFactory,
) -> MultigridCycle:
    """The solve-time cycle ``solve_cycle`` names, around ``smoother`` and ``coarse_solver``.

    Args:
        solve_cycle (SolveCycle): Cycle kind.
        smoother (MultigridSmoother): Smoother of every non-coarsest level.
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        coarse_solver (CoarseSolverFactory): Coarsest-level solve.

    Returns:
        MultigridCycle: The cycle.
    """
    match solve_cycle:
        case SolveCycle.V_CYCLE:
            return prebuilt_cycle(smoother, n_pre, n_post, coarse_solver_factory=coarse_solver)
        case SolveCycle.K_CYCLE:
            return KCycle(smoother, n_pre, n_post, coarse_solver_factory=coarse_solver)


def _build_setup_cycle(
    solve_cycle: SolveCycle,
    smoother: MultigridSmoother,
    n_pre: int,
    n_post: int,
    coarse_solver: CoarseSolverFactory,
) -> MultigridCycle:
    """The cycle of the same kind as ``_build_cycle``'s that always runs the torch recursion.

    Args:
        solve_cycle (SolveCycle): Cycle kind.
        smoother (MultigridSmoother): Smoother of every non-coarsest level.
        n_pre (int): Pre-smoothing steps.
        n_post (int): Post-smoothing steps.
        coarse_solver (CoarseSolverFactory): Coarsest-level solve.

    Returns:
        MultigridCycle: The cycle, built with ``keep_torch_cycle``.
    """
    match solve_cycle:
        case SolveCycle.V_CYCLE:
            return prebuilt_cycle(
                smoother,
                n_pre,
                n_post,
                coarse_solver_factory=coarse_solver,
                export=keep_torch_cycle,
            )
        case SolveCycle.K_CYCLE:
            return KCycle(
                smoother,
                n_pre,
                n_post,
                coarse_solver_factory=coarse_solver,
                export=keep_torch_cycle,
            )


def _application_order[T](hierarchies: tuple[T, ...], order: CompositeOrder) -> tuple[T, ...]:
    """The hierarchies (or their indices) in the order one composite application visits them.

    Args:
        hierarchies (tuple[T, ...]): ``B_0, ..., B_{r-1}``.
        order (CompositeOrder): Composite order.

    Returns:
        tuple[T, ...]: ``B_0 .. B_{r-1}``, or ``B_0 .. B_{r-1} .. B_0``.
    """
    match order:
        case CompositeOrder.MULTIPLICATIVE:
            return hierarchies
        case CompositeOrder.SYMMETRIZED:
            return hierarchies + hierarchies[-2::-1]


def toms2018_preconditioner(seed: int = 0) -> BootCMatchPreconditioner:
    """BootCMatch as TOMS 2018 Section 7 runs it for Table 5 (single component).

    One hierarchy (no bootstrap, ``nboot = 1``), seeded with the constant vector;
    double pairwise unsmoothed aggregation on log-product matching weights; a coarse
    bound of ``40 n^(1/3)`` raised tenfold after slow coarsening; at most 40 levels;
    an LU coarsest solve (the paper's SuperLU, here dense); a symmetric K-cycle with two
    inner flexible-CG steps and one forward Gauss-Seidel pre- and one backward
    post-smoothing sweep on every level. Solve with flexible CG under
    ``bootcmatch_options.TOMS2018_KRYLOV`` (FCG(1), ``rtol = 1e-6``, 1000 iterations).

    Args:
        seed (int): Seed of the random source (unused by a single component, kept for
            a reproducible preconditioner).

    Returns:
        BootCMatchPreconditioner: The preset, before ``setup``.
    """
    return BootCMatchPreconditioner(
        seed=seed,
        max_levels=TOMS_MAX_LEVELS,
        matching_sweeps=2,
        max_hierarchies=1,
        smoother=ForwardBackwardGaussSeidelSmoother(),
        matching_weights=MatchingWeights.LOG_PRODUCT,
        coarse_size_rule=CoarseSizeRule.SLOW_COARSENING,
        coarse_solver=dense_lu_coarse_solver,
        solve_cycle=SolveCycle.K_CYCLE,
        composite_order=CompositeOrder.MULTIPLICATIVE,
    )
