"""Adaptive smoothed aggregation (alpha-SA), a torch port of PyAMG's ``adaptive_sa_solver``.

Follows PyAMG 5.3.0's ``pyamg/aggregation/adaptive.py`` step by step
(``adaptive_sa_solver``, ``initial_setup_stage`` = Algorithm 3 and
``general_setup_stage`` = Algorithm 4 of Brezina et al. 2005), on dense
tensors. The pieces it composes are ports of the PyAMG kernels they call:
``fit_candidates`` (tentative prolongator), ``symmetric_strength_of_connection``
and ``standard_aggregation`` (node graph), ``jacobi_prolongation_smoother``
(damping ``omega / rho(D^-1 A)`` with an Arnoldi estimate of ``rho``),
symmetric Gauss-Seidel relaxation, and a V(1,1)-cycle with a pseudo-inverse
coarse solve.

Aggregation note: ``standard_aggregation``'s second pass attaches a node to the
first already-aggregated neighbour *in stored order*. PyAMG's order on coarse
levels is whatever the sparse product leaves (often unsorted) and changes its
result; this port uses ascending column order, i.e. PyAMG's result on a
sorted-index copy of the same graph. Both are valid aggregations.

Disconnected matrices: a component can end in no aggregate, as one node or as a few weakly
coupled ones, while others still coarsen. PyAMG relaxes ``A x = 0`` on it to zero, and every
candidate is then zero on the whole component; here such a coarse component keeps its values on
the way down and up, and after every relaxation all components are scaled to the norm of the
largest, so that none underflows (``torchalg.multigrid.candidates.LevelComponents``). On
connected levels neither changes anything, so both give the same candidates as PyAMG.

Coarse levels are block-structured exactly as in PyAMG: a level built from
``k`` candidates has ``k`` dofs per node (one node per aggregate of the level
above), and aggregation/strength act on the node graph.

Not ported (PyAMG options outside the default algorithm): ``improvement_iters``,
``eliminate_local``, ``epsilon``/``pdef`` (only used by a branch PyAMG
disables), non-default *setup* smoothers/strength/aggregation/coarse solvers,
complex and nonsymmetric matrices, and the ``work`` complexity counter. The
public preconditioner's solve-time smoother is independently configurable.

References:
    - Brezina, M., Falgout, R., MacLachlan, S., Manteuffel, T., McCormick,
      S., & Ruge, J. (2005). Adaptive smoothed aggregation (alpha-SA)
      multigrid. SIAM Review, 47(2), 317-346.
    - PyAMG 5.3.0, ``pyamg/aggregation/adaptive.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch

from torchalg.multigrid import (
    DEFAULT_TRIAL_SWEEPS,
    PreparedFineLevel,
    PreparedHierarchy,
    PreparedLevels,
    TorchCycle,
    TrialSweeps,
)
from torchalg.multigrid.candidates import (
    LevelComponents,
    candidates_for,
    checked_candidate_count,
    normalized_candidate,
    require_coarsening,
)
from torchalg.multigrid.depth import (
    DEFAULT_COARSE_LIMIT,
    CoarseningStop,
    CoarseSizeLimit,
    coarsens_further,
    depth_met,
    ends_without_coarse_node,
)
from torchalg.preconditioners.base import PreconditionerContext, PreconditionerNotReadyError
from torchalg.utils.spectral import approximate_spectral_radius
from torchalg.utils.tentative import NoCoarseNodeError, fit_candidates, require_coarse_node

from ._aggregation import standard_aggregation
from ._node_strength import node_strength
from ._presets import (
    GS_SETUP_SMOOTHER,
    PrebuiltCoarsening,
    gs_setup_cycle,
    prebuilt_cycle,
    seeded_draw,
)
from ._prolongation import jacobi_prolongation, make_bridge
from ._relaxation import prepare_symmetric_gauss_seidel
from .amg import AMGPreconditioner
from .hierarchy import MultigridHierarchy, assemble_hierarchy
from .smoothers import GaussSeidelSmoother
from .transfer import DenseTransferOperator

if TYPE_CHECKING:
    from typing import Self

    from .cycle import VCycle
    from .protocols import MultigridSmoother, PreparedSmoother

_SOLVE_TOLERANCE = 1e-20
"""Absolute residual tolerance of the trial cycles (``ml.solve(..., tol=1e-20)``)."""


@dataclass
class _Level:
    """Mutable working level (PyAMG's ``MultilevelSolver.Level``) used during setup."""

    A: torch.Tensor
    B: torch.Tensor
    dofs: int = 1
    strength: torch.Tensor | None = None
    aggregate: torch.Tensor | None = None
    T: torch.Tensor | None = None
    P: torch.Tensor | None = None


@dataclass(frozen=True)
class _Predefined:
    """Aggregation and strength kept from an earlier build (PyAMG's ``'predefined'``)."""

    aggregates: tuple[torch.Tensor, ...]
    strengths: tuple[torch.Tensor, ...]
    stop: CoarseningStop
    """Why the build these were kept from ended; every rebuild from them ends the same way."""


@dataclass(frozen=True)
class _Params:
    """Setup parameters shared by every stage."""

    theta: float
    omega: float
    candidate_iters: int
    depth: CoarseSizeLimit
    final_candidates: int
    draw: Callable[[int], torch.Tensor]
    setup_cycle: VCycle

    def spectral_radius(self, matrix: torch.Tensor) -> torch.Tensor:
        """Arnoldi estimate of ``rho`` drawing from the shared random stream.

        Args:
            matrix (torch.Tensor): Square matrix.

        Returns:
            torch.Tensor: Estimated spectral radius, 0-d.
        """
        return approximate_spectral_radius(matrix, self.draw)

    def random_vector(self, like: torch.Tensor, n: int) -> torch.Tensor:
        """Uniform ``[0, 1)`` vector of length ``n`` with ``like``'s dtype/device.

        Args:
            like (torch.Tensor): Tensor providing dtype and device.
            n (int): Length.

        Returns:
            torch.Tensor: Random vector.
        """
        return self.draw(n).to(dtype=like.dtype, device=like.device)


@dataclass(frozen=True)
class AdaptiveSAResult:
    """Result of the adaptive setup.

    Attributes:
        matrices (tuple[torch.Tensor, ...]): Level matrices ``A_l``, finest first.
        prolongations (tuple[torch.Tensor, ...]): ``P_l`` mapping level ``l+1``
            to level ``l`` (``R = P^T``).
        candidates (torch.Tensor): Fine-level near-null-space candidates,
            shape ``(n, num_candidates)``.
        aggregates (tuple[torch.Tensor, ...]): Node aggregation of each
            coarsened level (``-1`` = isolated node).
        strengths (tuple[torch.Tensor, ...]): Boolean node strength graph of
            each coarsened level.
    """

    matrices: tuple[torch.Tensor, ...]
    prolongations: tuple[torch.Tensor, ...]
    candidates: torch.Tensor
    aggregates: tuple[torch.Tensor, ...]
    strengths: tuple[torch.Tensor, ...]
    stop: CoarseningStop

    @property
    def hierarchy(self) -> MultigridHierarchy:
        """The multigrid hierarchy for the engine's cycles.

        Returns:
            MultigridHierarchy: Levels with dense transfer operators.
        """
        return assemble_hierarchy(
            self.matrices,
            [DenseTransferOperator(prolongation) for prolongation in self.prolongations],
            # Scalar fine level; each coarse level has one dof per candidate per aggregate.
            [
                1 if level == 0 else self.candidates.shape[1]
                for level in range(len(self.prolongations))
            ],
            stop=self.stop,
        )


def _built(value: torch.Tensor | None) -> torch.Tensor:
    """Return a level attribute that must already have been computed.

    Args:
        value (torch.Tensor | None): ``_Level`` attribute set during setup.

    Returns:
        torch.Tensor: ``value``.

    Raises:
        RuntimeError: If the level has not been built yet.
    """
    if value is None:
        raise RuntimeError("level attribute used before it was built")
    return value


def _relax(relaxation: PreparedSmoother, x: torch.Tensor, params: _Params) -> torch.Tensor:
    """``candidate_iters`` symmetric Gauss-Seidel iterations on ``A x = 0``.

    Args:
        relaxation (PreparedSmoother): Gauss-Seidel bound to the level matrix.
        x (torch.Tensor): Vector to relax.
        params (_Params): Setup parameters.

    Returns:
        torch.Tensor: Relaxed vector.
    """
    return relaxation.smooth(torch.zeros_like(x), x, params.candidate_iters)


def _relax_nonzero_rows(matrix: torch.Tensor, x: torch.Tensor, params: _Params) -> torch.Tensor:
    """``_relax`` on the rows where ``x`` is nonzero (PyAMG's ``gauss_seidel_indexed``).

    Args:
        matrix (torch.Tensor): Level matrix.
        x (torch.Tensor): Vector to relax.
        params (_Params): Setup parameters.

    Returns:
        torch.Tensor: Relaxed vector.
    """
    rows = torch.nonzero(x).flatten()
    return _relax(prepare_symmetric_gauss_seidel(matrix, rows=rows), x, params)


def _hierarchy_of(levels: list[_Level], stop: CoarseningStop) -> MultigridHierarchy:
    """Engine hierarchy over working levels.

    Args:
        levels (list[_Level]): Working levels, finest first.
        stop (CoarseningStop): Why the build of ``levels`` ended.

    Returns:
        MultigridHierarchy: Hierarchy sharing the levels' tensors.
    """
    return assemble_hierarchy(
        [level.A for level in levels],
        [DenseTransferOperator(_built(level.P)) for level in levels[:-1]],
        stop=stop,
    )


def _prepared_fine(level: _Level) -> PreparedFineLevel:
    """``level`` bound to the setup cycle's smoother, as the setup cycle's ``prepare`` binds it.

    Args:
        level (_Level): Working level whose ``A`` and ``P`` are final for the next trial solve.

    Returns:
        PreparedFineLevel: The prepared level.
    """
    return PreparedFineLevel(
        level.A, DenseTransferOperator(_built(level.P)), GS_SETUP_SMOOTHER.prepare(level.A)
    )


def _solve(
    hierarchy: PreparedHierarchy, x: torch.Tensor, iterations: int, cycle: VCycle
) -> torch.Tensor:
    """PyAMG's ``solve(b=0, x0=x, tol=1e-20, maxiter=iterations)`` with V-cycles.

    Uses linearity of the cycle: one cycle from ``x`` on ``A x = 0`` is
    ``x - B (A x)`` with ``B`` the zero-initial-guess cycle.

    Args:
        hierarchy (PreparedHierarchy): Trial hierarchy prepared for ``cycle``,
            at least two levels.
        x (torch.Tensor): Initial guess.
        iterations (int): Maximum number of cycles.
        cycle (VCycle): The stage's trial cycle.

    Returns:
        torch.Tensor: Iterate after the cycles.
    """
    matrix = hierarchy.levels.levels[0].matrix
    residual = matrix @ x
    for _ in range(iterations):
        x = x - cycle.apply(hierarchy, residual)
        residual = matrix @ x
        if torch.linalg.norm(residual) < _SOLVE_TOLERANCE:
            break
    return x


def _final_rows(levels: list[_Level], params: _Params) -> int:
    """Rows the coarsest working level has in the finished hierarchy.

    The aggregation is fixed after the first build and every later candidate adds one row
    per aggregate, so a coarse level of ``a`` aggregates ends with ``a * final_candidates``
    rows whatever the candidate count it was built with. The depth rule is asked about that
    size: asked about the current one, a hierarchy accepted with one candidate would end
    with a coarsest solve ``final_candidates`` times larger than the limit.

    Args:
        levels (list[_Level]): Working levels, finest first.
        params (_Params): Setup parameters.

    Returns:
        int: Row count of ``levels[-1]`` once all candidates are present.
    """
    level = levels[-1]
    if len(levels) == 1:
        return level.A.shape[0]
    return level.A.shape[0] // level.dofs * params.final_candidates


def _extend(levels: list[_Level], params: _Params, predefined: _Predefined | None) -> None:
    """Append one coarse level (PyAMG's ``_extend_hierarchy``).

    Args:
        levels (list[_Level]): Working levels; the last one is coarsened.
        params (_Params): Setup parameters.
        predefined (_Predefined | None): Aggregation/strength to reuse.

    Raises:
        NoCoarseNodeError: If a fresh aggregation leaves every node isolated; ``levels``
            is unchanged. ``fit_candidates`` would otherwise return one all-zero column:
            a zero prolongation and a singular one-row coarse matrix that looks like a
            hierarchy within its size limit.
    """
    level = levels[-1]
    if predefined is None:
        strength = node_strength(level.A, level.dofs, params.theta)
        aggregate = standard_aggregation(strength)
        require_coarse_node(aggregate)
    else:
        strength, aggregate = (
            predefined.strengths[len(levels) - 1],
            predefined.aggregates[len(levels) - 1],
        )
    tentative, coarse_candidates = fit_candidates(aggregate, level.B)
    prolongation = jacobi_prolongation(level.A, tentative, params.omega, params.spectral_radius)
    level.strength, level.aggregate, level.T, level.P = strength, aggregate, tentative, prolongation
    levels.append(
        _Level(
            A=prolongation.T @ level.A @ prolongation,
            B=coarse_candidates,
            dofs=level.B.shape[1],
        )
    )


def _smoothed_aggregation_levels(
    matrix: torch.Tensor,
    candidates: torch.Tensor,
    params: _Params,
    predefined: _Predefined | None,
) -> tuple[list[_Level], CoarseningStop]:
    """Build the SA hierarchy for ``candidates`` (PyAMG's ``smoothed_aggregation_solver``).

    Predefined aggregation fixes the depth (``len + 1`` levels, no coarse-size
    limit), as in PyAMG's ``levelize_strength_or_aggregation``; otherwise ``params.depth``
    decides it on each level's finished row count (``_final_rows``).

    Args:
        matrix (torch.Tensor): Finest matrix.
        candidates (torch.Tensor): Near-null-space candidates ``(n, m)``.
        params (_Params): Setup parameters.
        predefined (_Predefined | None): Aggregation/strength to reuse.

    Returns:
        tuple[list[_Level], CoarseningStop]: Levels, finest first, and why coarsening
            ended on the last one.

    Raises:
        NoCoarseNodeError: If the finest matrix has no strong connection.
    """
    levels = [_Level(A=matrix, B=candidates)]
    if predefined is not None:
        for _ in predefined.aggregates:
            _extend(levels, params, predefined)
        return levels, predefined.stop
    # No stall test: an aggregation that forms any aggregate forms fewer aggregates than there
    # are nodes, because an aggregate of one node needs an isolated neighbour, which is in none.
    while coarsens_further(params.depth, len(levels), _final_rows(levels, params)):
        try:
            _extend(levels, params, None)
        except NoCoarseNodeError:
            if ends_without_coarse_node(params.depth, len(levels)):
                return levels, CoarseningStop.NO_STRONG_CONNECTION
            raise
    return levels, depth_met(params.depth, len(levels), _final_rows(levels, params))


def _initial_setup_stage(
    matrix: torch.Tensor, finest: LevelComponents, params: _Params
) -> tuple[torch.Tensor, _Predefined | None]:
    """First candidate and aggregation (PyAMG's ``initial_setup_stage``, Algorithm 3).

    Args:
        matrix (torch.Tensor): System matrix.
        finest (LevelComponents): Components of ``matrix``.
        params (_Params): Setup parameters.

    Returns:
        tuple[torch.Tensor, _Predefined | None]: The candidate and, when more
            than one level was aggregated, the aggregation to reuse.

    Raises:
        NoCoarseNodeError: If the finest matrix has no strong connection.
    """
    current, x = matrix, params.random_vector(matrix, matrix.shape[0])
    # Each level is relaxed going down and again coming back up: prepare it once.
    relaxations: list[PreparedSmoother] = []
    prolongations, matrices = [], [matrix]
    # Relaxed iterate of every level that got a coarser one, finest first.
    iterates: list[torch.Tensor] = []
    components: list[LevelComponents] = []
    aggregates: list[torch.Tensor] = []
    strengths: list[torch.Tensor] = []
    # One candidate here, ``final_candidates`` rows per aggregate in the finished hierarchy.
    final_rows = matrix.shape[0]
    while coarsens_further(params.depth, len(matrices), final_rows):
        strength = node_strength(current, 1, params.theta)
        aggregate = standard_aggregation(strength)
        try:
            require_coarse_node(aggregate)
        except NoCoarseNodeError:
            if ends_without_coarse_node(params.depth, len(matrices)):
                stop = CoarseningStop.NO_STRONG_CONNECTION
                break
            raise
        relaxations.append(prepare_symmetric_gauss_seidel(current))
        components.append(LevelComponents.of_coarse(current, aggregate) if components else finest)
        x = components[-1].relaxed(x, x, partial(_relax, relaxations[-1], params=params))
        tentative, coarse = fit_candidates(aggregate, x.unsqueeze(1))
        prolongation = jacobi_prolongation(current, tentative, params.omega, params.spectral_radius)
        iterates.append(x)
        x, current = coarse[:, 0], prolongation.T @ current @ prolongation
        final_rows = current.shape[0] * params.final_candidates
        strengths.append(strength)
        aggregates.append(aggregate)
        prolongations.append(prolongation)
        matrices.append(current)
    else:
        stop = depth_met(params.depth, len(matrices), final_rows)
    # The way back up starts on the second coarsest level (Algorithm 3, step 5), never on
    # the coarsest: relaxing ``A x = 0`` there is an exact solve when that matrix is
    # diagonal or one row, and the candidate would come back identically zero. The coarsest
    # level is therefore not relaxed at all.
    x = iterates[-1]
    for level in range(len(iterates) - 2, -1, -1):
        x = components[level].relaxed(
            prolongations[level] @ x,
            iterates[level],
            partial(_relax, relaxations[level], params=params),
        )
    predefined = (
        _Predefined(tuple(aggregates), tuple(strengths), stop) if len(aggregates) > 1 else None
    )
    return x, predefined


def _general_setup_stage(
    levels: list[_Level], finest: LevelComponents, stop: CoarseningStop, params: _Params
) -> torch.Tensor:
    """One more candidate from the current hierarchy (PyAMG's ``general_setup_stage``, Algorithm 4).

    Mutates ``levels`` (they are a throw-away hierarchy).

    Args:
        levels (list[_Level]): Hierarchy built from the candidates so far, at least
            two levels.
        finest (LevelComponents): Components of the finest matrix.
        stop (CoarseningStop): Why the build of ``levels`` ended.
        params (_Params): Setup parameters.

    Returns:
        torch.Tensor: The new fine-level candidate (not yet normalized).
    """
    fine = levels[0].A
    x = params.random_vector(fine, fine.shape[0])
    # One trial hierarchy per candidate: each sub-hierarchy solve below changes only the
    # level it refits, so the other prepared levels and the coarsest inverse are reused.
    prepared = params.setup_cycle.prepare(_hierarchy_of(levels, stop))
    prepared_fine = list(prepared.fine)
    components = [finest]
    x = finest.relaxed(
        x,
        x,
        partial(_solve, prepared, iterations=params.candidate_iters, cycle=params.setup_cycle),
    )
    # Relaxed iterate of every level but the coarsest, finest first.
    iterates = [x]
    for i in range(len(levels) - 2):
        candidates = torch.cat([levels[i].B, x.unsqueeze(1)], dim=1)
        tentative, coarse = fit_candidates(_built(levels[i].aggregate), candidates)
        levels[i].T = tentative
        x = coarse[:, -1]
        prolongation = jacobi_prolongation(
            levels[i].A, tentative, params.omega, params.spectral_radius
        )
        levels[i].P = prolongation
        levels[i + 1].A = prolongation.T @ levels[i].A @ prolongation
        bridge = make_bridge(_built(levels[i + 1].T), levels[i + 1].dofs)
        levels[i + 1].P = jacobi_prolongation(
            levels[i + 1].A, bridge, params.omega, params.spectral_radius
        )
        prepared_fine[i + 1] = _prepared_fine(levels[i + 1])
        trial = PreparedLevels(tuple(prepared_fine[i + 1 :]), prepared.coarsest, stop).exported(
            TorchCycle()
        )
        components.append(
            LevelComponents.of_coarse(levels[i + 1].A, _built(levels[i + 1].aggregate))
        )
        x = components[-1].relaxed(
            x,
            x,
            partial(_solve, trial, iterations=params.candidate_iters, cycle=params.setup_cycle),
        )
        iterates.append(x)
        levels[i + 1].B = coarse[:, :-1].clone()
        levels[i + 1].T = bridge
        levels[i + 1].dofs = candidates.shape[1]
    for i in range(len(levels) - 3, -1, -1):
        x = components[i].relaxed(
            _built(levels[i].P) @ x,
            iterates[i],
            partial(_relax_nonzero_rows, levels[i].A, params=params),
        )
    return x


def adaptive_sa_hierarchy(
    matrix: torch.Tensor,
    *,
    initial_candidates: torch.Tensor | None = None,
    num_candidates: int = 1,
    candidate_iters: int = 5,
    depth: CoarseSizeLimit = DEFAULT_COARSE_LIMIT,
    theta: float = 0.0,
    omega: float = 4.0 / 3.0,
    draw: Callable[[int], torch.Tensor] | None = None,
    seed: int = 0,
    trial_sweeps: TrialSweeps = DEFAULT_TRIAL_SWEEPS,
) -> AdaptiveSAResult:
    """Adaptive smoothed aggregation setup (PyAMG's ``adaptive_sa_solver``).

    Defaults are PyAMG's: ``theta=0`` (every non-zero coupling is strong),
    ``omega=4/3`` nominal prolongator damping (divided by ``rho(D^-1 A)``),
    ``candidate_iters=5``, ``max_levels=10``, ``num_candidates=1``; ``max_coarse=10``
    counts rows of the finished coarsest matrix where PyAMG's counts its nodes.

    Cost:
        Once per matrix, dense levels ``n_0 = n > ... > n_{N-1} = c`` (``N`` levels; ``c`` grows
        with the candidate count, coarse nodes times candidates so far), ``q`` = ``num_candidates``,
        ``s`` = ``candidate_iters``, ``V = 8`` bytes per ``float64``; the building blocks
        ``W_SA,l``, ``W_cyc``, ``D_cyc``, ``L_cyc`` and the ``rho`` estimates are defined below.
        In total ``W = 12s sum_l n_l^2 + (q + 1) sum_l W_SA,l + (q - 1)[s N W_cyc + 24c^3 + 2N
        W_rho]`` approximately (quadratic in ``N`` through the nested sub-hierarchy solves),
        ``Q = V sum_b r_b n_b^2`` (about; the sum runs over the blocks ``b`` below, each with
        ``r_b`` dense matrix reads of ``n_b^2`` entries: per GS triangle product and solve, per
        Galerkin GEMM, per Arnoldi matvec), ``D = 4s sum_l n_l + (q - 1) s N D_cyc + (q + 1)
        sum_l (3n_l + D_rho,l) + (q - 1) O(c)`` approximately (the substitution recurrences, the
        host aggregations and the coarse factorizations are all sequential),
        ``L = (q - 1) s N L_cyc + O((q + 1) sum_l L_rho,l)`` and ``S = O(q s N)`` (one
        residual-norm read per trial cycle, the GS frozen-row tests, the aggregation,
        ``fit_candidates`` and Arnoldi reads, one ``nonzero`` per indexed GS).

        Breakdown: per level ``l`` a dense symmetric Gauss-Seidel iteration costs
        ``6n_l^2 + 2n_l`` flops, depth ``2n_l + O(log n_l)`` and 6 launches (see
        ``PreparedSymmetricGaussSeidel``); a smoothed-aggregation level costs
        ``W_SA,l = 4n_l^2 n_{l+1} + 2n_l n_{l+1}^2 + 3n_l^2 + W_rho,l`` (node strength, host
        aggregation of depth ``3n_l``, ``fit_candidates``, the prolongator GEMM ``D^-1 A T``, the
        Galerkin product, and an Arnoldi estimate ``W_rho,l`` of ``rho(D^-1 A_l)``, ``P`` passes of
        ``2n_l^2 m + 2n_l m(m + 1) + 25m^3 + 3n_l(m + 1)`` flops with CPU modified Gram-Schmidt,
        never memoized here); a GS-smoothed V(1,1) trial cycle costs
        ``W_cyc = sum_l (12n_l^2 + 4n_l n_{l+1} + 5n_l) + 2c^2``, ``D_cyc = sum_l 4n_l + O(N log
        n)``, ``L_cyc = 14N`` approximately. The initial stage relaxes ``s`` iterations per level
        going down and again coming up, with one SA level per step. Labelling the connected
        components takes ``O(log n_l)`` rounds of one scatter over the nonzeros with a few host
        syncs each, once for the finest matrix and once per coarse matrix of a stage. Each of the
        ``q - 1`` general stages rebuilds the SA hierarchy on the fixed aggregation, prepares it
        (one GS preparation per level, 2 host syncs each, and the coarse inverse, ``~ c^3`` on the
        SPD path or ``~ 24c^3`` through ``pinv``), runs ``s`` trial cycles on the whole hierarchy
        and ``s`` on each of the ``N - 2`` nested sub-hierarchies (each refit costs two more Arnoldi
        estimates), then relaxes up with an indexed GS per level. A final SA rebuild closes the
        setup. The ``n_l^2``-sized dense GS triangles make every trial cycle cost ``O(n^2)``
        whatever the sparsity of ``A``. Operator and grid complexity of the final hierarchy: ``C_op
        = sum_l n_l^2 / n_0^2``, ``C_g = sum_l n_l / n_0``; dense operators make a SpMV a GEMV (``2
        n^2 k`` flops, about ``V (n^2 + 2 n k)`` bytes).

        Complexity: ``O((q - 1) s N C_op n^2 + (q + 1) n^2 n_1)`` time, ``O(C_op n^2)``
        memory (the dense levels, the trial hierarchies and the GS triangles).

        Roofline: ``sum W / sum Q`` is about 0.25 flops per byte for the relaxation and
        matvec terms (memory-bound); the Galerkin and prolongator GEMMs are
        compute-bound at large ``n_{l+1}``; aggregation is integer-bound.

        Work-depth: depth, not flops, limits the setup: every GS iteration is a
        ``2n_l``-step recurrence.

    Args:
        matrix (torch.Tensor): SPD system matrix, shape ``(n, n)``.
        initial_candidates (torch.Tensor | None): Known candidates ``(n, k)``;
            when given, the initial setup stage is skipped.
        num_candidates (int): Total number of candidates (including any
            ``initial_candidates``).
        candidate_iters (int): Relaxation sweeps / cycles per candidate step.
        depth (CoarseSizeLimit): Coarsen until the finished coarsest matrix has at most
            ``depth.max_coarse`` rows (aggregates times ``num_candidates``; PyAMG's
            ``max_coarse`` counts the aggregates alone); ``depth.max_levels`` caps the levels.
        theta (float): Strength-of-connection threshold.
        omega (float): Nominal Jacobi prolongator-smoothing damping.
        draw (Callable[[int], torch.Tensor] | None): Uniform ``[0, 1)`` source
            (``n -> tensor of length n``) used for every random vector,
            including the spectral-radius starts; seeded torch generator if None.
        seed (int): Seed of the default source.
        trial_sweeps (TrialSweeps): Pre- and post-smoothing sweeps of the trial cycles that
            develop every candidate after the first (PyAMG takes them from
            ``prepostsmoother``); more sweeps cost more setup per candidate.

    Returns:
        AdaptiveSAResult: Level matrices, prolongations and candidates.

    Raises:
        UnreachableCoarseLimitError: If ``depth.max_coarse`` is below the candidate count.
        NothingToCoarsenError: If ``matrix`` is already within ``depth.max_coarse`` rows.
        CandidateRowsMismatchError: If ``initial_candidates`` has another row count than
            ``matrix``.
        CandidateShapeError: If ``initial_candidates`` is not 2-D with at least one column.
        DegenerateCandidateError: If a given candidate, in the dtype of ``matrix``, or a
            developed one is zero or non-finite.
        NoCoarseNodeError: If the finest matrix has no strong connection at ``theta``.
    """
    given = None if initial_candidates is None else candidates_for(matrix, initial_candidates)
    final_candidates = checked_candidate_count(depth, num_candidates, given)
    require_coarsening(matrix.shape[0], depth.max_coarse)
    params = _Params(
        theta,
        omega,
        candidate_iters,
        depth,
        final_candidates,
        draw or seeded_draw(seed),
        gs_setup_cycle(trial_sweeps),
    )
    finest = LevelComponents.of_finest(matrix)
    predefined: _Predefined | None = None
    if given is None:
        x, predefined = _initial_setup_stage(matrix, finest, params)
        candidates = normalized_candidate(x, 0).unsqueeze(1)
        num_candidates -= 1
    else:
        candidates = given
        num_candidates -= candidates.shape[1]
        levels, stop = _smoothed_aggregation_levels(matrix, candidates, params, None)
        predefined = _Predefined(
            tuple(_built(level.aggregate) for level in levels[:-1]),
            tuple(_built(level.strength) for level in levels[:-1]),
            stop,
        )
    for _ in range(num_candidates):
        levels, stop = _smoothed_aggregation_levels(matrix, candidates, params, predefined)
        x = _general_setup_stage(levels, finest, stop, params)
        x = normalized_candidate(x, candidates.shape[1])
        candidates = torch.cat([candidates, x.unsqueeze(1)], dim=1)
    levels, stop = _smoothed_aggregation_levels(matrix, candidates, params, predefined)
    return AdaptiveSAResult(
        matrices=tuple(level.A for level in levels),
        prolongations=tuple(_built(level.P) for level in levels[:-1]),
        candidates=candidates,
        aggregates=tuple(_built(level.aggregate) for level in levels[:-1]),
        strengths=tuple(_built(level.strength) for level in levels[:-1]),
        stop=stop,
    )


class AdaptiveSAPreconditioner(AMGPreconditioner):
    """Adaptive smoothed-aggregation AMG preconditioner (alpha-SA), PyAMG-faithful.

    Runs ``adaptive_sa_hierarchy`` in ``setup()``, then applies one
    V(1,1)-cycle with symmetric Gauss-Seidel smoothing by default (PyAMG
    ``adaptive_sa_solver``'s ``prepostsmoother``) and a pseudo-inverse coarse solve -
    a fixed symmetric linear operator, so plain PCG is valid. Adaptive candidate
    construction is symmetric Gauss-Seidel too, as the alpha-SA setup algorithm
    prescribes; ``smoother`` affects only solve-time cycles.
    Setup costs about ``num_candidates`` hierarchy builds, so it pays off when
    one matrix is reused across many solves (call ``setup()`` once, then
    ``apply()`` many times).

    Cost:
        Setup:
            ``adaptive_sa_hierarchy`` (totals ``W_adaptive``, ``D_adaptive``, ``L_adaptive``,
            ``S_adaptive``, ``Q_adaptive``, see its cost) plus the preparation of the solve-time
            cycle: ``W = W_adaptive + 24c^3`` at most, ``D = D_adaptive + 3N + O(c)``,
            ``L = L_adaptive + 8N + O(N)``, ``S = S_adaptive + 2N + 1`` and
            ``Q = Q_adaptive + O(V c^2)`` (the coarse inverse). It dominates the method's total
            cost.

            Breakdown: the preparation is one Gauss-Seidel ``prepare`` per non-coarsest level
            (no flops, depth 3, 8 launches, 2 host syncs) and the coarse inverse (``~ c^3`` SPD,
            ``~ 24c^3`` ``pinv``).

            Complexity: that of ``adaptive_sa_hierarchy`` plus ``O(c^3)``; ``O(C_op n^2)``
            memory.

            Roofline: that of ``adaptive_sa_hierarchy``.

            Work-depth: that of ``adaptive_sa_hierarchy`` (sequential recurrences).
        Apply:
            one dense V(``n_pre``, ``n_post``) cycle with symmetric Gauss-Seidel, ``nu = n_pre +
            n_post``, the pseudo-inverse coarse product, ``V = 8`` bytes, ``C_op = sum_l n_l^2 /
            n_0^2``, ``1 WU = 2 n_0^2`` flops (one fine GEMV); each step is
            ``GaussSeidelSmoother``'s Apply (executed ``6 n_l^2 + 2 n_l`` flops, ``4 n_l^2 + 2 n_l`` on
            the stored triangle halves; depth ``2 (n_l + ceil(log2 n_l) + 2)``, 6 launches): ``W = sum_l [6 nu n_l^2 + 4 n_l n_{l+1} + 2 nu n_l] + 2 c^2``,
            about ``3 nu C_op`` WU, ``Q = V (sum_l [3 nu n_l^2 + 2 n_l n_{l+1} + O(nu n_l)] + c^2 +
            2c)``, ``D = sum_l [2 nu (n_l + ceil(log2 n_l) + 2) + 3 (ceil(log2 n_l) + 4)] +
            ceil(log2 c) + 1`` approximately, ``L = sum_l (6 nu + 2) + 1`` and ``S = 0``.

            Complexity: ``O(nu C_op n^2)`` time, ``O(C_g n)`` workspace.

            Roofline: ``W/Q`` is about 0.25 flops per byte (memory-bound: dense triangular
            sweeps and matvecs).

            Work-depth: the sweeps' row recurrence makes the depth linear in ``n_l``;
            ``W/D`` is about ``3 n_0``.

    Args:
        matrix (torch.Tensor): SPD system matrix A (n x n).
        num_candidates (int): Total number of near-null-space candidates.
        candidate_iters (int): Relaxation sweeps / cycles per candidate step.
        depth (CoarseSizeLimit): Coarsen until the finished coarsest matrix has at most
            ``depth.max_coarse`` rows (aggregates times ``num_candidates``; PyAMG's
            ``max_coarse`` counts the aggregates alone); ``depth.max_levels`` caps the levels.
        theta (float): Strength threshold (PyAMG's default 0 accepts every coupling).
        omega (float): Nominal prolongator-smoothing damping.
        initial_candidates (torch.Tensor | None): Known near-null vectors ``(n, k)``.
        seed (int): Seed of the random start vectors.
        draw (Callable[[int], torch.Tensor] | None): Explicit uniform ``[0, 1)``
            source overriding ``seed``.
        smoother (MultigridSmoother | None): Explicit solve-time smoother.
            ``None`` selects ``GaussSeidelSmoother`` (measured fastest overall,
            setup plus solve, against weighted Jacobi at ``1 / rho`` and
            ``(4/3) / rho`` and multicolour Gauss-Seidel).
        n_pre (int): Solve-time pre-smoothing sweeps.
        n_post (int): Solve-time post-smoothing sweeps.
        trial_sweeps (TrialSweeps): Pre- and post-smoothing sweeps of the setup's trial
            cycles, V(1, 1) by default; independent of ``n_pre``/``n_post`` (PyAMG's
            ``prepostsmoother`` sets both at once).

    Note (DIP):
        Preset/factory leaf class; unlike ``vcycle_amg`` and
        ``pod2g_preconditioner`` (plain factory functions), this one
        overrides ``setup()`` to run its own setup algorithm and then
        ``_commit()`` the realized hierarchy, with genuinely different
        hierarchy-construction logic, so it remains a subclass of
        ``AMGPreconditioner``.

    References:
        - Brezina et al. (2005), SIAM Review 47(2); PyAMG 5.3.0.
    """

    def __init__(
        self,
        num_candidates: int = 1,
        candidate_iters: int = 5,
        depth: CoarseSizeLimit = DEFAULT_COARSE_LIMIT,
        theta: float = 0.0,
        omega: float = 4.0 / 3.0,
        initial_candidates: torch.Tensor | None = None,
        seed: int = 0,
        draw: Callable[[int], torch.Tensor] | None = None,
        smoother: MultigridSmoother | None = None,
        n_pre: int = 1,
        n_post: int = 1,
        trial_sweeps: TrialSweeps = DEFAULT_TRIAL_SWEEPS,
    ) -> None:
        """Store setup hyperparameters; ``setup()`` runs the adaptive algorithm.

        Args:
            num_candidates (int): Total number of candidates.
            candidate_iters (int): Relaxation sweeps / cycles per candidate step.
            depth (CoarseSizeLimit): Coarsen until the finished coarsest matrix has at most
                ``depth.max_coarse`` rows (aggregates times ``num_candidates``; PyAMG's
                ``max_coarse`` counts the aggregates alone); ``depth.max_levels`` caps the levels.
            theta (float): Strength threshold.
            omega (float): Nominal prolongator-smoothing damping.
            initial_candidates (torch.Tensor | None): Known near-null vectors.
            seed (int): Seed of the random start vectors.
            draw (Callable[[int], torch.Tensor] | None): Explicit uniform
                ``[0, 1)`` source overriding ``seed``.
            smoother (MultigridSmoother | None): Explicit solve-time
                smoother, or ``None`` for symmetric Gauss-Seidel.
            n_pre (int): Solve-time pre-smoothing sweeps.
            n_post (int): Solve-time post-smoothing sweeps.
            trial_sweeps (TrialSweeps): Sweeps of the setup's trial cycles.

        Raises:
            UnreachableCoarseLimitError: If ``depth.max_coarse`` is below the candidate count.
            CandidateShapeError: If ``initial_candidates`` is not 2-D with at least one column.
            DegenerateCandidateError: If a given candidate is zero or non-finite.
        """
        checked_candidate_count(depth, num_candidates, initial_candidates)
        self._num_candidates = num_candidates
        self._candidate_iters = candidate_iters
        self._coarse_limit = depth
        self._theta = theta
        self._omega = omega
        self._initial_candidates = initial_candidates
        self._seed = seed
        self._trial_sweeps = trial_sweeps
        self._draw = draw
        self._result: AdaptiveSAResult | None = None
        super().__init__(
            coarsening=PrebuiltCoarsening("adaptive SA"),
            cycle=prebuilt_cycle(
                smoother if smoother is not None else GaussSeidelSmoother(),
                n_pre=n_pre,
                n_post=n_post,
            ),
            linear=True,
        )

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Run the adaptive setup algorithm and build the resulting hierarchy.

        Args:
            matrix (torch.Tensor): SPD system matrix A (n x n).
            context (PreconditionerContext | None): Ignored.

        Returns:
            Self: This preconditioner, now ready for ``apply()``.

        Raises:
            NothingToCoarsenError: If ``matrix`` is already within ``max_coarse`` rows.
            DegenerateCandidateError: If a developed candidate is zero or non-finite.
            NoCoarseNodeError: If ``matrix`` has no strong connection at ``theta``.
        """
        result = adaptive_sa_hierarchy(
            matrix,
            initial_candidates=self._initial_candidates,
            num_candidates=self._num_candidates,
            candidate_iters=self._candidate_iters,
            depth=self._coarse_limit,
            theta=self._theta,
            omega=self._omega,
            seed=self._seed,
            trial_sweeps=self._trial_sweeps,
            draw=self._draw,
        )
        self._commit(self._hierarchy_of(result, matrix))
        self._result = result
        return self

    @property
    def result(self) -> AdaptiveSAResult:
        """The realized adaptive-setup hierarchy.

        Returns:
            AdaptiveSAResult: Levels, prolongations, and near-null-space
                candidates from the setup that last ran.
        """
        if self._result is None:
            raise PreconditionerNotReadyError(
                f"{type(self).__name__}.setup() must be called before the result is available."
            )
        return self._result

    def __str__(self) -> str:
        """Human-readable structural summary.

        Overrides ``AMGPreconditioner.__str__`` — this class stores a
        ``PrebuiltCoarsening`` placeholder as its coarsening strategy (the
        real per-level detail lives in ``self._result``, not something a
        generic coarsening-strategy `str()` could describe), so the base
        class's generic wrapping doesn't apply here.

        Returns:
            str: A summary such as ``"alpha-SA(n_levels=3, num_candidates=3, coarse_dim=5)"``.
        """
        if self._result is None:
            return "alpha-SA(not set up)"
        return (
            f"alpha-SA(n_levels={len(self._result.matrices)}, "
            f"num_candidates={self._result.candidates.shape[1]}, "
            f"coarse_dim={int(self._result.matrices[-1].shape[0])})"
        )

    @staticmethod
    def _hierarchy_of(result: AdaptiveSAResult, matrix: torch.Tensor) -> MultigridHierarchy:
        """Prebuilt levels of ``result`` moved to the device/dtype of ``matrix``.

        Args:
            result (AdaptiveSAResult): Realized setup hierarchy.
            matrix (torch.Tensor): System matrix being bound.

        Returns:
            MultigridHierarchy: The adaptive-SA hierarchy.
        """
        moved = AdaptiveSAResult(
            matrices=tuple(m.to(matrix) for m in result.matrices),
            prolongations=tuple(p.to(matrix) for p in result.prolongations),
            candidates=result.candidates,
            aggregates=result.aggregates,
            strengths=result.strengths,
            stop=result.stop,
        )
        return moved.hierarchy
