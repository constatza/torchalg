"""Adaptive smoothed aggregation (alpha-SA), sparse-CSR sibling.

Sparse-CSR counterpart of
``preconditioners.implementations.amg.adaptive`` (dense; kept unmodified
for comparison).
Same algorithm, separate implementation, tested against the dense result: the
sparse tree never imports the dense tree (enforced by ``tach.toml``). Follows the dense
module's port of PyAMG's ``adaptive_sa_solver`` step by step
(``_initial_setup_stage`` = Algorithm 3, ``_general_setup_stage`` =
Algorithm 4 of Brezina et al. 2005) with every format-committing piece
swapped for its sparse sibling:

- ``node_strength``/``standard_aggregation`` -> ``sparse_node_strength``
  (``._node_strength``) / ``sparse_standard_aggregation`` (``.aggregation``).
- ``jacobi_prolongation`` -> ``sparse_smoothed_prolongation``
  (``.aggregation``) composed with ``scaled_by_inverse_diagonal``/
  ``jacobi_spectral_radius``-style damping resolved via the shared
  ``torchalg.utils.spectral.approximate_spectral_radius`` (``_jacobi_
  prolongation``, this module), exactly mirroring the dense ``jacobi_
  prolongation``'s ``P = T - (omega / rho) D^-1 A T`` formula.
- ``make_bridge`` -> ``sparse_make_bridge`` (``._prolongation``).
- ``symmetric_gauss_seidel`` (incl. its indexed ``rows=`` variant) ->
  ``PreparedSymmetricGaussSeidel`` (``._gauss_seidel``), prepared once per
  level matrix through a stage-scoped ``GaussSeidelMemo`` (``.smoothers``);
  the trial cycles' sub-hierarchy operators likewise come from a
  stage-scoped ``TransferOperatorMemo`` (``.transfer``).
- dense ``P.T @ A @ P`` Galerkin products -> ``form_sparse_sparse``
  (``torchalg.sparse.kernels.galerkin``).
- ``DenseTransferOperator`` -> ``SparseTransferOperator`` (``.transfer``).
- ``pseudo_inverse_coarse_solver`` -> ``dense_pseudo_inverse_coarse_solver``
  (``.coarse_solve``) - the one deliberate densification, at whatever
  level's coarsest matrix a trial setup cycle bottoms out at, mirroring the
  same precedent as every other sparse coarsest-level solve in this tree.

As in the dense sibling, and unlike PyAMG, a coarse component in no aggregate keeps its candidate
values through every relaxation, and all components of a level are kept at one maximum norm
(``torchalg.multigrid.candidates.LevelComponents``), so no candidate vanishes on a component that
coarsens faster than the others.

``fit_candidates_csr`` (``torchalg.utils.tentative``) shares the dense
tree's per-aggregate Gram-Schmidt and builds the tentative prolongator ``Q``
directly as sparse CSR, identical to converting the dense ``Q``, so neither
a dense ``(n, n_coarse)`` intermediate nor any downstream product ever sees
a dense operator.

This module's own candidate-construction algorithm has no greedy/
discrete-selection tie-break analogous to BAMG's ``select_interpolatory_
set`` (see ``bootstrap.py``'s "Known numerical sensitivity" note): alpha-SA
builds its prolongator by orthonormalizing every aggregate's candidate
block (``fit_candidates``, deterministic Gram-Schmidt, no "closest
candidate wins" comparison) and by smoothing it with a fixed Jacobi step -
no step picks among several near-tied discrete choices. Dense-vs-sparse
summation-order differences in the spectral-radius Arnoldi estimate and in
sparse-sparse Galerkin products are still present (the usual float
summation-order sensitivity, not a discrete-choice one), so parity tests
use loose-enough tolerances for those and keep problem sizes modest so the
coarsening loop's level count is identical between trees.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch

from torchalg.multigrid import (
    DEFAULT_TRIAL_SWEEPS,
    AMGPreconditioner,
    MultigridHierarchy,
    PreparedFineLevel,
    PreparedHierarchy,
    PreparedLevels,
    TorchCycle,
    TrialSweeps,
    assemble_hierarchy,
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
from torchalg.sparse.kernels.galerkin import form_sparse_sparse
from torchalg.utils.spectral import approximate_spectral_radius
from torchalg.utils.tentative import NoCoarseNodeError, fit_candidates_csr, require_coarse_node

from ._jacobi_omega import scaled_by_inverse_diagonal
from ._node_strength import sparse_node_strength
from ._presets import PrebuiltCoarsening, gs_setup_cycle, prebuilt_cycle, seeded_draw
from ._prolongation import sparse_make_bridge
from .aggregation import sparse_smoothed_prolongation, sparse_standard_aggregation
from .smoothers import GaussSeidelMemo, GaussSeidelSmoother
from .transfer import SparseTransferOperator, TransferOperatorMemo

if TYPE_CHECKING:
    from typing import Self

    from torchalg.multigrid import VCycle
    from torchalg.multigrid.protocols import MultigridSmoother

_SOLVE_TOLERANCE = 1e-20
"""Absolute residual tolerance of the trial cycles, matches the dense sibling."""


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
    """Setup parameters and stage-scoped prepared state shared by every stage.

    ``gauss_seidel`` and ``transfers`` live exactly as long as one
    ``adaptive_sa_hierarchy`` call: they prepare each distinct level matrix and
    each prolongation once, however many relaxation sweeps or trial cycles
    revisit it. ``setup_cycle`` is the GS trial cycle prepared through them.
    """

    theta: float
    omega: float
    candidate_iters: int
    depth: CoarseSizeLimit
    final_candidates: int
    draw: Callable[[int], torch.Tensor]
    gauss_seidel: GaussSeidelMemo
    transfers: TransferOperatorMemo
    setup_cycle: VCycle

    def spectral_radius(self, matrix: torch.Tensor) -> torch.Tensor:
        """Arnoldi estimate of ``rho`` drawing from the shared random stream.

        Args:
            matrix (torch.Tensor): Square matrix, sparse CSR or dense.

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
    """Result of the sparse adaptive setup.

    Attributes:
        matrices (tuple[torch.Tensor, ...]): Level matrices ``A_l``, sparse
            CSR, finest first.
        prolongations (tuple[torch.Tensor, ...]): Sparse CSR ``P_l`` mapping
            level ``l+1`` to level ``l`` (``R = P^T``).
        candidates (torch.Tensor): Dense fine-level near-null-space
            candidates, shape ``(n, num_candidates)``.
        aggregates (tuple[torch.Tensor, ...]): Node aggregation of each
            coarsened level (``-1`` = isolated node).
        strengths (tuple[torch.Tensor, ...]): Sparse CSR boolean node
            strength graph of each coarsened level.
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
            MultigridHierarchy: Levels with sparse transfer operators.
        """
        return assemble_hierarchy(
            self.matrices,
            [SparseTransferOperator(prolongation) for prolongation in self.prolongations],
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


def _jacobi_prolongation(
    matrix: torch.Tensor, tentative: torch.Tensor, omega_nominal: float, params: _Params
) -> torch.Tensor:
    """Sparse CSR smoothed prolongator ``P = T - (omega / rho(D^-1 A)) D^-1 A T``.

    Sparse sibling of the dense ``_prolongation.jacobi_prolongation``: same
    formula, resolved via ``scaled_by_inverse_diagonal`` (sparse ``D^-1 A``)
    and the shared ``approximate_spectral_radius`` before delegating the
    actual Jacobi step to ``sparse_smoothed_prolongation``.

    Args:
        matrix (torch.Tensor): Sparse CSR fine-grid matrix ``A``.
        tentative (torch.Tensor): Sparse CSR tentative prolongator ``T``.
        omega_nominal (float): Nominal damping (PyAMG's default is 4/3).
        params (_Params): Setup parameters (provides the spectral-radius draw).

    Returns:
        torch.Tensor: Sparse CSR smoothed prolongator, same shape as ``tentative``.
    """
    scaled = scaled_by_inverse_diagonal(matrix)
    rho = params.spectral_radius(scaled)
    return sparse_smoothed_prolongation(matrix, tentative, omega_nominal / rho)


def _relax(matrix: torch.Tensor, x: torch.Tensor, params: _Params) -> torch.Tensor:
    """``candidate_iters`` symmetric Gauss-Seidel iterations on ``A x = 0``, sparse CSR.

    Args:
        matrix (torch.Tensor): Sparse CSR level matrix.
        x (torch.Tensor): Vector to relax.
        params (_Params): Setup parameters.

    Returns:
        torch.Tensor: Relaxed vector.
    """
    return params.gauss_seidel.prepare(matrix).smooth(
        torch.zeros_like(x), x, params.candidate_iters
    )


def _relax_nonzero_rows(matrix: torch.Tensor, x: torch.Tensor, params: _Params) -> torch.Tensor:
    """``_relax`` on the rows where ``x`` is nonzero (PyAMG's ``gauss_seidel_indexed``).

    Args:
        matrix (torch.Tensor): Sparse CSR level matrix.
        x (torch.Tensor): Vector to relax.
        params (_Params): Setup parameters.

    Returns:
        torch.Tensor: Relaxed vector.
    """
    rows = torch.nonzero(x).flatten()
    return params.gauss_seidel.prepare(matrix).smooth(
        torch.zeros_like(x), x, params.candidate_iters, rows=rows
    )


def _hierarchy_of(
    levels: list[_Level], stop: CoarseningStop, params: _Params
) -> MultigridHierarchy:
    """Engine hierarchy over working levels.

    Args:
        levels (list[_Level]): Working levels, finest first.
        stop (CoarseningStop): Why the build of ``levels`` ended.
        params (_Params): Setup parameters; supply the stage's transfer-operator memo.

    Returns:
        MultigridHierarchy: Hierarchy sharing the levels' tensors.
    """
    return assemble_hierarchy(
        [level.A for level in levels],
        [params.transfers(_built(level.P)) for level in levels[:-1]],
        stop=stop,
    )


def _prepared_fine(level: _Level, params: _Params) -> PreparedFineLevel:
    """``level`` bound through the stage memos, as ``params.setup_cycle.prepare`` binds it.

    Args:
        level (_Level): Working level whose ``A`` and ``P`` are final for the next trial solve.
        params (_Params): Setup parameters; supply the stage's memos.

    Returns:
        PreparedFineLevel: The prepared level.
    """
    return PreparedFineLevel(
        level.A, params.transfers(_built(level.P)), params.gauss_seidel.prepare(level.A)
    )


def _solve(
    hierarchy: PreparedHierarchy, x: torch.Tensor, iterations: int, params: _Params
) -> torch.Tensor:
    """PyAMG's ``solve(b=0, x0=x, tol=1e-20, maxiter=iterations)`` with V-cycles, sparse CSR.

    Args:
        hierarchy (PreparedHierarchy): Trial hierarchy prepared for ``params.setup_cycle``,
            at least two levels.
        x (torch.Tensor): Initial guess.
        iterations (int): Maximum number of cycles.
        params (_Params): Setup parameters; supply the stage's setup cycle.

    Returns:
        torch.Tensor: Iterate after the cycles.
    """
    cycle = params.setup_cycle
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
    """Append one coarse level (PyAMG's ``_extend_hierarchy``), sparse CSR.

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
        strength = sparse_node_strength(level.A, level.dofs, params.theta)
        aggregate = sparse_standard_aggregation(strength)
        require_coarse_node(aggregate)
    else:
        strength, aggregate = (
            predefined.strengths[len(levels) - 1],
            predefined.aggregates[len(levels) - 1],
        )
    tentative, coarse_candidates = fit_candidates_csr(aggregate, level.B)
    prolongation = _jacobi_prolongation(level.A, tentative, params.omega, params)
    level.strength, level.aggregate, level.T, level.P = strength, aggregate, tentative, prolongation
    levels.append(
        _Level(
            A=form_sparse_sparse(prolongation, level.A),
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
    """Build the sparse SA hierarchy for ``candidates`` (PyAMG's ``smoothed_aggregation_solver``).

    Args:
        matrix (torch.Tensor): Sparse CSR finest matrix.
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
    """First candidate and aggregation (PyAMG's ``initial_setup_stage``, Algorithm 3), sparse CSR.

    Args:
        matrix (torch.Tensor): Sparse CSR system matrix.
        finest (LevelComponents): Components of ``matrix``.
        params (_Params): Setup parameters.

    Returns:
        tuple[torch.Tensor, _Predefined | None]: The candidate and, when more
            than one level was aggregated, the aggregation to reuse.

    Raises:
        NoCoarseNodeError: If the finest matrix has no strong connection.
    """
    current, x = matrix, params.random_vector(matrix, matrix.shape[0])
    prolongations, matrices = [], [matrix]
    # Relaxed iterate of every level that got a coarser one, finest first.
    iterates: list[torch.Tensor] = []
    components: list[LevelComponents] = []
    aggregates: list[torch.Tensor] = []
    strengths: list[torch.Tensor] = []
    # One candidate here, ``final_candidates`` rows per aggregate in the finished hierarchy.
    final_rows = matrix.shape[0]
    while coarsens_further(params.depth, len(matrices), final_rows):
        strength = sparse_node_strength(current, 1, params.theta)
        aggregate = sparse_standard_aggregation(strength)
        try:
            require_coarse_node(aggregate)
        except NoCoarseNodeError:
            if ends_without_coarse_node(params.depth, len(matrices)):
                stop = CoarseningStop.NO_STRONG_CONNECTION
                break
            raise
        components.append(LevelComponents.of_coarse(current, aggregate) if components else finest)
        x = components[-1].relaxed(x, x, partial(_relax, current, params=params))
        tentative, coarse = fit_candidates_csr(aggregate, x.unsqueeze(1))
        prolongation = _jacobi_prolongation(current, tentative, params.omega, params)
        iterates.append(x)
        x, current = coarse[:, 0], form_sparse_sparse(prolongation, current)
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
            partial(_relax, matrices[level], params=params),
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
    prepared = params.setup_cycle.prepare(_hierarchy_of(levels, stop, params))
    prepared_fine = list(prepared.fine)
    components = [finest]
    x = finest.relaxed(
        x, x, partial(_solve, prepared, iterations=params.candidate_iters, params=params)
    )
    # Relaxed iterate of every level but the coarsest, finest first.
    iterates = [x]
    for i in range(len(levels) - 2):
        candidates = torch.cat([levels[i].B, x.unsqueeze(1)], dim=1)
        tentative, coarse = fit_candidates_csr(_built(levels[i].aggregate), candidates)
        levels[i].T = tentative
        x = coarse[:, -1]
        prolongation = _jacobi_prolongation(levels[i].A, tentative, params.omega, params)
        levels[i].P = prolongation
        levels[i + 1].A = form_sparse_sparse(prolongation, levels[i].A)
        bridge = sparse_make_bridge(_built(levels[i + 1].T), levels[i + 1].dofs)
        levels[i + 1].P = _jacobi_prolongation(levels[i + 1].A, bridge, params.omega, params)
        prepared_fine[i + 1] = _prepared_fine(levels[i + 1], params)
        trial = PreparedLevels(tuple(prepared_fine[i + 1 :]), prepared.coarsest, stop).exported(
            TorchCycle()
        )
        components.append(
            LevelComponents.of_coarse(levels[i + 1].A, _built(levels[i + 1].aggregate))
        )
        x = components[-1].relaxed(
            x, x, partial(_solve, trial, iterations=params.candidate_iters, params=params)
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
    """Adaptive smoothed aggregation setup (PyAMG's ``adaptive_sa_solver``), sparse CSR.

    Sparse-CSR sibling of the dense ``adaptive.adaptive_sa_hierarchy`` -
    same defaults, same algorithm, every format-committing step swapped per
    this module's docstring.

    Cost:
        Once per matrix. ``q`` = ``num_candidates``, ``s`` = ``candidate_iters``, ``N`` levels with
        ``n_l`` rows and ``z_l`` stored entries, ``P_l`` the prolongation of level ``l``, ``c`` the
        order of a dense coarsest block (it grows with the candidate count: coarse nodes times
        candidates so far). Totals, with ``W_SA``, ``D_SA``, ``L_SA`` one smoothed-aggregation build
        of the hierarchy (strength, aggregation, candidate fit, prolongation smoothing and Galerkin
        product per level) and ``W_V``, ``D_V``, ``L_V`` one GS trial cycle: ``W = 2s sum_l
        (4z_l + 2n_l) + (q + 1) W_SA + (q - 1)[s(N - 1)(W_V + 2 z_0) + W_c]``, ``D = 2s sum_l
        (lv_f,l + lv_b,l) + (q + 1) D_SA + (q - 1)[s(N - 1) D_V + O(c)]``, ``L = 12 s N + (q + 1)
        L_SA + (q - 1)[s(N - 1)(L_V + 4) + 1]`` (six launches per explicit-product GS iteration;
        four for the residual product and convergence test around each trial cycle) and ``S = O(N q
        s)``: one convergence read per trial cycle, one ``nonzero`` per level of each masked
        back-sweep, and the aggregation and candidate-fit reads per level. ``Q = O(sum_l z_l (V +
        w))`` per Gauss-Seidel iteration and per smoothed-aggregation build, multiplied by the same
        counts as ``W``, and ``2Vc^2`` per coarsest inverse (every sparse block is memory-bound; the
        dense inverse has ``W/Q`` of order ``c``).

        Breakdown: The first candidate costs ``2s`` symmetric Gauss-Seidel iterations per level
        (down and up), ``W = 2s sum_l (4 z_l + 2 n_l)``, plus one aggregation, prolongation
        smoothing and Galerkin product per level. Labelling the connected components takes
        ``O(log n_l)`` rounds of one scatter over the ``z_l`` entries with a few host syncs each,
        once for the finest matrix and once per coarse matrix of a stage. Each of the ``q - 1`` later candidates runs ``s``
        GS-smoothed trial cycles on the whole hierarchy and ``s`` more on each of its ``N -
        2`` nested sub-hierarchies, so its work is quadratic in ``N``: ``W = O(s N sum_l (9 z_l + 4
        nnz(P_l)))`` for the cycles, plus one smoothed-aggregation rebuild of the hierarchy (per
        later candidate, and a final one) and one coarsest-level inverse per later candidate (the
        nested sub-hierarchies share it), each ``W ~ c^3`` for an SPD block or ``~ 24 c^3`` through
        ``pinv`` (``pseudo_inverse_coarse_solver``). Smoothers are prepared once per level matrix
        and shared across the stage. ``D`` is the sum of the stage chains, dominated by the
        Gauss-Seidel triangular recurrences (``lv_f + lv_b`` per iteration, ``s`` iterations, a
        trial cycle per stage), the coarsest factorization (``D = O(c)``) and the host aggregation
        (``3 n_l + nnz`` per level); ``I`` is the aggregation. The setup is by far the largest term
        of the method's total cost; a smoothed-aggregation setup of one level is the unit it
        multiplies.

        Complexity: O(q s N sum_l z_l + q c^3) time, O(sum_l z_l + c^2) memory
        (the hierarchy, its candidates and the coarsest inverse); quadratic in
        ``N`` for the later candidates, as above.

        Roofline: W/Q = ΣW / ΣQ over the blocks, below 1 flop per byte
        (memory-bound), except the coarsest inverse, compute-bound at large ``c``;
        the aggregation is integer-bound (W = 0, I = O(n_l + z_l) per level), not
        a flop roofline.

        Work-depth: W/D is high in the SpMV, SpGEMM and dense blocks and low in
        the Gauss-Seidel and aggregation chains.

    Args:
        matrix (torch.Tensor): SPD system matrix, sparse CSR, shape ``(n, n)``.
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
    gauss_seidel = GaussSeidelMemo()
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
        gauss_seidel=gauss_seidel,
        transfers=TransferOperatorMemo(),
        setup_cycle=gs_setup_cycle(gauss_seidel, trial_sweeps),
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
    """Adaptive smoothed-aggregation AMG preconditioner (alpha-SA), sparse-CSR sibling.

    Sparse-CSR counterpart of the dense
    ``preconditioners.implementations.amg.adaptive.AdaptiveSAPreconditioner``
    - same preset shape (runs ``adaptive_sa_hierarchy`` in ``setup()``,
    wraps the resulting fixed hierarchy, overrides ``setup`` to ``_commit`` it),
    same defaults, composed entirely from this package's own sparse-native
    kernels/preconditioners plus the shared, format-agnostic
    ``torchalg.multigrid`` engine.

    Cost:
        Setup:
            ``adaptive_sa_hierarchy`` (its ``W``, ``D``, ``L`` and ``S``), once per matrix, plus the
            solve-time cycle's preparation (``VCycle``'s Setup: one Gauss-Seidel ``prepare`` per
            non-coarsest level, ``L_gs = 89``, ``S_gs = 18`` each, see ``prepare_csr_gauss_seidel``;
            one coarsest pseudo-inverse); it dominates the method's total cost, so ``W = W_aSA +
            W_prep``, ``Q = Q_aSA + Q_prep``, ``D = D_aSA + D_prep``, ``L = L_aSA + L_prep``, ``S =
            S_aSA + S_prep``.

            Complexity: that of ``adaptive_sa_hierarchy`` (the preparation adds
            O(sum_l z_l + c^3) time, O(sum_l z_l + c^2) memory).

            Roofline: W/Q below 1 flop per byte (memory-bound; the aggregation is
            integer-bound, W = 0, not a flop roofline).

            Work-depth: W/D low, as ``adaptive_sa_hierarchy``.
        Apply, per call with ``k`` columns:
            one V(``a``, ``b``) cycle with symmetric Gauss-Seidel smoothing
            (``GaussSeidelSmoother``'s Apply per step), ``N`` levels, per non-coarsest level ``l``:
            ``(a + b)(2z_l + 7n_l) + 3 z_l - n_l + 4 nnz(P_l) + O(n_l)`` flops (``3 z_l`` is the
            residual SpMV plus the post-smoothing ``U x``) and ``5(a + b) + 4`` launches, plus the
            coarsest cached-inverse product ``2c^2``: ``W = sum_l [(a + b)(2z_l + 7n_l) + 3 z_l -
            n_l + 4 nnz(P_l) + O(n_l)] k + 2c^2 k`` (about ``(a + b) C_op + 2 sum_l nnz(P_l) / z_0``
            WU, ``1 WU = 2 z_0 k``), ``L = sum_l [5(a + b) + 4] + 1``, ``S = 0``, and ``D = sum_l
            [(a + b)(lv_f,l + lv_b,l + 3) + 2 (ceil(log2 m_P) + 1)] + ceil(log2 c) + 1``, with
            ``lv_f,l``, ``lv_b,l`` the dependency levels of the level's two triangles. The sweeps'
            recurrence sets the depth; on the CPU a float64 matrix runs the native sweeps. ``Q =
            sum_l [(a + b)(z_l + n_l)(V + w) + 2 nnz(P_l) (V + w) + O((a + b) V n_l k)] + V(c^2 +
            2ck)`` (one matrix read per use, plus the coarse product; unverified).

            Complexity: O(C_op z_0 k) time, O(n_0 k) memory (workspace).

            Roofline: W/Q = ΣW / ΣQ, about 0.15 flops per byte (memory-bound, like
            every sparse sweep).

            Work-depth: W/D = W / D, level-limited by the Gauss-Seidel recurrence and
            sequential over levels.

    Args:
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
            ``None`` selects the sparse ``GaussSeidelSmoother`` (PyAMG
            ``adaptive_sa_solver``'s ``prepostsmoother``; measured fastest overall,
            setup plus solve, against weighted Jacobi at ``1 / rho`` and
            ``(4/3) / rho`` and multicolour Gauss-Seidel).
        n_pre (int): Solve-time pre-smoothing sweeps.
        n_post (int): Solve-time post-smoothing sweeps.
        trial_sweeps (TrialSweeps): Pre- and post-smoothing sweeps of the setup's trial
            cycles, V(1, 1) by default; independent of ``n_pre``/``n_post`` (PyAMG's
            ``prepostsmoother`` sets both at once).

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
        """Store setup hyperparameters; ``setup()`` runs the sparse adaptive algorithm.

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
        """Run the sparse adaptive setup algorithm and build the resulting hierarchy.

        Args:
            matrix (torch.Tensor): SPD system matrix A (n x n), sparse CSR.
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
                candidates from the last ``setup()``.
        """
        if self._result is None:
            raise PreconditionerNotReadyError(
                f"{type(self).__name__}.setup() must be called before the result is available."
            )
        return self._result

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: e.g. ``"alpha-SA(n_levels=3, num_candidates=3,
                coarse_dim=5)"``.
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
            MultigridHierarchy: The sparse adaptive-SA hierarchy.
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
