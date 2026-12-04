"""Compatible-relaxation (CR) coarsening kernels for Bootstrap AMG.

Pure functions with no coarsening-strategy state, following the module
style of ``_aggregation.py``: the HCR relaxation operator, its
convergence-rate estimate, and the CR coarsening outer loop, each a
transcription of one piece of [AD11]'s compatible-relaxation coarsening.

Transcribed directly from the primary papers below, not a secondary summary;
every equation number cited refers to the paper it is listed under.

References:
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). An algebraic
      distances measure of AMG strength of connection. arXiv:1106.5990.
      Cited as [AD11]: eq. 3.3 (F-relaxation operator), eq. 3.4 (asymptotic
      rate, "for any norm"), Remark 4.2 (candidate-set measure sigma_i), Algorithm 1
      (the CR coarsening outer loop).
    - Brandt, Brannick, Kahl, Livshits (2014). Bootstrap Algebraic
      Multigrid: status report, open problems, and outlook. arXiv:1406.1819.
      Cited as [STATUS14]: Algorithm 2.1, verbatim with [AD11] Algorithm 1.
    - Brannick, J. J., & Falgout, R. D. (2010). Compatible relaxation and
      coarsening in algebraic multigrid. SIAM J. Sci. Comput. 32(3),
      1393-1416. Cited as [BF10]: eq. 3.3 (the CR rate as the ratio of the last
      two iterates), Algorithm 3.1, steps 3.1d-3.1f (the candidate weighting of
      the independent set).
"""

from __future__ import annotations

import heapq
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from ._graph import depth_neighborhood

if TYPE_CHECKING:
    from .protocols import MultigridSmoother, PreparedSmoother


def hcr_operator(
    matrix: torch.Tensor,
    coarse_mask: torch.Tensor,
    relaxation: PreparedSmoother,
    sweeps: int,
    start: torch.Tensor | None = None,
) -> torch.Tensor:
    """F-relaxation form of compatible relaxation on ``A x = 0`` ([AD11] eq. 3.3).

    Applies ``relaxation`` (already bound to ``matrix``) one sweep at a time,
    projecting the coarse-marked entries to zero after every sweep.

    This is a **deliberate approximation of** ``E_ff = I - M_ff^{-1} B_ff``,
    not an exact reproduction of it, and it is the form the reference
    implementation uses. With a sequential relaxation such as
    ``GaussSeidelSmoother`` (symmetric Gauss-Seidel updates rows one at a
    time within a sweep), later F-rows consume C-row values that were
    nonzero *during* the sweep; the zeroing only takes effect afterwards, so
    the coarse variables are not truly held fixed throughout. The true
    ``E_ff`` would require an F-only relaxation -
    ``_relaxation.prepare_symmetric_gauss_seidel(matrix, rows=fine_indices)``, as
    ``adaptive.py`` uses. ``tests/.../test_compatible_relaxation.py``
    quantifies the gap (its N=16 1D-Poisson worked example measures
    ``rho ~= 0.516`` where a true F-relaxation would give the brief's
    ``rho < 0.5``); the resulting rate is still a usable CR diagnostic,
    which is all ``cr_rate``/``compatible_relaxation_coarsening`` need.

    Args:
        matrix (torch.Tensor): System matrix ``A``, shape ``(n, n)``.
        coarse_mask (torch.Tensor): Boolean mask, shape ``(n,)``, ``True`` at
            ``C``-points.
        relaxation (PreparedSmoother): Smoother prepared for ``matrix``
            (e.g. ``GaussSeidelSmoother().prepare(matrix)``).
        sweeps (int): Number of relaxation sweeps.
        start (torch.Tensor | None): Initial iterate, shape ``(n,)``; a
            uniform ``[0, 1)`` random vector on ``matrix``'s dtype/device if
            ``None``.

    Returns:
        torch.Tensor: The relaxed error vector ``e``, shape ``(n,)``, exactly
        zero at every coarse-marked entry.
    """
    n = matrix.shape[0]
    zero_rhs = torch.zeros(n, dtype=matrix.dtype, device=matrix.device)
    x = start if start is not None else torch.rand(n, dtype=matrix.dtype, device=matrix.device)
    x = x.masked_fill(coarse_mask, 0.0)
    for _ in range(sweeps):
        x = relaxation.smooth(zero_rhs, x, 1).masked_fill(coarse_mask, 0.0)
    return x


def cr_rate(
    matrix: torch.Tensor,
    coarse_mask: torch.Tensor,
    relaxation: PreparedSmoother,
    sweeps: int,
    draw: Callable[[int], torch.Tensor],
) -> tuple[float, torch.Tensor]:
    """Estimate the HCR asymptotic convergence rate rho_f ([BF10] eq. 3.3).

    Runs ``hcr_operator`` for ``sweeps`` sweeps from a random start drawn via
    ``draw`` and returns ``rho_f = ||e^sweeps|| / ||e^(sweeps-1)||``, the ratio
    of the last two iterates ([BF10] eq. 3.3). Both this ratio and the [AD11]
    eq. 3.4 root form ``(||e^sweeps|| / ||e^0||)^(1/sweeps)`` tend to the
    spectral radius ``rho(E_f)``, but the root form averages in the transient
    of the first sweeps from the random start. On a symmetrically scaled
    ``D A D`` with ``D`` spread over 1e-2..1e2 that first Euclidean step grows
    the error (the start is uniform in the scaled unknowns, the smoothed error
    is not), the root form exceeds one, and every point becomes coarse; the
    last-step ratio stays below one there.

    An all-coarse mask leaves no F-variables at all, so ``e^(sweeps-1)`` is
    exactly zero and the ratio is ``0/0``. That case returns ``rho_f = 0.0``
    explicitly - CR has nothing left to converge, which is perfect
    convergence, not an undefined quantity. (It is stated rather than left
    to floating point: ``0/0`` is ``NaN``, and callers such as
    ``compatible_relaxation_coarsening``'s ``while rho_f > delta`` would
    only terminate because ``NaN > delta`` happens to be ``False``.)

    Args:
        matrix (torch.Tensor): System matrix ``A``, shape ``(n, n)``.
        coarse_mask (torch.Tensor): Boolean mask, shape ``(n,)``, ``True`` at
            ``C``-points.
        relaxation (PreparedSmoother): Smoother prepared for ``matrix``.
        sweeps (int): Number of CR sweeps ``nu``.
        draw (Callable[[int], torch.Tensor]): Uniform ``[0, 1)`` random-vector
            source, ``n -> tensor of length n`` (``adaptive.py``'s
            ``_Params.draw`` convention).

    Returns:
        tuple[float, torch.Tensor]: ``(rho_f, e)``, the estimated asymptotic
        rate and the final relaxed error vector (coarse entries exactly
        zero).
    """
    start = (
        draw(matrix.shape[0])
        .to(dtype=matrix.dtype, device=matrix.device)
        .masked_fill(coarse_mask, 0.0)
    )
    previous = hcr_operator(matrix, coarse_mask, relaxation, sweeps - 1, start=start)
    previous_norm = torch.linalg.norm(previous)
    e = hcr_operator(matrix, coarse_mask, relaxation, 1, start=previous)
    if previous_norm == 0.0:
        return 0.0, e
    rho_f = (torch.linalg.norm(e) / previous_norm).item()
    return rho_f, e


def _independent_set_of(
    candidates: torch.Tensor,
    matrix: torch.Tensor,
    measure: torch.Tensor,
    fine: torch.Tensor,
    guidance_graph: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent set of the candidates ``Z``, chosen as in a classical AMG first pass.

    [AD11] Sec. 4.2 passes the strength graph ``M_d`` "to a coloring algorithm, as in the
    classical AMG approach ... where coarse points are selected based on their number of
    strongly connected neighbors", and defers the details to [BF10] Algorithm 3.1, steps
    3.1d-3.1f: each candidate weighs ``|N_i & F| + sigma_i``; the heaviest open candidate
    joins ``C`` (lowest index on ties), its neighbours leave ``Z``, and every open candidate
    next to one of those neighbours gains one. The graph is restricted to the current fine
    points ``F`` ([AD11] eq. 4.4: ``V_M = F``), so an edge to a point already in ``C`` adds
    no weight. With ``C`` empty the selection equals PyAMG's ``amg_core.cr_helper``, the
    reference implementation of [BF10] step 3.1f.

    The adjacency is ``guidance_graph`` when given (e.g. the algebraic-distance-guided
    strength graph ``M_d``, [AD11] eq. 4.4, which ``BAMGCoarsening`` wires in), else
    ``matrix``'s own nonzero off-diagonal pattern, taken from
    ``_algebraic_distance.depth_neighborhood(matrix, 1)`` ([AD11] eq. 4.2 at depth 1).
    Only row ``i`` is read, so the graph is treated as undirected; callers passing a
    directional graph must symmetrize it themselves - ``BAMGCoarsening._coarse_mask`` does.

    Cost:
        ``n`` nodes, ``e`` the edges of the adjacency, ``d`` the largest degree, dense
        ``(n, n)`` adjacency: ``W = n^2`` for the one dense ``nonzero`` scan (comparisons,
        no flops), plus ``O((n + e d) log n)`` host steps for the heap of weights (one push
        per weight gain); ``Q`` about ``n^2`` bytes for the boolean scan plus ``O(n + e)``
        index bytes; ``D = n`` (each pick depends on every earlier one); ``L`` about 8 and
        ``S = 4`` on an accelerator (the measure, the two masks and the adjacency come to the
        host once each; none on the CPU).

    Args:
        candidates (torch.Tensor): Boolean mask, shape ``(n,)``, the eligible node set
            ``Z``, a subset of ``fine``.
        matrix (torch.Tensor): Graph source; a nonzero off-diagonal entry ``(i, j)`` marks
            an edge, shape ``(n, n)``. Ignored in favor of ``guidance_graph`` when given.
        measure (torch.Tensor): Candidate measure ``sigma_i``, shape ``(n,)``.
        fine (torch.Tensor): Boolean mask, shape ``(n,)``, the current fine points ``F``.
        guidance_graph (torch.Tensor | None): Boolean adjacency, shape ``(n, n)``,
            overriding ``matrix``'s own graph; ``None`` keeps the default matrix-graph
            behavior.

    Returns:
        torch.Tensor: Boolean mask, shape ``(n,)``, the selected independent subset of
        ``candidates``.
    """
    n = matrix.shape[0]
    device = matrix.device
    adjacency = guidance_graph if guidance_graph is not None else depth_neighborhood(matrix, 1)
    # The selection is one long dependent chain, so it runs on the host over native Python
    # lists; one bulk scan turns the dense rows into neighbour lists.
    edge_rows, edge_cols = adjacency.cpu().nonzero(as_tuple=True)
    row_start = torch.searchsorted(edge_rows, torch.arange(n + 1)).tolist()
    neighbors = edge_cols.tolist()
    is_fine = fine.cpu().tolist()
    values = measure.to(dtype=torch.float64, device="cpu").tolist()

    def fine_neighbors(i: int) -> list[int]:
        return [j for j in neighbors[row_start[i] : row_start[i + 1]] if is_fine[j]]

    weight = [0.0] * n
    heap: list[tuple[float, int]] = []
    for i, eligible in enumerate(candidates.cpu().tolist()):
        if eligible:
            weight[i] = len(fine_neighbors(i)) + values[i]
            heap.append((-weight[i], i))
    heapq.heapify(heap)
    selected = [False] * n
    while heap:
        negative, i = heapq.heappop(heap)
        # A stale entry: the node closed or gained weight after this push.
        if -negative <= 0.0 or weight[i] != -negative:
            continue
        selected[i] = True
        weight[i] = 0.0
        removed = fine_neighbors(i)
        for j in removed:
            weight[j] = 0.0
        for j in removed:
            for k in fine_neighbors(j):
                if weight[k] != 0.0:
                    weight[k] += 1.0
                    heapq.heappush(heap, (-weight[k], k))
    return torch.tensor(selected, dtype=torch.bool, device=device)


def compatible_relaxation_coarsening(
    matrix: torch.Tensor,
    relaxation: MultigridSmoother,
    *,
    nu: int = 5,
    delta: float = 0.7,
    initial_coarse: torch.Tensor | None = None,
    draw: Callable[[int], torch.Tensor],
    max_iterations: int = 100,
    guidance_graph: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compatible-relaxation coarsening outer loop (Algorithm 2.1, [AD11]/[STATUS14]).

    Grows the coarse set ``C`` from ``initial_coarse`` until the HCR
    convergence rate ``rho_f`` drops to ``delta`` or below: each iteration
    marks candidate points ``i`` whose relative error component ``sigma_i =
    |e_i| / ||e||_inf`` exceeds ``tol = 1 - rho_f`` ([AD11] Remark 4.2), then
    adds a greedy independent set of those candidates (guided by
    ``guidance_graph`` when given, else ``matrix``'s own graph; see
    ``_independent_set_of``) to ``C``.

    Algorithm 2.1 itself has no iteration bound - its ``while rho_f > delta``
    is a mathematical description, not production code. ``max_iterations``
    is a defensive cap this port adds on top of it: without one, a candidate
    set ``Z`` that plateaus (stays empty) before ``rho_f`` reaches ``delta``
    would spin forever re-running ``cr_rate`` on an unchanged ``C``.

    Cost:
        Dense ``(n, n)`` matrix, ``s`` stages (data dependent, at most
        ``max_iterations``), ``nu`` sweeps per ``cr_rate`` call, symmetric
        Gauss-Seidel as the relaxation (``W_sw = 6n^2 + 2n``, ``D_sw = 2n + O(log n)``,
        ``L_sw = 6``, see ``PreparedSymmetricGaussSeidel``). The relaxation is
        prepared once (``Q = 4Vn^2``, ``S = 2``); each of the ``s + 1`` ``cr_rate``
        calls runs ``nu`` sweeps with a coarse-point projection after each, two norms
        and two host reads; each stage adds the candidate test and one
        ``_independent_set_of`` (``n^2`` scan, depth ``n``).
        ``W = (s + 1) nu (W_sw + n) + s n^2 + O(sn)``,
        ``Q`` about ``(s + 1) nu V(3n^2 + O(n)) + s n^2`` bytes,
        ``D = (s + 1) nu (D_sw + 1) + s n``, ``L = (s + 1)(nu (L_sw + 1) + 6) + 21s + 13``
        and ``S = 2(s + 1) + 3s + 2`` (two reads per ``cr_rate``, three per
        independent set on an accelerator, two for the preparation).
        Work-depth: every sweep is a ``2n``-step substitution and every stage a
        ``n``-step host loop, so the coarsening is a sequential chain; ``W/D`` is
        about ``3n``.

    Args:
        matrix (torch.Tensor): System matrix ``A``, shape ``(n, n)``.
        relaxation (MultigridSmoother): Smoother bound to ``matrix`` once here
            and shared by every CR sweep of every stage.
        nu (int): CR sweeps performed per stage (paper default ``nu=5``).
        delta (float): CR stopping tolerance; coarsening halts once
            ``rho_f <= delta`` (paper default ``0.7``).
        initial_coarse (torch.Tensor | None): ``C_0``, boolean mask, shape
            ``(n,)``, ``True`` at initial ``C``-points; ``None`` is the empty
            set (all ``False``).
        draw (Callable[[int], torch.Tensor]): Uniform ``[0, 1)`` random-vector
            source, ``n -> tensor of length n``.
        max_iterations (int): Defensive cap (not part of Algorithm 2.1) on
            the number of outer-loop stages before giving up.
        guidance_graph (torch.Tensor | None): Boolean adjacency, shape
            ``(n, n)``, overriding ``matrix``'s own graph as the
            independent-set guide (e.g. the algebraic-distance strength
            graph ``M_d``); ``None`` keeps the default matrix-graph
            behavior.

    Returns:
        torch.Tensor: Boolean mask, shape ``(n,)``, ``True`` at the final
        ``C``-points.

    Raises:
        RuntimeError: If ``rho_f`` has not reached ``delta`` after
            ``max_iterations`` stages.
    """
    n = matrix.shape[0]
    coarse_mask = (
        initial_coarse.clone()
        if initial_coarse is not None
        else torch.zeros(n, dtype=torch.bool, device=matrix.device)
    )
    prepared = relaxation.prepare(matrix)
    # [AD11] Algorithm 1 runs every CR pass "with constant u0": one draw, reused per stage.
    start = draw(n)
    fixed_start: Callable[[int], torch.Tensor] = lambda _: start
    rho_f, e = cr_rate(matrix, coarse_mask, prepared, nu, fixed_start)
    iterations = 0
    while rho_f > delta:
        if iterations >= max_iterations:
            raise RuntimeError(
                f"compatible_relaxation_coarsening did not converge: "
                f"rho_f={rho_f!r} still above delta={delta!r} after "
                f"max_iterations={max_iterations!r} stages"
            )
        sigma = e.abs() / e.abs().max()
        tol = 1.0 - rho_f
        candidates = ~coarse_mask & (sigma > tol)
        coarse_mask = coarse_mask | _independent_set_of(
            candidates, matrix, sigma, ~coarse_mask, guidance_graph=guidance_graph
        )
        rho_f, e = cr_rate(matrix, coarse_mask, prepared, nu, fixed_start)
        iterations += 1
    return coarse_mask
