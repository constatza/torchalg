"""Compatible-relaxation (CR) coarsening kernels for Bootstrap AMG.

The HCR relaxation operator, its convergence-rate estimate and the CR outer loop live in
``torchalg.multigrid.compatible_relaxation``, shared with the sparse tree; this module
supplies the dense independent-set kernel and the cost-documented wrapper that binds it.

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

from torchalg.multigrid.compatible_relaxation import cr_loop, cr_rate, hcr_operator

from ._graph import depth_neighborhood

if TYPE_CHECKING:
    from torchalg.multigrid.protocols import MultigridSmoother

__all__ = ["compatible_relaxation_coarsening", "cr_rate", "hcr_operator"]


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
        ``(n, n)`` adjacency: ``W = 0``, ``I = O(n^2 + (n + e d) log n)`` (one dense
        ``nonzero`` scan, then host steps for the heap of weights, one push per weight
        gain), ``Q = n^2`` (about) bytes for the boolean scan plus ``O(n + e)`` index bytes,
        ``D = n`` (each pick depends on every earlier one), ``L = 8`` and ``S = 4`` on an
        accelerator (the measure, the two masks and the adjacency come to the host once each;
        none on the CPU).

        Complexity: ``O(n^2 + (n + e d) log n)`` time, ``O(n + e)`` host memory.

        Roofline: integer-bound (``W = 0``, ``I = O(n^2 + (n + e d) log n)``); not a flop
        roofline.

        Work-depth: ``W/D = 0``; a sequential host chain.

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
        Gauss-Seidel as the relaxation (per sweep ``W_sw = 6n^2 + 2n``, ``D_sw = 2n + O(log n)``,
        ``L_sw = 6``, see ``PreparedSymmetricGaussSeidel``):
        ``W = (s + 1) nu (W_sw + n) + s n^2 + O(sn)``,
        ``Q = (s + 1) nu V(3n^2 + O(n)) + s n^2`` (about) bytes,
        ``D = (s + 1) nu (D_sw + 1) + s n``, ``L = (s + 1)(nu (L_sw + 1) + 6) + 21s + 13``
        and ``S = 2(s + 1) + 3s + 2``.

        Breakdown: the relaxation is prepared once (``4Vn^2`` bytes, 2 host syncs); each of
        the ``s + 1`` ``cr_rate`` calls runs ``nu`` sweeps with a coarse-point projection after
        each, two norms and two host reads; each stage adds the candidate test and one
        ``_independent_set_of`` (``n^2`` scan, depth ``n``, three host reads on an
        accelerator). The ``s n^2`` term of the work counts the dense scan of each independent
        set, which is index work (``I``).

        Complexity: ``O(s nu n^2)`` time, ``O(n^2)`` memory (the prepared relaxation and
        the adjacency).

        Roofline: ``W/Q`` is about 0.25 flops per byte (memory-bound: the sweeps move
        ``3 V n^2`` bytes for ``6 n^2`` flops); the independent sets are integer-bound.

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
    return cr_loop(
        matrix,
        relaxation,
        independent_set=_independent_set_of,
        nu=nu,
        delta=delta,
        initial_coarse=initial_coarse,
        draw=draw,
        max_iterations=max_iterations,
        guidance_graph=guidance_graph,
    )
