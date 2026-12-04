"""Compatible-relaxation (CR) coarsening kernels for Bootstrap AMG, sparse-CSR sibling.

Sparse-CSR counterpart of
``preconditioners.implementations.amg._compatible_relaxation`` (dense; kept
unmodified for comparison).
Same algorithm, separate implementation, tested against the dense result: the
sparse tree never imports the dense tree (enforced by ``tach.toml``).

``hcr_operator``, ``cr_rate`` and the outer loop (``cr_loop``) are shared with the dense
tree in ``torchalg.multigrid.compatible_relaxation``; this module supplies the one
format-specific kernel, ``_independent_set_of``, and the cost-documented
``compatible_relaxation_coarsening`` wrapper that binds it.

``_independent_set_of``'s only real change from the dense version: a sparse
CSR ``guidance_graph``/``matrix`` graph can't be row-indexed with
``adjacency[i]`` the way a dense boolean ``(n, n)`` tensor can - row ``i``'s
neighbor list is read directly from CSR's own ``crow_indices()``/
``col_indices()`` slice instead, which is *simpler* than the dense boolean-
row-AND it replaces, not more complex. The default adjacency (when no
``guidance_graph`` is given) uses ``kernels.depth_neighborhood
.sparse_depth_neighborhood(matrix, 1)`` instead of dense ``depth_neighborhood``.
The greedy MIS loop is inherently host-sequential (each pick invalidates neighbors for
every later pick); the sparse version's value is avoiding an ``O(n^2)`` dense adjacency,
not a parallel win.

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

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from torchalg.multigrid.compatible_relaxation import cr_loop, cr_rate, hcr_operator
from torchalg.sparse.kernels.depth_neighborhood import sparse_depth_neighborhood
from torchalg.utils import native

if TYPE_CHECKING:
    from torchalg.multigrid.protocols import MultigridSmoother

__all__ = ["compatible_relaxation_coarsening", "cr_rate", "hcr_operator"]

# TODO(parallel-algorithm): Evaluate a separate heavy-edge-matching coarsening
# strategy for a tensor-parallel Bootstrap-AMG setup path. It must not be
# presented as a parallel implementation of compatible relaxation: matching
# changes the outer coarsening algorithm and requires independent quality and
# convergence benchmarks. Ganesan and Shah, "SParSH-AMG: A library for hybrid
# CPU-GPU algebraic multigrid and preconditioned iterative methods,"
# arXiv:2007.00056, https://arxiv.org/abs/2007.00056.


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
    no weight. Given the same relaxed error, the selection equals PyAMG's ``amg_core.cr_helper``,
    the reference implementation of [BF10] step 3.1f, at every stage of PyAMG's ``CR`` loop.

    The adjacency is ``guidance_graph`` when given (e.g. the algebraic-distance-guided
    strength graph ``M_d``, [AD11] eq. 4.4, which ``BAMGCoarsening`` wires in), else
    ``sparse_depth_neighborhood(matrix, 1)``. Only row ``i`` is read, so the graph is treated
    as undirected; callers passing a directional graph must symmetrize it themselves.

    Cost:
        A graph step, per call, ``a = nnz(adjacency)``, ``d`` the largest degree:
        ``W = 0``, ``I = O((n + a d) log n)`` (the initial weights, then one heap push
        per weight gain), ``D = n`` (each pick depends on every earlier one),
        ``Q = O(a w + n V)`` for the host copies, ``L = 0`` (host extension call, no
        torch dispatch beyond the copies) and ``S = O(1)`` (one bulk copy per array, no
        per-node read). The walk runs in the Rust extension over those host arrays on
        every device.

        Complexity: O((n + a d) log n) time, O(n + a) memory.

        Roofline: integer-bound (W = 0, I = O((n + a d) log n)); not a flop
        roofline.

        Work-depth: I/D = O((1 + a d / n) log n), sequential: essentially no
        parallelism, the step is host-bound at any size.

    Args:
        candidates (torch.Tensor): Boolean mask, shape ``(n,)``, the eligible node set
            ``Z``, a subset of ``fine``.
        matrix (torch.Tensor): Sparse CSR graph source; ignored in favor of
            ``guidance_graph`` when the latter is given.
        measure (torch.Tensor): Candidate measure ``sigma_i``, shape ``(n,)``.
        fine (torch.Tensor): Boolean mask, shape ``(n,)``, the current fine points ``F``.
        guidance_graph (torch.Tensor | None): Sparse CSR boolean adjacency, shape
            ``(n, n)``, overriding ``matrix``'s own graph; ``None`` keeps the default
            matrix-graph behavior.

    Returns:
        torch.Tensor: Boolean mask, shape ``(n,)``, the selected independent subset of
        ``candidates``.
    """
    device = matrix.device
    adjacency = (
        guidance_graph if guidance_graph is not None else sparse_depth_neighborhood(matrix, 1)
    )
    # integer-only sequential walk: runs on the host on every device (docs/rust-native.md section 2)
    adjacency_cpu = adjacency.cpu()
    selected = native.independent_set(
        measure.to(dtype=torch.float64, device="cpu"),
        candidates.cpu(),
        fine.cpu(),
        adjacency_cpu.crow_indices(),
        adjacency_cpu.col_indices(),
    )
    return selected.to(device)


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

    Cost:
        With ``s`` stages (data dependent: the loop stops when ``rho_f`` reaches ``delta``), ``nu``
        smoother sweeps per stage, ``W_sweep``, ``D_sweep`` and ``L_sweep`` the cost of one smoother
        sweep on ``matrix``, and one more ``cr_rate`` before the loop: ``W = (s + 1)(nu W_sweep +
        O(n))``, ``Q = (s + 1)(nu Q_sweep + O(Vn))`` (the smoother's bytes), ``D = (s + 1) nu
        D_sweep + s n`` (the ``s n`` from the sequential independent set), ``L = (s + 1)(nu L_sweep
        + 15) + 9s + 1`` (measured ``54s + 46`` with the Gauss-Seidel ``L_sweep = 6`` and ``nu =
        5``) and ``S = 2(s + 1) + O(s)`` (measured ``2s + 2`` on CPU, where the set's ``.cpu()`` and
        ``tolist`` copies dispatch nothing).

        Breakdown: Each stage is ``nu`` smoother sweeps (``cr_rate``), two norms with two device
        reads (the zero-start test and the rate), and one ``_independent_set_of``, whose host copies
        add ``O(1)`` reads. The depth is dominated by the host-sequential set when ``D_sweep`` is
        small, so the step does not speed up with workers; it is graph work (``I = O(s (n log n +
        nnz))``) besides the sweeps' flops.

        Complexity: O(s (nu z + n log n)) time, O(n) memory beyond the smoother.

        Roofline: W/Q is that of the smoother, about 0.15 flops per byte
        (memory-bound); the independent set is integer-bound (W = 0,
        I = O(s (n log n + nnz))), not a flop roofline.

        Work-depth: W/D = (s + 1) nu W_sweep / ((s + 1) nu D_sweep + s n), low:
        the host-sequential set dominates ``D``.

    Args:
        matrix (torch.Tensor): Sparse CSR system matrix ``A``, shape
            ``(n, n)``.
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
        guidance_graph (torch.Tensor | None): Sparse CSR boolean adjacency,
            shape ``(n, n)``, overriding ``matrix``'s own graph as the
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
