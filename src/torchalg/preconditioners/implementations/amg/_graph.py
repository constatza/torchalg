"""Device-resident graph kernels shared by AMG setup algorithms.

References:
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). An algebraic
      distances measure of AMG strength of connection. arXiv:1106.5990.
      Cited as [AD11]: eq. 4.2 (the depth-``d`` neighborhood
      ``V_i := {j : (A^d)_ij != 0}`` that ``depth_neighborhood`` computes).
"""

from __future__ import annotations

from collections.abc import Callable

import torch

type NeighborhoodOf = Callable[[torch.Tensor, int], torch.Tensor]
"""``(matrix, depth) -> boolean neighborhood``: ``depth_neighborhood`` or its memo."""


def depth_neighborhood(matrix: torch.Tensor, depth: int) -> torch.Tensor:
    """Boolean off-diagonal adjacency of ``matrix`` raised to ``depth``.

    Cost:
        ``W = 2 (d - 1) n^3 + O(d n^2)`` (``d - 1`` dense ``float32`` products of the
        adjacency with itself, plus the elementwise masks), ``Q = O(d V_32 n^2)`` with
        ``V_32 = 4`` bytes (each product reads two converted ``n^2`` operands and writes one),
        ``D = (d - 1)(ceil(log2 n) + 1) + 1``, ``L = O(d)``, ``S = 0``.

        Complexity: ``O(d n^3)`` time, ``O(n^2)`` memory.

        Roofline: ``W/Q = n / 6`` flops per byte for ``d >= 2`` (compute-bound at large
        ``n``); ``d = 1`` is elementwise and memory-bound.

        Work-depth: ``W/D = 2 n^3 / (ceil(log2 n) + 1)`` (parallel; GEMM).

    Args:
        matrix (torch.Tensor): Dense matrix ``A``, shape ``(n, n)``.
        depth (int): Search depth ``d``, ``>= 1``.

    Returns:
        torch.Tensor: Boolean neighborhood matrix, shape ``(n, n)``.
    """
    n = matrix.shape[0]
    off_diagonal = ~torch.eye(n, dtype=torch.bool, device=matrix.device)
    adjacency = (matrix != 0) & off_diagonal
    reachable = adjacency
    for _ in range(depth - 1):
        reachable = (reachable.to(torch.float32) @ adjacency.to(torch.float32)) > 0
    return reachable & off_diagonal


class NeighborhoodMemo:
    """``depth_neighborhood`` memoized per matrix object and depth, for one setup run.

    Every bootstrap pass revisits the finest matrix, whose neighborhoods depend
    on ``A`` alone, so they are evaluated once per run instead of once per pass.
    Holds the matrices (and their ``(n, n)`` boolean results) alive, so it must
    not outlive the run, and a memoized matrix must not be mutated in place.
    """

    def __init__(self) -> None:
        """Start empty."""
        self._entries: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def __call__(self, matrix: torch.Tensor, depth: int) -> torch.Tensor:
        """Return the neighborhood of ``matrix`` at ``depth``, evaluating it on first use.

        Cost:
            First use: one ``depth_neighborhood``. Later uses: ``W = 0``, ``Q = 0``, ``D = 0``,
            ``L = 0``, ``S = 0`` (a dictionary lookup).

            Complexity: ``O(d n^3)`` time on a miss, ``O(1)`` on a hit; ``O(n^2)`` memory
            per cached entry.

            Roofline: as ``depth_neighborhood`` on a miss; none on a hit (no work).

            Work-depth: as ``depth_neighborhood`` on a miss.

        Args:
            matrix (torch.Tensor): Dense matrix ``A``, shape ``(n, n)``.
            depth (int): Search depth ``d``, ``>= 1``.

        Returns:
            torch.Tensor: Boolean neighborhood matrix, shared by later calls.
        """
        key = (id(matrix), depth)
        entry = self._entries.get(key)
        if entry is None:
            # ``matrix`` is stored beside its result so its id cannot be recycled.
            entry = (matrix, depth_neighborhood(matrix, depth))
            self._entries[key] = entry
        return entry[1]
