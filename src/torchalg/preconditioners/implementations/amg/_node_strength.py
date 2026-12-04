"""Symmetric strength of connection on a (possibly block) node graph.

Port of PyAMG's ``symmetric_strength_of_connection``: ``j`` is strongly
connected to ``i`` when ``|a_ij|^2 >= theta^2 |a_ii| |a_jj|`` (stored,
i.e. non-zero, entries only). For a matrix with several dofs per node
(PyAMG's BSR levels) the node matrix holds the Frobenius norm of each block.
With ``theta = 0`` every non-zero coupling is strong - PyAMG's default.

References:
    - Vanek, P., Mandel, J., & Brezina, M. (1996). Algebraic multigrid by
      smoothed aggregation for second and fourth order elliptic problems.
      Computing, 56(3), 179-196 (the strong-coupling neighborhood
      ``|a_ij| >= theta sqrt(a_ii a_jj)`` this test squares).
    - PyAMG 5.3.0, ``pyamg/strength.py`` and
      ``pyamg/amg_core/smoothed_aggregation.h``
      (``symmetric_strength_of_connection``).
"""

from __future__ import annotations

import torch


def node_strength(matrix: torch.Tensor, dofs_per_node: int, theta: float) -> torch.Tensor:
    """Boolean strong-connection graph between nodes (diagonal excluded).

    Cost:
        ``n = n_dofs``, ``n_nodes = n / dofs_per_node``, ``V = 8`` bytes. Scalar case:
        ``W = 4 n^2`` (``abs``, square, the outer product with the diagonal, compare), ideal
        ``Q = V n^2 + n^2`` (read ``A``, write the boolean graph), ``D = 1``, ``L = O(1)``,
        ``S = 0``. Block case adds ``2 n^2`` flops (square and block sum) and a
        ``sqrt`` per node pair. executed: about six ``V n_nodes^2`` temporaries, so ``Q`` is
        several times the ideal.

        Complexity: ``O(n^2)`` time, ``O(n_nodes^2)`` memory.

        Roofline: ``W/Q = 0.44`` flops per byte (memory-bound).

        Work-depth: ``W/D = 4 n^2`` (scalar case; parallel, elementwise).

    Args:
        matrix (torch.Tensor): Dense matrix, shape ``(n_dofs, n_dofs)``.
        dofs_per_node (int): Block size (1 for a scalar matrix).
        theta (float): Strength threshold, at least 0.

    Returns:
        torch.Tensor: Boolean ``(n_nodes, n_nodes)`` strength matrix.

    Raises:
        ValueError: If ``theta`` is negative.
    """
    if theta < 0:
        raise ValueError("expected a positive theta")
    n_nodes = matrix.shape[0] // dofs_per_node
    node = (
        matrix.abs()
        if dofs_per_node == 1
        else torch.sqrt(
            (matrix.reshape(n_nodes, dofs_per_node, n_nodes, dofs_per_node) ** 2).sum((1, 3))
        )
    )
    diagonal = torch.diagonal(node)
    strong = (node**2 >= theta**2 * diagonal.unsqueeze(1) * diagonal.unsqueeze(0)) & (node != 0)
    strong.fill_diagonal_(False)
    return strong
