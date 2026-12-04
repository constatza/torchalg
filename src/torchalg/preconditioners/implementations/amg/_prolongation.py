"""Jacobi prolongator smoothing and the alpha-SA bridging prolongator.

References:
    - PyAMG 5.3.0, ``pyamg/aggregation/smooth.py``
      (``jacobi_prolongation_smoother``, ``weighting='diagonal'``,
      ``degree=1``) and ``pyamg/aggregation/adaptive.py`` (``make_bridge``).
    - Brezina, Falgout, MacLachlan, Manteuffel, McCormick & Ruge (2005).
      Adaptive smoothed aggregation (alpha-SA) multigrid. SIAM Review, 47(2),
      317-346.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from ._jacobi_omega import scaled_by_inverse_diagonal


def jacobi_prolongation(
    matrix: torch.Tensor,
    tentative: torch.Tensor,
    omega: float,
    spectral_radius: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Smooth ``tentative`` once: ``P = T - (omega / rho(D^-1 S)) D^-1 S T``.

    ``D^-1`` has zeros where the diagonal of ``S`` is zero (PyAMG's
    ``get_diagonal(inv=True)``).

    Cost:
        ``n_c`` coarse columns, ``rho`` estimated by the injected callable (the dense
        Arnoldi estimate costs ``P (2 n^2 m + O(n m^2))``), ``V = 8`` bytes:
        ``W = n^2 + n + 2 n^2 n_c + 2 n n_c`` plus the estimate (the scaling ``D^-1 S``, one
        product with ``T``, a scale and a subtract),
        ``Q = V (3 n^2 + 3 n n_c)`` plus the estimate's, ``D = ceil(log2 n) + 3`` plus the
        estimate's, ``L = O(1)`` plus the estimate's, ``S = 0`` plus the estimate's.

        Complexity: ``O(n^2 n_c)`` time plus the estimate, ``O(n^2)`` memory (the scaled
        matrix).

        Roofline: ``W/Q`` is about ``n_c / 12`` flops per byte (memory-bound for small
        ``n_c``, compute-bound above the machine balance).

        Work-depth: ``W/D = 2 n^2 n_c / (ceil(log2 n) + 3)`` (parallel; one GEMM).

    Args:
        matrix (torch.Tensor): System matrix ``S = A`` on this level.
        tentative (torch.Tensor): Tentative prolongator ``T``.
        omega (float): Nominal damping (PyAMG's default is 4/3).
        spectral_radius (Callable[[torch.Tensor], torch.Tensor]): Estimator
            of ``rho`` applied to ``D^-1 S``, returning a 0-d tensor.

    Returns:
        torch.Tensor: Smoothed prolongator, same shape as ``tentative``.
    """
    scaled = scaled_by_inverse_diagonal(matrix)
    damping = omega / spectral_radius(scaled)
    # Scale the (n, n_coarse) product, not the (n, n) matrix: same value, one fewer n^2 temporary.
    return tentative - damping * (scaled @ tentative)


def make_bridge(tentative: torch.Tensor, dofs_per_node: int) -> torch.Tensor:
    """Extend ``T`` by one always-zero dof per node (the new candidate's dof).

    Cost:
        ``V = 8`` bytes: ``W = 0``, ``Q = V n (K + 2) n_c / K`` (zero fill of the extended
        matrix, one copy of ``T``; ``n = n_nodes K``, ``K = dofs_per_node``, ``n_c`` coarse
        columns), ``D = 1``, ``L = O(1)``, ``S = 0``.

        Complexity: ``O(n n_c)`` time and memory.

        Roofline: no flops (``W = 0``); a copy bound by ``Q`` bytes.

        Work-depth: ``W/D = 0``; parallel copy.

    Args:
        tentative (torch.Tensor): ``T``, shape ``(n_nodes * dofs_per_node, n_coarse)``.
        dofs_per_node (int): Current dofs per node ``K``.

    Returns:
        torch.Tensor: Bridge of shape ``(n_nodes * (K + 1), n_coarse)`` whose
            new (last) dof rows are zero.
    """
    n_nodes = tentative.shape[0] // dofs_per_node
    bridge = torch.zeros(
        n_nodes,
        dofs_per_node + 1,
        tentative.shape[1],
        dtype=tentative.dtype,
        device=tentative.device,
    )
    bridge[:, :-1, :] = tentative.reshape(n_nodes, dofs_per_node, tentative.shape[1])
    return bridge.reshape(n_nodes * (dofs_per_node + 1), tentative.shape[1])
