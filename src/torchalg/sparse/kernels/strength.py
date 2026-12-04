"""Sparse-native strength-of-connection kernel for SA-AMG coarsening.

Companion to the dense
``preconditioners.implementations.amg._aggregation.strength_of_connection``
(kept unmodified for comparison; strength of connection and aggregation are
sparse-native too, so the fine-grid matrix is never densified):
``strength_of_connection`` only ever touches ``A``'s own existing nonzero
entries (no multi-hop neighborhood, no fill-in), so a sparse version is a
pure vectorized gather/compare over CSR's flat arrays - O(nnz), no ``(n,
n)`` dense intermediate, no Python loop. A leaf primitive - no standalone
breakdown/convergence story of its own, consumed by the SA-AMG algorithm in
``torchalg.sparse.preconditioners.amg.aggregation``.

References:
    - Vanek, P., Mandel, J., & Brezina, M. (1996). Algebraic multigrid by
      smoothed aggregation for second and fourth order elliptic problems.
      Computing, 56(3), 179-196.
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). An algebraic
      distances measure of AMG strength of connection. arXiv:1106.5990.
      Cited as [AD11]: eq. 4.4 (the pruned strength graph ``M_d`` built by
      ``sparse_strength_graph``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import torch

from torchalg.execution import dispatch
from torchalg.utils import native
from torchalg.utils.numerics import ZERO_PIVOT_TOL

from .diagonal import sparse_diagonal
from .row_max import sparse_row_max
from .triangular import _expand_row_index, _require_csr


def _torch_strength_of_connection(matrix: torch.Tensor, theta: float) -> torch.Tensor:
    """Build a sparse strength-of-connection graph from a sparse CSR matrix.

    Entry (i, j) is strong if ``|a_ij| >= theta * sqrt(|a_ii| * |a_jj|)`` -
    the same Cauchy-Schwarz measure as the dense
    ``_aggregation.strength_of_connection`` - restricted to ``matrix``'s
    already-stored nonzero entries (never a candidate pair outside that
    pattern) and diagonal entries excluded.

    Args:
        matrix (torch.Tensor): Sparse CSR fine-grid matrix, shape ``(n, n)``.
        theta (float): Strength-of-connection threshold theta in (0, 1).

    Returns:
        torch.Tensor: Sparse CSR boolean strength matrix, shape ``(n, n)``.
    """
    n = matrix.shape[0]
    crow = matrix.crow_indices()
    col = matrix.col_indices()
    values = matrix.values()

    diag = sparse_diagonal(matrix).abs()
    diag_safe = torch.where(diag > ZERO_PIVOT_TOL, diag, torch.ones_like(diag))

    row_nnz = crow[1:] - crow[:-1]
    row_index = torch.repeat_interleave(torch.arange(n, device=matrix.device), row_nnz)

    normalizer = torch.sqrt(diag_safe[row_index] * diag_safe[col])
    strengths = values.abs() / normalizer
    keep = (strengths >= theta) & (row_index != col) & (values != 0)

    kept_row = row_index[keep]
    kept_col = col[keep]
    new_crow = torch.zeros(n + 1, dtype=torch.long, device=matrix.device)
    new_crow[1:] = torch.cumsum(torch.bincount(kept_row, minlength=n), dim=0)

    return torch.sparse_csr_tensor(
        new_crow,
        kept_col,
        torch.ones_like(kept_col, dtype=torch.bool),
        size=(n, n),
        check_invariants=False,
    )


@native.unless_eligible(_torch_strength_of_connection)
def _native_strength_of_connection(matrix: torch.Tensor, theta: float) -> torch.Tensor:
    """Strength graph through the Rust extension; torch path for float32."""
    n = matrix.shape[0]
    crow, col = native.strength_of_connection(
        matrix.crow_indices(), matrix.col_indices(), matrix.values(), n, theta
    )
    return torch.sparse_csr_tensor(
        crow, col, torch.ones_like(col, dtype=torch.bool), size=(n, n), check_invariants=False
    )


type StrengthBuilder = Callable[[torch.Tensor, float], torch.Tensor]
"""Strength graph of a sparse CSR matrix for a threshold."""

STRENGTH_BY_DEVICE: Mapping[str, StrengthBuilder] = MappingProxyType(
    {"cpu": _native_strength_of_connection}
)
"""Device type to strength-of-connection builder; unlisted devices run the torch path.

CPU runs the Rust extension for float64 values and the torch path
otherwise; an accelerator keeps the vectorized gather and compare."""


def sparse_strength_of_connection(matrix: torch.Tensor, theta: float) -> torch.Tensor:
    """Build a sparse strength-of-connection graph from a sparse CSR matrix.

    Entry (i, j) is strong if ``|a_ij| >= theta * sqrt(|a_ii| * |a_jj|)``,
    restricted to ``matrix``'s stored nonzeros with the diagonal excluded; the CPU
    runs the Rust extension (same expression order as the torch path), see
    ``_torch_strength_of_connection``.

    Cost:
        ``W = 0``, ``I = O(z)``, ``Q = z (V + w) + 2 (n + 1) w + n V + z_s w``, ``D = z``, ``L =
        1``, ``S = 0`` on the CPU extension (one sequential pass, float64), with ``z = nnz`` and
        ``z_s`` the strong entries kept. The threshold test is about ``3 z`` flops (a product, a
        square and a compare per entry), counted in ``I``.

        Breakdown: Torch path (accelerator, float32): ``D = ceil(log2 z) + 8``, ``L = 25``
        (unverified), ``S = 4`` (``repeat_interleave`` count, two boolean-mask compactions,
        ``bincount``) and ``Q`` about three times larger (temporaries).

        Complexity: ``O(z)`` time, ``O(n + z_s)`` memory (``O(z)`` workspace in torch).

        Roofline: integer-bound (``W = 0``, ``I = O(z)``); not a flop roofline.

        Work-depth: ``I/D`` is about 1 on the CPU extension (sequential) and
        ``z / (ceil(log2 z) + 8)`` on the torch path (parallel).

    Args:
        matrix (torch.Tensor): Sparse CSR fine-grid matrix, shape ``(n, n)``.
        theta (float): Strength-of-connection threshold theta in (0, 1).

    Returns:
        torch.Tensor: Sparse CSR boolean strength matrix, shape ``(n, n)``.
    """
    return dispatch(STRENGTH_BY_DEVICE, matrix.device, _torch_strength_of_connection)(matrix, theta)


def sparse_strength_graph(
    distance: torch.Tensor, fine_mask: torch.Tensor, theta_ad: float = 0.5
) -> torch.Tensor:
    """Prune a sparse algebraic-distance matrix into the strength graph ``M_d`` ([AD11] eq. 4.4).

    Sparse-CSR sibling of
    ``preconditioners.implementations.amg._algebraic_distance.strength_graph``:
    entry ``(i, j)`` is kept iff both ``i`` and ``j`` are fine points
    (``fine_mask[i] == fine_mask[j] == True``) and ``distance``'s stored
    value there exceeds ``theta_ad`` times row ``i``'s strongest connection
    to any node - evaluated only at ``distance``'s already-stored pattern
    positions, via ``sparse_row_max`` for the per-row threshold instead of
    a dense ``distance.max(dim=1)``.

    Cost:
        ``W = 0``, ``I = O(z)``, ``Q = z (V + w) + 2 (n + 1) w + n V + 2 z_s w``, ``D = ceil(log2 z)
        + 8``, ``L = 18`` (unverified), ``S = 3`` (two boolean-mask compactions and the
        ``bincount``), with ``z = nnz(distance)`` and ``z_s`` the entries kept.

        Breakdown: The threshold test is ``2 z`` flops (a product and a compare per entry), counted
        in ``I``; ``sparse_row_max`` adds ``W = z``.

        Complexity: ``O(z)`` time, ``O(z)`` memory.

        Roofline: integer-bound (``W = 0``, ``I = O(z)``); not a flop roofline.

        Work-depth: ``I/D = z / (ceil(log2 z) + 8)`` (parallel: edges are independent).

    Args:
        distance (torch.Tensor): Sparse CSR algebraic-distance matrix ``r``
            (as returned by ``kernels.algebraic_distance.
            sparse_algebraic_distance``), shape ``(n, n)``.
        fine_mask (torch.Tensor): Boolean mask, shape ``(n,)``, ``True`` at
            ``F``-points.
        theta_ad (float): Strength threshold theta_ad in (0, 1) (paper
            default ``0.5``).

    Returns:
        torch.Tensor: Sparse CSR boolean strength graph, shape ``(n, n)``.

    Raises:
        ValueError: If ``distance`` is not sparse CSR.
    """
    _require_csr(distance, "sparse_strength_graph")
    n = distance.shape[0]
    row = _expand_row_index(distance)
    col = distance.col_indices()
    values = distance.values()

    strongest = sparse_row_max(distance)
    keep = (values > theta_ad * strongest[row]) & fine_mask[row] & fine_mask[col]

    kept_row = row[keep]
    kept_col = col[keep]
    crow = torch.zeros(n + 1, dtype=torch.long, device=distance.device)
    crow[1:] = torch.cumsum(torch.bincount(kept_row, minlength=n), dim=0)

    return torch.sparse_csr_tensor(
        crow,
        kept_col,
        torch.ones_like(kept_col, dtype=torch.bool),
        size=(n, n),
        check_invariants=False,
    )
