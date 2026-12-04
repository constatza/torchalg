"""Sparse-native SA-AMG aggregation algorithm: standard aggregation and prolongation smoothing.

Companion to the dense ``preconditioners.implementations.amg._aggregation``
module (kept unmodified for comparison; strength of connection and aggregation are
sparse-native too, so the fine-grid matrix is never densified):
``standard_aggregation``'s three-pass greedy algorithm is inherently
sequential regardless of storage format (a genuinely new, independent
transcription here, not a port, per the same "new code, not shared code"
precedent this plan uses for IC0 - the only thing sparse storage changes is
how the per-node neighbor lists are built: directly from CSR's row-grouped
``col_indices()``, replacing the dense version's O(n^2) ``torch.nonzero()``
scan.

References:
    - Vanek, P., Mandel, J., & Brezina, M. (1996). Algebraic multigrid by
      smoothed aggregation for second and fourth order elliptic problems.
      Computing, 56(3), 179-196.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import torch

from torchalg.execution import dispatch
from torchalg.sparse.kernels.diagonal import sparse_diagonal
from torchalg.sparse.kernels.rowscale import sparse_row_scale
from torchalg.sparse.kernels.strength import sparse_strength_of_connection
from torchalg.utils import native
from torchalg.utils.numerics import ZERO_PIVOT_TOL

# TODO(parallel-algorithm): Add a distinct MIS-based aggregation coarsening
# strategy for tensor-parallel CPU/GPU setup. Do not vectorize or replace this
# VMB96 three-pass greedy algorithm: a parallel MIS aggregation has different
# selection semantics and must be exposed as a separate coarsening strategy,
# with convergence/operator-complexity validation rather than dense-output
# parity. Brannick et al., "Parallel Unsmoothed Aggregation Algebraic
# Multigrid Algorithms on GPUs," arXiv:1302.2547,
# https://arxiv.org/abs/1302.2547.


def sparse_standard_aggregation(
    strength: torch.Tensor, order: native.NeighborOrder = "sorted"
) -> torch.Tensor:
    """Assign each node to an aggregate via VMB96's three-pass algorithm, sparse input.

    Identical three-pass algorithm to the dense
    ``_aggregation.standard_aggregation`` (see that function's docstring for
    the full description of each pass), run in the native extension over
    CSR's already row-grouped indices instead of scanning a dense boolean
    matrix.

    Pass 2 attaches a node to its *first* already-aggregated neighbour, so the
    result depends on the order of each row's columns. Every strength graph
    torchalg builds stores them ascending, and ``order="sorted"`` (the default)
    requires that canonical order. ``order="stored"`` walks the columns as
    stored, which is what PyAMG's ``standard_aggregation`` does: on a coarse
    level its graph comes from a SciPy sparse product that leaves the columns
    in accumulation order, so PyAMG's coarse aggregates depend on SciPy's
    storage order (``src/torchalg/sparse/README.md``).

    Cost:
        A graph step, ``s = nnz`` of ``strength``: ``W = 0`` and ``I = O(n + s)`` (the
        three passes visit each node and neighbor a constant number of times),
        ``D = 3n + s`` (a pass reads the markers its own earlier picks wrote,
        so each is a sequential recurrence), ``Q = O(s w)`` for the index
        copies to the host and ``8n`` bytes for the int64 result back,
        ``L = 1`` native call (the loop is compiled, no per-node tensor or
        interpreter work) and ``S = 0`` host syncs beyond the index copies. The
        step runs on the host at any device placement.

        Complexity: O(n + s) time, O(n + s) memory.

        Roofline: integer-bound (W = 0, I = O(n + s)); not a flop roofline.

        Work-depth: I/D is about 1, sequential: essentially no parallelism; a
        parallel MIS aggregation is a different algorithm with a different
        hierarchy.

    Args:
        strength (torch.Tensor): Sparse CSR boolean strength-of-connection
            matrix, shape ``(n, n)``. Must be symmetric (as produced by
            ``sparse_strength_of_connection`` on a symmetric matrix), without its
            diagonal.
        order (native.NeighborOrder): The order pass 2 walks each row's neighbours
            in: ``"sorted"`` (ascending, validated) or ``"stored"``.

    Returns:
        torch.Tensor: Long tensor of length n where entry i is the
            aggregate index of node i, or ``-1`` if node i is isolated.
    """
    # integer-only graph work: runs on the host on every device (docs/rust-native.md section 2)
    crow = strength.crow_indices().cpu()
    col = strength.col_indices().cpu()
    aggregate = native.standard_aggregation(crow, col, strength.shape[0], order)
    return aggregate.to(strength.device)


def _torch_strong_aggregation(matrix: torch.Tensor, theta: float) -> torch.Tensor:
    return sparse_standard_aggregation(sparse_strength_of_connection(matrix, theta))


@native.unless_eligible(_torch_strong_aggregation)
def _native_strong_aggregation(matrix: torch.Tensor, theta: float) -> torch.Tensor:
    return native.strength_aggregation(
        matrix.crow_indices(), matrix.col_indices(), matrix.values(), matrix.shape[0], theta
    )


type StrongAggregationBuilder = Callable[[torch.Tensor, float], torch.Tensor]
"""Aggregate index per node of the strength graph of a sparse CSR matrix and a threshold."""

STRONG_AGGREGATION_BY_DEVICE: Mapping[str, StrongAggregationBuilder] = MappingProxyType(
    {"cpu": _native_strong_aggregation}
)
"""Device type to fused strength-and-aggregation; unlisted devices run the torch path.

CPU runs one Rust call for float64 values (the strength graph is never
built) and strength then aggregation in torch otherwise."""


def sparse_strong_aggregation(matrix: torch.Tensor, theta: float) -> torch.Tensor:
    """Aggregate index per node of ``sparse_strength_of_connection(matrix, theta)``.

    Equal to ``sparse_standard_aggregation(sparse_strength_of_connection(matrix,
    theta))``; on the CPU one native call computes both and skips building the
    strength tensor.

    Cost:
        A graph step, ``z = nnz``, ``z_S`` the strong entries: ``W = 0`` (the strength test is a
        comparison, counted in ``I``), ``I = O(z + n + z_S)``, ``Q = z (V + w) + 8n`` (the matrix
        read once, the ``8n``-byte result), ``D = O(z + n)`` (strength and the three aggregation
        passes are host-sequential in one pass, ``3n + z_S`` of it the aggregation), ``L = 1``
        native call and ``S = 0`` beyond the result.

        Complexity: O(z + n) time, O(n + z_S) memory (the torch path builds the
        strength tensor, the native path never does).

        Roofline: integer-bound (W = 0, I = O(z + n)); not a flop roofline.

        Work-depth: I/D is about 1, sequential.

    Args:
        matrix (torch.Tensor): Sparse CSR matrix ``A``, shape ``(n, n)``, symmetric.
        theta (float): Strength-of-connection threshold theta in (0, 1).

    Returns:
        torch.Tensor: Long tensor of length n, the aggregate index of each node, or
            ``-1`` for an isolated node.
    """
    return dispatch(STRONG_AGGREGATION_BY_DEVICE, matrix.device, _torch_strong_aggregation)(
        matrix, theta
    )


def _torch_smoothed_prolongation(
    matrix: torch.Tensor, tentative: torch.Tensor, omega: float | torch.Tensor
) -> torch.Tensor:
    diag = sparse_diagonal(matrix)
    diag_safe = torch.where(
        diag.abs() > ZERO_PIVOT_TOL,
        diag,
        torch.ones_like(diag),
    )
    update = matrix @ tentative
    scaled_update = sparse_row_scale(update, omega / diag_safe).to_sparse_coo()
    # MKL's A @ P0 leaves each row's columns unsorted, yet the COO conversion marks
    # it coalesced, so the subtraction's sorted merge would store a column twice. A
    # fresh COO is not marked coalesced, so coalesce sorts it first.
    sorted_update = torch.sparse_coo_tensor(
        scaled_update.indices(),
        scaled_update.values(),
        scaled_update.shape,
        check_invariants=False,
    ).coalesce()
    # CSR - CSR has no kernel in this torch build ("unsupported tensor
    # layout: SparseCsr"); COO subtraction does, and round-trips losslessly.
    difference = tentative.to_sparse_coo() - sorted_update
    return difference.to_sparse_csr()


@native.unless_eligible(_torch_smoothed_prolongation)
def _native_smoothed_prolongation(
    matrix: torch.Tensor, tentative: torch.Tensor, omega: float | torch.Tensor
) -> torch.Tensor:
    a, p0 = native.csr_operand(matrix), native.csr_operand(tentative)
    tensor_omega = isinstance(omega, torch.Tensor)
    if a is None or p0 is None or (tensor_omega and not native.host_operand(omega)):
        return _torch_smoothed_prolongation(matrix, tentative, omega)
    return native.smoothed_prolongation(a, p0, float(omega), ZERO_PIVOT_TOL)


type SmoothedProlongation = Callable[
    [torch.Tensor, torch.Tensor, float | torch.Tensor], torch.Tensor
]
"""``(A, P0, omega) -> P0 - omega D^-1 A P0`` of sparse CSR operands, as sparse CSR."""

SMOOTHED_PROLONGATION_BY_DEVICE: Mapping[str, SmoothedProlongation] = MappingProxyType(
    {"cpu": _native_smoothed_prolongation}
)
"""Device type to prolongation smoothing; unlisted devices run the torch path.

CPU runs one Rust call for float64 CSR operands whose sizes fit 32-bit
indices (the product ``A P0`` on faer, summed in torch's order, then the row scaling and
the subtraction over the union pattern) and the torch path otherwise."""


def sparse_smoothed_prolongation(
    matrix: torch.Tensor, tentative: torch.Tensor, omega: float | torch.Tensor
) -> torch.Tensor:
    """Apply one Jacobi smoothing step to the tentative prolongation P0, sparse input.

    Computes ``P = (I - omega * D^{-1} A) P0`` (Vanek et al. 1996, Eq. 3.2) -
    identical formula to the dense ``_aggregation.smoothed_prolongation``,
    via sparse-sparse matmul (``A @ P0``) and per-row scaling
    (``sparse_row_scale``) instead of dense broadcasting. Dispatched through
    ``SMOOTHED_PROLONGATION_BY_DEVICE``: on the CPU one native call computes
    the same values. Both paths store each row's columns once, ascending.

    Cost:
        ``z = nnz(A)``, ``z_AP`` the stored entries of ``A P0``, ``z_P`` those of ``P``, ``V = 8``
        bytes, ``w`` the index width; the tentative ``P0`` has one entry per row, so the SpGEMM ``A
        P0`` costs ``2 Σ_{a_ik ≠ 0} nnz(P0_k:) = 2z``: ``W = 2z + z_AP + z_P`` (the product, the row
        scaling, the union subtraction), ``Q = (z + nnz(P0) + 2 z_AP + 2 z_P)(V + w)`` (``A`` and
        ``P0`` read, the product written and read back, ``P`` written), ``D = ceil(log2 (m_A m_P0))
        + 3`` (the SpGEMM row, then two elementwise steps), ``L = 1`` (native call; ``O(1)`` on the
        torch path: COO conversions and a coalesce sort) and ``S = 0`` (native; ``O(1)`` on the
        torch path: the COO sizes).

        Complexity: O(z) time, O(z_P) memory (``z_P <= z_AP + nnz(P0)``).

        Roofline: W/Q = (2z + z_AP + z_P) / (Q), about 0.1 flops per byte
        (memory-bound).

        Work-depth: W/D = W / (ceil(log2 (m_A m_P0)) + 3), large (parallel over
        rows).

    Args:
        matrix (torch.Tensor): Sparse CSR fine-grid matrix ``A``, shape
            ``(n, n)``.
        tentative (torch.Tensor): Sparse CSR piecewise-constant tentative
            prolongation P0, shape ``(n, n_coarse)``.
        omega (float | torch.Tensor): Jacobi damping factor omega.

    Returns:
        torch.Tensor: Sparse CSR smoothed prolongation matrix ``P``, shape
            ``(n, n_coarse)``.
    """
    return dispatch(
        SMOOTHED_PROLONGATION_BY_DEVICE,
        matrix.device,
        _torch_smoothed_prolongation,
    )(matrix, tentative, omega)
