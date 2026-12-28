"""Tentative prolongator fitted to near-null-space candidates (PyAMG ``fit_candidates``).

Dense torch port of ``amg_core::fit_candidates_common``. For each aggregate
the candidates restricted to its rows are orthonormalized column by column
with modified Gram-Schmidt; a column whose norm after orthogonalization is
not above ``tol`` times its norm before is set to zero (and ``R``'s diagonal
entry to 0). Every aggregate always contributes ``m`` (the candidate count)
columns, so the coarse dimension is ``m * n_aggregates``, and
``Q R = vectors`` on every non-isolated row.

Nodes may carry several dofs: ``vectors`` has ``dofs_per_node * n_nodes``
rows, node-major, and ``aggregate`` is defined on nodes (PyAMG's BSR layout).

Unlike PyAMG's reference (which fits one aggregate at a time in a C++ loop),
``fit_candidates`` here pads every aggregate's row-block to the largest
aggregate's size and runs modified Gram-Schmidt as ONE batched computation
over the aggregate dimension: aggregates are independent, so a Python loop
over ``n_aggregates`` (thousands, for a real mesh) was launching that many
tiny CUDA kernels per candidate build and stalling on GPU almost entirely on
kernel-launch/dispatch overhead rather than compute. The batched form issues
``O(m^2)`` kernel launches total (``m`` = candidate count), independent of
``n_aggregates`` - see ``_fit_aggregates_batched``.

References:
    - PyAMG 5.3.0, ``pyamg/aggregation/tentative.py`` and
      ``pyamg/amg_core/smoothed_aggregation.h``.
    - Vanek, P., Mandel, J., & Brezina, M. (1996). Computing, 56(3), 179-196.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch


@dataclass(frozen=True, slots=True)
class NearNullSpace:
    """Near-null-space candidates ``B`` of one smoothed-aggregation level.

    Rows are node-major: node ``i`` owns rows ``i * dofs_per_node`` to
    ``(i + 1) * dofs_per_node - 1`` (PyAMG's BSR layout). Aggregation runs on nodes, and
    ``fit_candidates`` gives the coarse level ``vectors.shape[1]`` dofs per node.

    Attributes:
        vectors (torch.Tensor): Candidates, shape ``(n_dofs, k)``.
        dofs_per_node (int): Rows per node, at least 1, dividing ``n_dofs``.

    Raises:
        ValueError: If ``vectors`` is not 2-D, or ``dofs_per_node`` is below 1 or does not
            divide its row count.
    """

    vectors: torch.Tensor
    dofs_per_node: int = 1

    def __post_init__(self) -> None:
        """Validate the shape against ``dofs_per_node``."""
        if self.vectors.ndim != 2:
            raise ValueError(
                f"candidates must be (n_dofs, k), got shape {tuple(self.vectors.shape)}"
            )
        if self.dofs_per_node < 1 or self.vectors.shape[0] % self.dofs_per_node:
            raise ValueError(
                f"dofs_per_node={self.dofs_per_node} must be at least 1 and divide "
                f"{self.vectors.shape[0]} rows"
            )

    @classmethod
    def constant(cls, matrix: torch.Tensor, dofs_per_node: int) -> NearNullSpace:
        """PyAMG's default candidates: one constant per dof of a node, ``kron(1, I_d)``.

        Args:
            matrix (torch.Tensor): Level matrix; supplies the row count, dtype and device.
            dofs_per_node (int): Rows per node.

        Returns:
            NearNullSpace: ``dofs_per_node`` candidates (the constant for a scalar matrix).

        Raises:
            ValueError: If ``dofs_per_node`` does not divide the matrix order.
        """
        if dofs_per_node < 1 or matrix.shape[0] % dofs_per_node:
            raise ValueError(
                f"dofs_per_node={dofs_per_node} must be at least 1 and divide {matrix.shape[0]}"
            )
        eye = torch.eye(dofs_per_node, dtype=matrix.dtype, device=matrix.device)
        return cls(eye.repeat(matrix.shape[0] // dofs_per_node, 1), dofs_per_node)

    @property
    def is_single_scalar(self) -> bool:
        """One candidate on one dof per node: aggregation can scale indicator columns.

        Returns:
            bool: ``True`` when ``k = 1`` and ``dofs_per_node = 1``.
        """
        return self.dofs_per_node == 1 and self.vectors.shape[1] == 1


class ScalarTentative(Enum):
    """The tentative columns smoothed aggregation builds from one scalar candidate ``b``.

    ``NORMALIZED`` is PyAMG's ``fit_candidates``: each aggregate's column is
    ``b_agg / |b_agg|`` and the coarse candidate holds the column norms, so every level's
    values match PyAMG's. ``INDICATOR`` keeps ``b`` restricted to each aggregate (0/1
    for the constant) and makes the constant the coarse candidate again. The two
    hierarchies are diagonal rescalings of each other, the same V-cycle in exact
    arithmetic; they differ only through the Arnoldi estimate of ``rho(D^-1 A)``, whose
    start is not rescaled.
    """

    NORMALIZED = "normalized"
    INDICATOR = "indicator"


class NoCoarseNodeError(ValueError):
    """An aggregation left every node isolated: the level has no strong connection.

    A ``ValueError`` for a caller that asked for this level (a fixed level count, the
    finest matrix). A coarsening loop under a ``CoarseSizeLimit`` catches it on a coarse
    level and ends the hierarchy there, because nothing coarser can be built.
    """

    def __init__(self) -> None:
        """Set the one message of this failure."""
        super().__init__(
            "aggregation produced no coarse node: the matrix has no strong connections "
            "at this level (lower theta)"
        )


def require_coarse_node(aggregate: torch.Tensor) -> None:
    """Reject an aggregation that left every node isolated, as the indicator build does.

    ``fit_candidates`` would return one all-zero column, a singular coarse operator.

    Args:
        aggregate (torch.Tensor): Each node's aggregate, ``-1`` if isolated.

    Raises:
        NoCoarseNodeError: If no node is assigned to an aggregate.
    """
    if not bool((aggregate >= 0).any()):
        raise NoCoarseNodeError


def _fit_aggregates_batched(block: torch.Tensor, tol: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Modified Gram-Schmidt of every aggregate's candidate block, batched.

    Runs PyAMG's per-aggregate Gram-Schmidt (and its tolerance-drop rule) as
    one computation across the aggregate dimension instead of a Python loop
    over aggregates - only the ``m``-column loop remains in Python, so the
    kernel-launch count is ``O(m^2)`` regardless of how many aggregates
    there are.

    Args:
        block (torch.Tensor): Padded per-aggregate candidate blocks, shape
            ``(n_aggregates, max_size, m)``. Padded rows (an aggregate
            smaller than ``max_size``) must be exactly zero: a zero row
            contributes nothing to any dot product or norm here, so padding
            is mathematically transparent to the per-aggregate result.
        tol (float): Relative drop threshold.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(Q, R)`` of shapes
            ``(n_aggregates, max_size, m)`` and ``(n_aggregates, m, m)``
            (each ``R[a]`` upper triangular).
    """
    m = block.shape[2]
    q = block.clone()
    r = torch.zeros(block.shape[0], m, m, dtype=block.dtype, device=block.device)
    for j in range(m):
        threshold = tol * torch.linalg.norm(q[:, :, j], dim=1)
        for i in range(j):
            coeff = (q[:, :, j] * q[:, :, i]).sum(dim=1)
            r[:, i, j] = coeff
            q[:, :, j] = q[:, :, j] - coeff.unsqueeze(1) * q[:, :, i]
        norm = torch.linalg.norm(q[:, :, j], dim=1)
        # torch.where, not a Python `if norm > threshold`: batched over every
        # aggregate at once, so a host sync here would still be paid only
        # once per column (m times per hierarchy level per candidate build),
        # not once per (aggregate, candidate) pair.
        keep = norm > threshold
        r[:, j, j] = torch.where(keep, norm, torch.zeros_like(norm))
        safe_norm = torch.where(keep, norm, torch.ones_like(norm))
        q[:, :, j] = torch.where(
            keep.unsqueeze(1), q[:, :, j] / safe_norm.unsqueeze(1), torch.zeros_like(q[:, :, j])
        )
    return q, r


@dataclass(frozen=True, slots=True)
class _TentativeEntries:
    """Stored entries of ``Q`` (one row per valid dof, ``m`` columns each) and ``R``."""

    rows: torch.Tensor
    cols: torch.Tensor
    values: torch.Tensor
    coarse: torch.Tensor
    shape: tuple[int, int]


def _tentative_entries(
    aggregate: torch.Tensor, vectors: torch.Tensor, tol: float
) -> _TentativeEntries:
    device, dtype = vectors.device, vectors.dtype
    n_nodes, m = aggregate.shape[0], vectors.shape[1]
    dofs = vectors.shape[0] // n_nodes

    # Nodes per aggregate, isolated nodes in slot 0; aggregate ids are below n_nodes, so
    # the length is fixed and the count needs no host read (``bincount`` sizes its output
    # from the data).
    node_counts = torch.zeros(n_nodes + 1, dtype=torch.long, device=device).index_add_(
        0, aggregate + 1, torch.ones_like(aggregate)
    )
    # The one host read: every output size of the fit follows from these three integers.
    largest_id, largest_aggregate, isolated = torch.stack(
        [aggregate.max(), node_counts[1:].max(), node_counts[0]]
    ).tolist()
    n_aggregates = max(largest_id + 1, 1)
    shape = (vectors.shape[0], n_aggregates * m)
    if isolated == n_nodes:
        empty_index = torch.empty(0, m, dtype=torch.long, device=device)
        return _TentativeEntries(
            rows=empty_index,
            cols=empty_index,
            values=torch.empty(0, m, dtype=dtype, device=device),
            coarse=torch.zeros(n_aggregates * m, m, dtype=dtype, device=device),
            shape=shape,
        )

    # Group rows by aggregate while preserving each aggregate's original row order: a
    # stable sort of the node-major dof aggregate ids puts the isolated rows (id -1)
    # first, and the rest is the stable grouping of the valid rows. The padded
    # (n_aggregates, max_size) index grid is then filled in that order.
    dof_aggregate = torch.repeat_interleave(aggregate, dofs)
    sorted_rows = torch.argsort(dof_aggregate, stable=True)[isolated * dofs :]
    sorted_agg = dof_aggregate[sorted_rows]
    counts = node_counts[1 : n_aggregates + 1] * dofs
    offsets = torch.cumsum(counts, 0) - counts
    pos_in_group = torch.arange(sorted_rows.numel(), device=device) - offsets[sorted_agg]
    max_size = largest_aggregate * dofs

    padded_rows = torch.full((n_aggregates, max_size), -1, dtype=torch.long, device=device)
    padded_rows[sorted_agg, pos_in_group] = sorted_rows
    valid_pad = padded_rows >= 0

    block = vectors[padded_rows.clamp(min=0)] * valid_pad.unsqueeze(-1).to(dtype)
    q_batched, r_batched = _fit_aggregates_batched(block, tol)

    # The filled grid slots in row-major order are exactly (sorted_agg, pos_in_group).
    col_idx = sorted_agg.unsqueeze(1) * m + torch.arange(m, device=device).unsqueeze(0)
    return _TentativeEntries(
        rows=sorted_rows.unsqueeze(1).expand(-1, m),
        cols=col_idx,
        values=q_batched[sorted_agg, pos_in_group],
        coarse=r_batched.reshape(n_aggregates * m, m),
        shape=shape,
    )


def fit_candidates(
    aggregate: torch.Tensor, vectors: torch.Tensor, tol: float = 1e-10
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit candidates to a dense tentative prolongator ``Q`` and coarse candidates ``R``.

    Cost:
        Symbols: ``n_d`` rows of ``vectors``, ``m`` candidates, ``a`` aggregates,
        ``s`` dofs of the largest aggregate (every aggregate is padded to it) and ``V = 8``
        bytes per ``float64``.
        ``W = a s m (2 m + 3)``, ``Q = V (a s (2 m^2 + 4 m) + n_d a m)``,
        ``D = m^2 (ceil(log2 s) + 3) / 2 + 5 m ceil(log2 s)``, ``L = 4 m^2 + 12 m + 35``
        (unverified), ``S = 1`` (the three sizing integers). The batched modified
        Gram-Schmidt dominates: per column ``j`` a norm, ``j`` dot-and-axpy projections and a
        normalisation, ``a s (4 j + 5)`` flops. The algorithmic minimum is ``n_d m (2 m + 3)``;
        executed: every aggregate is padded to ``s`` rows, so ``a s / n_d`` of the work is
        paid, and the dense ``Q`` write ``V n_d a m`` is quadratic in ``n_d``. The index
        work is ``I = O(n_d log n_d)`` (one stable argsort of the dof aggregates).

        Complexity: ``O(a s m^2 + n_d log n_d + n_d a m)`` time, ``O(n_d a m)`` memory
        (the dense ``Q``).

        Roofline: ``W/Q`` is about ``1 / V = 0.125`` flop per byte (memory-bound).

        Work-depth: ``W/D = a s m (2 m + 3) / D``, large (aggregates and rows are
        independent); the ``m^2`` projection chain bounds the depth.

    Args:
        aggregate (torch.Tensor): Long tensor of length ``n_nodes`` giving each
            node's aggregate, ``-1`` if isolated (row of ``Q`` left zero).
        vectors (torch.Tensor): Candidates, shape ``(dofs_per_node * n_nodes, m)``.
        tol (float): Relative threshold for dropping dependent columns.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(Q, R)`` with shapes
            ``(n_dofs, m * n_aggregates)`` and ``(m * n_aggregates, m)``.
    """
    entries = _tentative_entries(aggregate, vectors, tol)
    q = torch.zeros(entries.shape, dtype=vectors.dtype, device=vectors.device)
    q[entries.rows, entries.cols] = entries.values
    return q, entries.coarse


def fit_candidates_csr(
    aggregate: torch.Tensor, vectors: torch.Tensor, tol: float = 1e-10
) -> tuple[torch.Tensor, torch.Tensor]:
    """``fit_candidates`` with ``Q`` built directly as sparse CSR.

    Identical to ``fit_candidates(...)[0].to_sparse_csr()`` (same indices and values,
    exact zeros dropped) without the dense ``(n_dofs, m * n_aggregates)``
    intermediate, which is quadratic in n: at n = 90 000 the dense build and its
    conversion took 11.6 of a 15 s adaptive SA setup.

    Cost:
        Symbols: ``n_d`` rows of ``vectors``, ``m`` candidates, ``a`` aggregates,
        ``s`` dofs of the largest aggregate (every aggregate is padded to it) and ``V = 8``
        bytes per ``float64``.
        ``W = a s m (2 m + 3)``, ``Q = V (a s (2 m^2 + 4 m) + 2 n_d m) + 8 (n_d m + n_d)``,
        ``D = m^2 (ceil(log2 s) + 3) / 2 + 5 m ceil(log2 s) + ceil(log2 n_d)``,
        ``L = 4 m^2 + 12 m + 50`` (unverified), ``S = 4`` (the sizing read and three
        boolean-mask compactions dropping exact zeros). Same fit as ``fit_candidates``,
        without the dense ``Q``: ``n_d m`` stored entries, ``I = O(n_d m + n_d log n_d)``
        for the compaction and the by-row stable sort. The algorithmic minimum is
        ``n_d m (2 m + 3)``; executed: aggregates are padded to ``s`` rows.

        Complexity: ``O(a s m^2 + n_d m log n_d)`` time, ``O(a s m + n_d m)`` memory.

        Roofline: ``W/Q`` is about ``1 / V = 0.125`` flop per byte (memory-bound).

        Work-depth: ``W/D`` is large (aggregates and rows are independent); the ``m^2``
        projection chain bounds the depth.

    Args:
        aggregate (torch.Tensor): Long tensor of length ``n_nodes`` giving each
            node's aggregate, ``-1`` if isolated (row of ``Q`` left empty).
        vectors (torch.Tensor): Candidates, shape ``(dofs_per_node * n_nodes, m)``.
        tol (float): Relative threshold for dropping dependent columns.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(Q, R)``, ``Q`` sparse CSR of shape
            ``(n_dofs, m * n_aggregates)``, ``R`` dense ``(m * n_aggregates, m)``.
    """
    entries = _tentative_entries(aggregate, vectors, tol)
    rows, cols, values = (
        entries.rows.reshape(-1),
        entries.cols.reshape(-1),
        entries.values.reshape(-1),
    )
    # Dropping exact zeros is data-dependent in size, so on an accelerator this filter is
    # the CSR build's one synchronization beyond the fit's sizing read.
    stored = values != 0
    rows, cols, values = rows[stored], cols[stored], values[stored]
    # Each row's columns are already ascending (aggregate * m + j), so a stable sort
    # by row yields CSR order.
    order = torch.argsort(rows, stable=True)
    row_counts = torch.zeros(entries.shape[0], dtype=torch.long, device=rows.device).index_add_(
        0, rows, torch.ones_like(rows)
    )
    crow = torch.zeros(entries.shape[0] + 1, dtype=torch.long, device=rows.device)
    crow[1:] = torch.cumsum(row_counts, 0)
    # Sorted rows with ascending columns form a valid CSR; checking it would add O(nnz).
    q = torch.sparse_csr_tensor(
        crow, cols[order], values[order], entries.shape, check_invariants=False
    )
    return q, entries.coarse
