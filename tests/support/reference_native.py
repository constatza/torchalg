"""Pure-Python oracles for kernels whose library body moved to ``torchalg._rust``.

Each function is the torch/Python loop the native kernel replaced, kept verbatim so
parity tests compare the native result against the pre-port specification.
"""

from __future__ import annotations

from typing import Literal

import torch

from torchalg.sparse.kernels.triangular import _expand_row_index


def cpu_dependency_levels(
    dep_row: torch.Tensor,
    dep_col: torch.Tensor,
    n: int,
    direction: Literal["forward", "backward"],
) -> torch.Tensor:
    """One int64 triangular dependency level per row (the former CPU recurrence)."""
    boundaries = torch.searchsorted(dep_row, torch.arange(n + 1)).tolist()
    dependencies = dep_col.tolist()
    levels = [0] * n
    row_range = range(n) if direction == "forward" else range(n - 1, -1, -1)
    for row in row_range:
        start, end = boundaries[row], boundaries[row + 1]
        if start != end:
            levels[row] = 1 + max(levels[dependencies[position]] for position in range(start, end))
    return torch.tensor(levels, dtype=torch.int64)


def recurrence_schedule(
    dep_row: torch.Tensor,
    dep_col: torch.Tensor,
    n: int,
    direction: Literal["forward", "backward"],
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(row_order, level_sizes)`` exactly as the former torch CPU scheduler built them."""
    level = cpu_dependency_levels(dep_row, dep_col, n, direction)
    order = torch.argsort(level, stable=True)
    return order, torch.bincount(level[order], minlength=int(level.max()) + 1)


def _csr_of_ones(row: torch.Tensor, col: torch.Tensor, n: int, dtype: torch.dtype) -> torch.Tensor:
    """CSR ``(n, n)`` matrix of ones at the row-major ``(row, col)`` entries."""
    crow = torch.zeros(n + 1, dtype=row.dtype, device=row.device)
    crow[1:] = torch.cumsum(torch.bincount(row, minlength=n), 0)
    return torch.sparse_csr_tensor(
        crow,
        col,
        torch.ones(col.numel(), dtype=dtype, device=row.device),
        size=(n, n),
        check_invariants=False,
    )


def torch_depth_neighborhood(matrix: torch.Tensor, depth: int) -> torch.Tensor:
    """Boolean off-diagonal ``A ** depth`` pattern via CSR products (the former torch body)."""
    n = matrix.shape[0]
    row = _expand_row_index(matrix)
    col = matrix.col_indices()
    off_diagonal = row != col

    pattern = _csr_of_ones(row[off_diagonal], col[off_diagonal], n, matrix.values().dtype)
    reachable = pattern
    for _ in range(depth - 1):
        product = reachable @ pattern
        reachable = torch.sparse_csr_tensor(
            product.crow_indices(),
            product.col_indices(),
            torch.ones_like(product.values()),
            size=(n, n),
            check_invariants=False,
        )

    reach_row = _expand_row_index(reachable)
    reach_col = reachable.col_indices()
    keep = reach_row != reach_col
    # int64 keys: the row * n product overflows the compact int32 index width
    keys = torch.sort(reach_row[keep].long() * n + reach_col[keep].long()).values
    return _csr_of_ones(keys // n, keys % n, n, torch.bool)


def torch_standard_aggregation(strength: torch.Tensor) -> torch.Tensor:
    """VMB96 three-pass greedy aggregation (the former Python body of the library kernel)."""
    n = strength.shape[0]
    crow = strength.crow_indices().tolist()
    col = strength.col_indices().tolist()
    neighbor_lists: list[list[int]] = [col[crow[i] : crow[i + 1]] for i in range(n)]

    isolated_marker = -n
    state = [0] * n  # 0 = unmarked
    next_aggregate = 1

    # Pass 1.
    for i in range(n):
        if state[i]:
            continue
        neighbors = neighbor_lists[i]
        if not neighbors:
            state[i] = isolated_marker
            continue
        has_aggregated_neighbor = any(state[j] for j in neighbors)
        if not has_aggregated_neighbor:
            state[i] = next_aggregate
            for j in neighbors:
                state[j] = next_aggregate
            next_aggregate += 1

    # Pass 2.
    for i in range(n):
        if state[i]:
            continue
        for j in neighbor_lists[i]:
            if state[j] > 0:
                state[i] = -state[j]
                break

    next_aggregate -= 1

    # Pass 3.
    for i in range(n):
        current = state[i]
        if current != 0:
            if current > 0:
                state[i] = current - 1
            elif current == isolated_marker:
                state[i] = -1
            else:
                state[i] = -current - 1
            continue
        state[i] = next_aggregate
        for j in neighbor_lists[i]:
            if state[j] == 0:
                state[j] = next_aggregate
        next_aggregate += 1

    return torch.tensor(state, dtype=torch.long, device=strength.device)


def torch_independent_set(
    candidates: torch.Tensor, adjacency: torch.Tensor, measure: torch.Tensor, fine: torch.Tensor
) -> torch.Tensor:
    """Compatible-relaxation independent set by a literal scan (the native kernel's oracle).

    Brannick and Falgout's step 3.1f as PyAMG's ``amg_core.cr_helper`` runs it, on the graph
    restricted to the fine points: weight ``|N_i & F| + measure_i`` per candidate, the
    heaviest remaining candidate joins ``C`` (lowest index on ties), its fine neighbours
    leave the candidate set, and every open candidate next to one of those neighbours gains
    one. A full scan per pick replaces the native kernel's heap.
    """
    n = adjacency.shape[0]
    adjacency_cpu = adjacency.cpu()
    crow = adjacency_cpu.crow_indices().tolist()
    col = adjacency_cpu.col_indices().tolist()
    is_fine = fine.cpu().tolist()
    values = measure.cpu().tolist()
    weight = [0.0] * n
    for i, eligible in enumerate(candidates.cpu().tolist()):
        if eligible:
            row = col[crow[i] : crow[i + 1]]
            weight[i] = sum(1 for j in row if is_fine[j]) + values[i]
    selected = [False] * n
    while True:
        best = max(range(n), key=lambda i: (weight[i], -i))
        if weight[best] <= 0.0:
            break
        selected[best] = True
        weight[best] = 0.0
        removed = [j for j in col[crow[best] : crow[best + 1]] if is_fine[j]]
        for j in removed:
            weight[j] = 0.0
        for j in removed:
            for k in col[crow[j] : crow[j + 1]]:
                if is_fine[k] and weight[k] != 0.0:
                    weight[k] += 1.0
    return torch.tensor(selected, dtype=torch.bool, device=adjacency.device)
