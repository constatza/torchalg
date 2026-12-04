"""Lattice Laplacian builders shared by native test fixtures."""

from __future__ import annotations

import torch


def laplacian_1d(side: int) -> torch.Tensor:
    off = -torch.ones(side - 1, dtype=torch.float64)
    return (
        torch.diag(torch.full((side,), 2.0, dtype=torch.float64))
        + torch.diag(off, 1)
        + torch.diag(off, -1)
    )


def kron_sum(*factors: torch.Tensor) -> torch.Tensor:
    """Kronecker sum of 1-D operators: the lattice Laplacian of their product grid."""
    sizes = [f.shape[0] for f in factors]
    total = torch.zeros(torch.Size([int(torch.tensor(sizes).prod())] * 2), dtype=torch.float64)
    for axis, factor in enumerate(factors):
        term = torch.ones(1, 1, dtype=torch.float64)
        for other, size in enumerate(sizes):
            term = torch.kron(
                term, factor if other == axis else torch.eye(size, dtype=torch.float64)
            )
        total += term
    return total
