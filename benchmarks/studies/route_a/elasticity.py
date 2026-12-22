"""Synthetic 2D linear elasticity ladder for scaling studies.

Q1 bilinear quadrilaterals in plane stress (unit thickness) on a rectangle of
``nx`` by ``ny`` square elements of unit side. The left edge is clamped by
eliminating its dofs, so the matrix is SPD of size ``2 * nx * (ny + 1)``.
Dofs are node-interleaved ``(ux, uy)``, nodes numbered row by row. A square
element's plane-stress stiffness does not depend on its side length, so the
unit side fixes only the scale of the rotation candidate.

The rigid-body modes come with the matrix because smoothed aggregation needs
them as near-null-space candidates to be a fair baseline on elasticity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse
import torch

DEFAULT_YOUNG_MODULUS = 1.0
DEFAULT_POISSON_RATIO = 0.3

DOFS_PER_NODE = 2
_NODES_PER_ELEMENT = 4
_ELEMENT_DOFS = DOFS_PER_NODE * _NODES_PER_ELEMENT
# Reference coordinates of the element nodes, counter-clockwise from (-1, -1).
_REFERENCE_NODES = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
# Two-point Gauss rule per direction (weights 1): exact for Q1 on a square.
_GAUSS_POINTS = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))


@dataclass(frozen=True, slots=True)
class ElasticityProblem:
    """Clamped plane-stress stiffness matrix with its rigid-body candidates.

    Attributes:
        matrix: SPD stiffness, sparse CSR float64 on CPU.
        candidates: ``(n, 3)``: x translation, y translation and rotation about
            the domain centre, restricted to the free dofs.
        dofs_per_node: Dofs per node, interleaved in ``matrix``.
    """

    matrix: torch.Tensor
    candidates: torch.Tensor
    dofs_per_node: int


def element_stiffness(
    young_modulus: float = DEFAULT_YOUNG_MODULUS,
    poisson_ratio: float = DEFAULT_POISSON_RATIO,
) -> np.ndarray:
    """``8 x 8`` plane-stress stiffness of one unclamped square Q1 element.

    Nodes run counter-clockwise from the lower-left corner, dofs ``(ux, uy)``
    per node.

    Raises:
        ValueError: If ``young_modulus <= 0`` or ``poisson_ratio`` is outside ``(-1, 0.5)``.
    """
    if not (math.isfinite(young_modulus) and young_modulus > 0):
        raise ValueError(f"young_modulus must be positive and finite, got {young_modulus}")
    if not -1.0 < poisson_ratio < 0.5:
        raise ValueError(f"poisson_ratio must lie in (-1, 0.5), got {poisson_ratio}")
    constitutive = (young_modulus / (1.0 - poisson_ratio**2)) * np.array(
        [
            [1.0, poisson_ratio, 0.0],
            [poisson_ratio, 1.0, 0.0],
            [0.0, 0.0, (1.0 - poisson_ratio) / 2.0],
        ]
    )
    stiffness = np.zeros((_ELEMENT_DOFS, _ELEMENT_DOFS))
    for xi in _GAUSS_POINTS:
        for eta in _GAUSS_POINTS:
            # Unit side: d/dx = 2 d/dxi and det J = 1/4.
            dx = 0.5 * _REFERENCE_NODES[:, 0] * (1.0 + eta * _REFERENCE_NODES[:, 1])
            dy = 0.5 * _REFERENCE_NODES[:, 1] * (1.0 + xi * _REFERENCE_NODES[:, 0])
            strain = np.zeros((3, _ELEMENT_DOFS))
            strain[0, 0::2] = dx
            strain[1, 1::2] = dy
            strain[2, 0::2] = dy
            strain[2, 1::2] = dx
            stiffness += 0.25 * strain.T @ constitutive @ strain
    return stiffness


def _element_moduli(young_modulus: float | torch.Tensor, nx: int, ny: int) -> np.ndarray:
    """Per-element moduli, row by row, from a scalar or an ``(ny, nx)`` field."""
    if isinstance(young_modulus, torch.Tensor):
        if young_modulus.shape != (ny, nx):
            raise ValueError(
                f"modulus field must have shape {(ny, nx)}, got {tuple(young_modulus.shape)}"
            )
        field = young_modulus.to(dtype=torch.float64, device="cpu").numpy()
    else:
        field = np.full((ny, nx), young_modulus, dtype=np.float64)
    if not (np.isfinite(field).all() and (field > 0).all()):
        raise ValueError("young_modulus must be positive and finite")
    return field.ravel()


def elasticity_problem(
    nx: int,
    ny: int,
    *,
    young_modulus: float | torch.Tensor = DEFAULT_YOUNG_MODULUS,
    poisson_ratio: float = DEFAULT_POISSON_RATIO,
) -> ElasticityProblem:
    """Assemble the clamped ``nx`` by ``ny`` plane-stress problem.

    Args:
        nx: Elements along x; the edge ``x = 0`` is clamped.
        ny: Elements along y.
        young_modulus: One modulus, or a per-element field of shape ``(ny, nx)``.
        poisson_ratio: Poisson ratio in ``(-1, 0.5)``.

    Raises:
        ValueError: On ``nx`` or ``ny`` below 1, a non-positive modulus, a field
            of the wrong shape or a Poisson ratio outside ``(-1, 0.5)``.
    """
    if nx < 1 or ny < 1:
        raise ValueError(f"nx and ny must be at least 1, got nx={nx}, ny={ny}")
    moduli = _element_moduli(young_modulus, nx, ny)
    # The stiffness is linear in the modulus: one reference element, scaled.
    reference = element_stiffness(1.0, poisson_ratio)

    node_columns = nx + 1
    lower_left = (np.arange(ny)[:, None] * node_columns + np.arange(nx)).ravel()
    element_nodes = lower_left[:, None] + np.array([0, 1, node_columns + 1, node_columns])
    element_dofs = (DOFS_PER_NODE * element_nodes[:, :, None] + np.arange(DOFS_PER_NODE)).reshape(
        -1, _ELEMENT_DOFS
    )

    node_count = node_columns * (ny + 1)
    node_x = np.tile(np.arange(node_columns, dtype=np.float64), ny + 1)
    node_y = np.repeat(np.arange(ny + 1, dtype=np.float64), node_columns)
    free = np.repeat(node_x > 0, DOFS_PER_NODE)
    free_count = int(free.sum())
    free_index = np.full(DOFS_PER_NODE * node_count, -1)
    free_index[free] = np.arange(free_count)

    local = free_index[element_dofs]
    rows = np.repeat(local, _ELEMENT_DOFS, axis=1).ravel()
    columns = np.tile(local, (1, _ELEMENT_DOFS)).ravel()
    values = (moduli[:, None] * reference.ravel()).ravel()
    kept = (rows >= 0) & (columns >= 0)
    assembled = scipy.sparse.coo_matrix(
        (values[kept], (rows[kept], columns[kept])), shape=(free_count, free_count)
    ).tocsr()
    assembled.sum_duplicates()
    matrix = torch.sparse_csr_tensor(
        torch.from_numpy(assembled.indptr.astype(np.int64)),
        torch.from_numpy(assembled.indices.astype(np.int64)),
        torch.from_numpy(assembled.data),
        size=assembled.shape,
        dtype=torch.float64,
        check_invariants=False,
    )

    modes = np.zeros((DOFS_PER_NODE * node_count, 3))
    modes[0::2, 0] = 1.0
    modes[1::2, 1] = 1.0
    modes[0::2, 2] = ny / 2.0 - node_y
    modes[1::2, 2] = node_x - nx / 2.0
    return ElasticityProblem(
        matrix=matrix,
        candidates=torch.from_numpy(modes[free]),
        dofs_per_node=DOFS_PER_NODE,
    )
