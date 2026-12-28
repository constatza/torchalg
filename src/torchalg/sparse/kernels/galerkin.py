"""Sparse Galerkin coarse-operator formation for AMG coarsening.

Promotes ``benchmarks.sparse_dense.operations``' already-validated
``form_galerkin_spgemm`` into production:
it computes ``A_coarse = P.T @ A @ P`` without ever
materializing the fine-grid ``(n, n)`` matrix densely.

``form_sparse_sparse`` (AMG shape, both operands sparse) returns a sparse
CSR coarse operator, matching every other kernel in this package - it must
never densify, since a multi-level hierarchy (more than two levels) feeds its
own output back in as the next level's fine-grid matrix, and ``AMGPreconditioner``
itself is the one place that eventually densifies, at the coarsest level
only (via ``torchalg.sparse.preconditioners.amg.coarse_solve
.dense_coarse_solve``). POD needs no kernel here: its basis is dense, so
``PODCoarseningStrategy`` forms ``Phi.T @ (A @ Phi)`` with a plain SpMM.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import torch

from torchalg.execution import dispatch
from torchalg.utils import native


def _torch_galerkin(P: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    p_coo = P.to_sparse_coo()
    a_coo = A.to_sparse_coo()
    ap = torch.sparse.mm(a_coo, p_coo)
    return torch.sparse.mm(p_coo.t(), ap).to_sparse_csr()


@native.unless_eligible(_torch_galerkin)
def _native_galerkin(P: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    prolongation, matrix = native.csr_operand(P), native.csr_operand(A)
    if prolongation is None or matrix is None:
        return _torch_galerkin(P, A)
    return native.galerkin(prolongation, matrix)


type GalerkinProduct = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""``(P, A) -> P^T A P`` of sparse CSR operands, as sparse CSR."""

GALERKIN_BY_DEVICE: Mapping[str, GalerkinProduct] = MappingProxyType({"cpu": _native_galerkin})
"""Device type to Galerkin product; unlisted devices run the torch COO products.

CPU runs one Rust call (faer's sparse products, summed in the torch products' order) when
both operands are float64 CSR whose sizes fit 32-bit indices, and the
torch path otherwise. Both keep the entries that cancel to zero and sort each row."""


def form_sparse_sparse(P: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Form ``A_coarse = P.T @ A @ P`` with both ``P`` and ``A`` sparse CSR (SpGEMM).

    AMG shape: real AMG prolongation operators are themselves sparse (each
    fine node interpolates from a handful of coarse neighbors). Dispatched
    through ``GALERKIN_BY_DEVICE``: on the CPU, float64 operands
    take one native call that multiplies CSR to CSR and sorts each
    row; elsewhere the torch path uses COO for the transpose step, since
    ``sparse_csr.t()`` yields CSC and mixed CSC/CSR sparse-sparse matmul
    support isn't something to assume.

    Cost:
        ``W = 2 Σ_{a_ik ≠ 0} nnz(P_k:) + 2 Σ_{p_ji ≠ 0} nnz((AP)_i:)``, ``Q = V (z + z_P + z_c) + w
        (z + z_P + z_c + 3 n)`` (native; about twice that on the torch path), ``D = W`` (native: one
        sequential host pass), ``L = 1`` (native), ``S = 0``. Two SpGEMMs, ``AP`` then ``P^T (AP)``,
        with ``z_P = nnz(P)``, ``z_c`` the stored size of the coarse operator and ``V = 8`` bytes
        per ``float64``; for a tentative ``P`` with one entry per row the first term is ``2 z``.

        Breakdown: The torch path converts from CSR to COO and coalesces (sorts) each product, so
        ``Q`` doubles, ``D = 2 (ceil(log2 (m_A m_P)) + 1)`` with ``m_A``, ``m_P`` the largest row
        counts, and ``L`` is a constant (two products plus the format conversions).

        Complexity: ``O(z m_P + z_P m_AP)`` time, ``O(z + z_P + z_AP + z_c)`` memory.

        Roofline: ``W/Q`` is about 0.5 flop per byte (memory-bound).

        Work-depth: ``W/D`` is 1 on the native path (rows run in sequence) and large on the
        torch path (rows of a product are independent).

    Args:
        P (torch.Tensor): Sparse CSR prolongation operator, shape
            ``(n, n_coarse)``.
        A (torch.Tensor): Sparse CSR fine-grid matrix, shape ``(n, n)``.

    Returns:
        torch.Tensor: Sparse CSR coarse operator, shape
            ``(n_coarse, n_coarse)``.
    """
    return dispatch(GALERKIN_BY_DEVICE, A.device, _torch_galerkin)(P, A)
