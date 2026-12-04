"""Operand predicates: whether a tensor may cross into the extension."""

from __future__ import annotations

import torch

from torchalg.utils.csr_index import INT32_INDEX_LIMIT, compact_csr_indices


def eligible(values: torch.Tensor) -> bool:
    """Whether a native kernel may consume ``values``: float64.

    Args:
        values: The numeric array about to be factored or applied.

    Returns:
        bool: ``False`` for float32, which keeps the torch path.
    """
    return values.dtype == torch.float64


def host_operand(tensor: torch.Tensor) -> bool:
    """Whether a native kernel may read ``tensor`` now: on the CPU and float64.

    Args:
        tensor: The operand about to cross into the extension.

    Returns:
        bool: ``True`` when ``tensor`` is on the host and ``eligible``.
    """
    return tensor.device.type == "cpu" and eligible(tensor)


def widenable(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is on the host, so a float64 copy may cross over.

    Args:
        tensor: A floating operand about to be exported at its float64 widening.

    Returns:
        bool: ``True`` for a CPU tensor in any floating dtype.
    """
    return tensor.device.type == "cpu"


def host_column(tensor: torch.Tensor) -> bool:
    """``host_operand`` for one column: shape ``(n,)`` or ``(n, 1)``.

    Args:
        tensor: The right-hand side about to cross into the extension.

    Returns:
        bool: ``True`` for a single host column a native kernel may read.
    """
    column = tensor.ndim == 1 or (tensor.ndim == 2 and tensor.shape[-1] == 1)
    return column and host_operand(tensor)


def native_contract(matrix: torch.Tensor, *vectors: torch.Tensor | None) -> bool:
    """Whether a solve is on the native contract: float64 CPU CSR throughout.

    The contract is the set of solves the native kernels and loops must serve. The matrix
    must be CSR; the matrix values and every given vector (``None`` is skipped) must be
    float64 on the CPU (``host_operand``). Autograd is not part of it: the public
    boundaries raise ``AutogradUnsupported`` first. A refusal on the contract raises
    ``NativeLoopUnavailable``; any other solve (dense, float32, another device) runs the
    torch path, its designated implementation.

    Args:
        matrix: The operator.
        *vectors: The solve's other tensor operands, such as ``b`` and ``x0``.

    Returns:
        bool: ``True`` when every operand is on the contract.
    """
    if matrix.layout != torch.sparse_csr:
        return False
    operands = (matrix.values(), *(v for v in vectors if v is not None))
    return all(host_operand(t) for t in operands)


def csr_operand(matrix: torch.Tensor) -> torch.Tensor | None:
    """``matrix`` with int32 indices when a native kernel may consume it, else ``None``.

    A native CSR operand is sparse CSR with ``eligible`` values whose dimensions and stored
    count fit 32-bit indices; ``compact_csr_indices`` narrows int64 ones (a no-op for int32).

    Args:
        matrix: The operator about to cross into the extension.

    Returns:
        torch.Tensor | None: The int32-indexed operator, or ``None`` to keep the torch path.
    """
    return compact_csr_indices(matrix) if csr_fits(matrix) else None


def csr_fits(matrix: torch.Tensor) -> bool:
    """Whether ``csr_operand`` takes ``matrix``, decided without narrowing an index.

    Args:
        matrix: The operator a caller may later pass to ``csr_operand``.

    Returns:
        bool: ``True`` for sparse CSR with ``eligible`` values whose indices are int32 or
            whose dimensions and stored count fit 32-bit indices.
    """
    if matrix.layout != torch.sparse_csr or not eligible(matrix.values()):
        return False
    if matrix.crow_indices().dtype == torch.int32:
        return matrix.col_indices().dtype == torch.int32
    return max(*matrix.shape, matrix.values().numel()) <= INT32_INDEX_LIMIT
