"""Incomplete Cholesky preconditioner using an externally supplied factor, sparse-CSR sibling.

Sparse-CSR counterpart of
``preconditioners.implementations.icholesky.ICholeskyPreconditioner`` (dense;
kept unmodified for comparison).
Same algorithm, separate implementation, tested against the dense result: the
sparse tree never imports the dense tree (enforced by ``tach.toml``). Same
name, disambiguated by package, never imported by the dense class. Like its
dense sibling, no factorization happens here - the caller supplies the
sparse CSR lower triangular factor ``L`` directly (e.g. from
``sparse_ic0``). Reuses ``_triangular.PreparedTriangularPair``, the exact
setup-prepared forward/backward solve state ``IC0Preconditioner`` already
uses - the plan's own framing for this class: "mostly reuse, not new numerical
code."

References:
    - Meijerink, J. A., & van der Vorst, H. A. (1977). An iterative solution
      method for linear systems of which the coefficient matrix is a
      symmetric M-matrix. Math. Comp. 31(137), 148-162.
    - Anderson, E., & Saad, Y. (1989). Solving sparse triangular linear
      systems on parallel computers. Int. J. High Speed Comput. 1(1), 73-95
      (level-scheduled triangular solves).
"""

from __future__ import annotations

from typing import Self

import torch
from torch import nn

from torchalg.preconditioners.base import (
    MatrixSetupPreconditioner,
    Placement,
    PreconditionerContext,
)
from torchalg.sparse.preconditioners._triangular import (
    Prepared,
    PreparedTriangularMixin,
    build_sparse_cholesky_solve_cache,
)


class ICholeskyPreconditioner(PreparedTriangularMixin, MatrixSetupPreconditioner, nn.Module):
    """Incomplete Cholesky preconditioner for sparse CSR systems, using a provided factor ``L``.

    Uses an externally supplied sparse CSR lower triangular matrix ``L``
    (e.g. from ``sparse_ic0``) to precondition via ``M = L @ L.T``.

    Unlike other preconditioners, this class expects the *input* it's
    constructed with to already be the factor ``L``, not the system matrix
    ``A`` - no factorization happens here.

    Follows the ``Preconditioner`` + ``nn.Module`` pattern established by the
    dense sibling: ``nn.Module.__init__()`` is called explicitly and ``L``
    is stored via ``register_buffer`` in ``Prepared`` (never ``register_parameter`` - it is
    never learned or autograd-tracked) so it participates in
    ``.to(device=..., dtype=...)`` propagation.

    Mathematical Properties:
        - ``M = L @ L.T``.
        - ``z = M^{-1}r = (L @ L.T)^{-1}r``, solved via two sparse triangular
          solves (forward against ``L``, backward against ``L.T``) prepared by
          ``kernels.triangular.prepare_triangular_solve`` (the vendor solve on
          CPU and CUDA) - the dense sibling's single ``torch.cholesky_solve``
          call has no sparse-CSR overload, which is exactly the capability
          gap ``kernels.triangular`` exists to close.

    Storage: ``O(nnz(L))`` - ``L`` is stored exactly as supplied, a true sparse
    CSR structure (no factorization, hence no fill-in beyond the caller's ``L``).

    Cost:
        Setup:
            ``z_L = nnz(L)``, ``lv_f`` and ``lv_b`` the dependency levels of ``L`` and ``L.T``,
            ``w`` the index width, ``V = 8`` bytes per ``float64``: no factorization (``L`` is
            stored as supplied). ``W = 4n`` (the two prepared solves' zero-pivot tests, ``2n``
            each), ``Q = O(z_L (V + w))`` (the transpose is a COO round
            trip, a sort of the stored entries; each of the two ``prepare_triangular_solve`` calls
            extracts its triangle and tests its pivots), ``D = O(log z_L)``, ``L = 52`` in all and
            ``S = 10`` (per direction one zero-pivot read, and three boolean-mask selects and one
            bincount sizing the triangle extraction).

            Breakdown: executed on the torch path, ``W = 2 z_L + 8n`` (the diagonal scatter of
            each triangle and its row counts on top of the pivot tests).

            Complexity: O(z_L log z_L) time (the transpose sort), O(z_L) memory, a true
            sparse CSR structure with no fill-in beyond the caller's ``L``.

            Roofline: ``W/Q`` is below 0.01 flop per byte (memory- and latency-bound; the transpose
            sort is integer work, ``I = O(z_L log z_L)``).

            Work-depth: I/D = z_L, parallel (a sort and a few maps); the host reads set the
            latency.
        Apply, per call with ``k`` columns:
            two sparse triangular solves, ``W = 4 z_L k``, ``Q = 2 [z_L (V + w) + (n + 1) w +
            2Vnk]``, ``D = lv_f + lv_b`` (a recurrence per solve; Anderson and Saad 1989, Naumov
            2011), ``L = 2`` through the vendor solve (CPU and CUDA; ``O(lv)`` launches per solve
            when level-scheduled) and ``S = 0``: the same apply as ``IC0Preconditioner``, since both
            share ``_triangular.PreparedTriangularPair``.

            Complexity: O(z_L k) time, O(n k) workspace (the intermediate ``y``).

            Roofline: W/Q is about 0.11 flop per byte at ``k = 1``, ``w = 4`` and ``z_L = 3n``
            (5-point stencil), approaching ``2 / (V + w) = 0.17`` as ``z_L / n`` grows
            (memory-bound).

            Work-depth: W/D = 4 z_L k / (lv_f + lv_b), low: depth limits parallel speed-up
            (``Placement.SEQUENTIAL_SWEEP``).

    Example:
        >>> import torch
        >>> from torchalg.sparse.preconditioners.ic0 import sparse_ic0
        >>> matrix = (torch.eye(3, dtype=torch.float64) * 2.0).to_sparse_csr()
        >>> L = sparse_ic0(matrix)
        >>> precond = ICholeskyPreconditioner()
        >>> precond.setup(L)
        >>> z = precond.apply(torch.ones(3, dtype=torch.float64))
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def __init__(self) -> None:
        """Register the (not yet stored) lower-triangular-factor buffer."""
        nn.Module.__init__(self)
        self._prepared: Prepared | None = None

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Store the sparse CSR lower triangular factor ``L`` (``matrix``) as a buffer.

        Args:
            matrix (torch.Tensor): Sparse CSR lower triangular factor ``L``,
                shape ``(n, n)``.
            context (PreconditionerContext | None): Ignored.
        """
        self._prepared = Prepared(matrix, build_sparse_cholesky_solve_cache(matrix))
        return self

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Solve ``(L @ L.T) z = r`` via forward/backward sparse triangular solves.

        Args:
            residual (torch.Tensor): Residual vector(s) ``r``, shape
                ``(n,)`` or ``(n, k)``.
            context (PreconditionerContext | None): Ignored (ICholesky
                doesn't need context).

        Returns:
            torch.Tensor: Preconditioned residual ``z = (L @ L.T)^{-1}r``.
        """
        return self._state().solves.solve(residual)
