"""Deflation operators of deflated PCG (Tang, Nabben, Vuik & Erlangga 2009, DEF1).

For an SPD ``A`` and a full-column-rank deflation basis ``Z`` (``n x k``):
``E = Z^T A Z``, ``Q = Z E^-1 Z^T`` and ``P = I - A Q``. ``P`` is a projection with
``P A Z = 0`` and ``P A = A P^T``, so ``P A`` is symmetric positive semidefinite with
the ``k`` deflated modes mapped to zero. ``A Z`` and the Cholesky factor of ``E`` are
formed once; every application then costs two thin products and a ``k x k`` solve, and
never forms ``P``. The matrix enters only through ``A @ Z``, so a strided or a sparse
CSR ``A`` is accepted alike.

References:
    - Tang, J. M., Nabben, R., Vuik, C., & Erlangga, Y. A. (2009). Comparison of
      two-level preconditioners derived from deflation, domain decomposition and
      multigrid methods. J. Sci. Comput. 39(3), 340-370.
    - Tang, J. M., MacLachlan, S. P., Nabben, R., & Vuik, C. (2010). A comparison of
      two-level preconditioners based on multigrid and deflation. SIAM J. Matrix Anal.
      Appl. 31(4), 1715-1739.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from torchalg.utils.validation import is_symmetric_within_rounding, projection_rounding_scale


def _min_pivot_ratio(dtype: torch.dtype) -> float:
    """Smallest accepted ``L_ii^2 / E_ii`` in ``build``.

    ``L_ii^2 / E_ii`` is the squared sine of the angle, in the ``E``-inner product, between basis
    column ``i`` and the span of the earlier columns. A duplicated column leaves a rounding-level
    ratio (about ``eps``), an orthonormal ``Z`` leaves a ratio of order 1, and ``sqrt(eps)`` is the
    cutoff between them. It therefore rejects a column with sine squared at most ``sqrt(eps)``
    (about ``1.5e-8`` in float64, an angle of about ``1.2e-4`` rad), so strongly correlated columns
    are refused as well as exactly dependent ones. It does not measure the conditioning of ``E``:
    an orthonormal ``Z`` with a widely spread diagonal ``E`` is never rejected.
    """
    return float(torch.finfo(dtype).eps) ** 0.5


@dataclass(frozen=True, slots=True)
class Deflation:
    """``P = I - A Z E^-1 Z^T`` and ``Q = Z E^-1 Z^T`` for one matrix and basis.

    Cost:
        Symbols: ``z = nnz`` (``n^2`` dense), ``k`` basis columns, ``r`` applied columns,
        ``V = 8`` bytes per ``float64``, ``w`` the index width of a sparse matrix.

        Setup (``build``):
            ``W = 2zk + 2nk^2 + k^3 / 3 + z + 2nk + O(k^2)`` (``A Z``, ``E = Z^T (A Z)``, its
            Cholesky factor, the symmetry test's rounding scale ``projection_rounding_scale``, and
            the ``k x k`` symmetry and pivot checks), ``Q = z (V + w) + V (3nk + 2k^2)`` (the matrix
            read once, ``Z`` twice, ``A Z`` written and read) plus ``O(V k^2)``, ``D = ceil(log2 n)
            + O(k)`` (the Cholesky chain over ``k`` columns), ``L = O(1)`` and ``S = 3`` host reads
            (the symmetry verdict, ``int(info)``, the pivot verdict).

            Complexity: O(z k + n k^2 + k^3) time, O(n k + k^2) memory (``Z``, ``A Z`` and
            the factor are stored).

            Roofline: W/Q is about ``2 z k / (z (V + w))`` = k / 6 flops per byte on
            the ``A Z`` product (``w = 4``), so memory-bound for small ``k`` and approaching
            compute-bound as ``k`` grows (the ``n k^2`` Gram product has W/Q = k / 8).

            Work-depth: W/D is large (the products are parallel); the ``k`` Cholesky steps
            are the only chain.
        Apply, per call on ``r`` columns:
            One of ``project``, ``project_transpose`` or ``coarse_correction``: ``W = 4nkr + 2k^2 r
            + nr`` (two thin products, the two triangular solves, the update), ``Q = V (2nk + O(nr)
            + k^2)``, ``D = 2 ceil(log2 n) + 2k + O(1)``, ``L = 5`` and ``S = 0``.

            Complexity: O(n k r + k^2 r) time, O(k r + n r) workspace.

            Roofline: W/Q is about ``4nkr / (V (2nk + 3nr))``, which at ``r = 1`` is about
            ``k / (4k + 6)`` flop per byte (0.25 for ``k >> 1``; memory-bound on the two thin
            ``n x k`` reads), growing with ``r``.

            Work-depth: W/D = (4nk + 2k^2) r / D is large for ``n >> k``: the thin products
            are parallel; the ``k x k`` triangular solves are the dependent chain.

    Attributes:
        basis: ``Z``, shape ``(n, k)``.
        operator_basis: ``A Z``, shape ``(n, k)``.
        coarse_factor: Lower Cholesky factor of ``E = Z^T A Z``, shape ``(k, k)``.
    """

    basis: torch.Tensor
    operator_basis: torch.Tensor
    coarse_factor: torch.Tensor

    @classmethod
    def build(cls, matrix: torch.Tensor, basis: torch.Tensor) -> Deflation:
        """Form ``A Z`` and factor ``E = Z^T A Z``.

        Args:
            matrix: SPD system matrix, strided or sparse CSR, shape ``(n, n)``.
            basis: Deflation basis ``Z`` of full column rank, shape ``(n, k)``.

        Returns:
            Deflation: The operators for ``matrix`` and ``basis``.

        Raises:
            ValueError: If ``basis`` is not an ``(n, k)`` block with ``k >= 1``, or if
                ``E`` is not symmetric to rounding (``matrix`` is nonsymmetric on the span
                of ``basis``).
            torch.linalg.LinAlgError: If ``E`` is not positive definite, or a column's
                pivot ratio is at most ``sqrt(eps)`` (see ``_min_pivot_ratio``): ``Z`` is
                rank deficient or nearly so, or ``A`` is not SPD on its span.
        """
        if basis.ndim != 2 or basis.shape[0] != matrix.shape[0] or basis.shape[1] == 0:
            raise ValueError(
                f"basis must have shape ({matrix.shape[0]}, k) with k >= 1, "
                f"got {tuple(basis.shape)}"
            )
        operator_basis = matrix @ basis
        coarse = basis.mT @ operator_basis
        if not is_symmetric_within_rounding(coarse, projection_rounding_scale(matrix, basis)):
            raise ValueError("matrix must be symmetric")
        factor, info = torch.linalg.cholesky_ex(coarse)  # reads the lower triangle only
        if int(info) > 0 or bool(
            (
                torch.diagonal(factor) ** 2
                <= _min_pivot_ratio(coarse.dtype) * torch.diagonal(coarse)
            ).any()
        ):
            raise torch.linalg.LinAlgError(
                "E = Z^T A Z is not positive definite: Z is rank deficient or A is not SPD on its span"
            )
        return cls(basis=basis, operator_basis=operator_basis, coarse_factor=factor)

    def _coarse_solve(self, coefficients: torch.Tensor) -> torch.Tensor:
        """``E^-1 c`` for ``c`` of shape ``(k,)`` or ``(k, r)``."""
        if coefficients.ndim == 1:
            return torch.cholesky_solve(coefficients.unsqueeze(-1), self.coarse_factor).squeeze(-1)
        return torch.cholesky_solve(coefficients, self.coarse_factor)

    def project(self, vectors: torch.Tensor) -> torch.Tensor:
        """``P v = v - A Z E^-1 Z^T v`` for ``v`` of shape ``(n,)`` or ``(n, r)``."""
        return vectors - self.operator_basis @ self._coarse_solve(self.basis.mT @ vectors)

    def project_transpose(self, vectors: torch.Tensor) -> torch.Tensor:
        """``P^T v = v - Z E^-1 (A Z)^T v`` for ``v`` of shape ``(n,)`` or ``(n, r)``."""
        return vectors - self.basis @ self._coarse_solve(self.operator_basis.mT @ vectors)

    def coarse_correction(self, vectors: torch.Tensor) -> torch.Tensor:
        """``Q v = Z E^-1 Z^T v`` for ``v`` of shape ``(n,)`` or ``(n, r)``."""
        return self.basis @ self._coarse_solve(self.basis.mT @ vectors)


@dataclass(frozen=True, slots=True)
class DeflatedOperator:
    """``v -> P A v``, the operator deflated PCG iterates with.

    A callable for the torch loop; ``pcg_plan`` reads ``matrix`` and ``deflation`` off it
    to run the same operator in the native loop instead.

    Attributes:
        matrix: SPD system matrix ``A`` the deflation was built for.
        deflation: Its ``A Z`` and the factor of ``E``.
    """

    matrix: torch.Tensor
    deflation: Deflation

    def __call__(self, vector: torch.Tensor) -> torch.Tensor:
        """``P A v`` for ``v`` of shape ``(n,)``."""
        return self.deflation.project(self.matrix @ vector)
