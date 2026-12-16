"""Validated tensor types of the POD and Ritz pipeline: snapshots, trial span, coarse basis.

Each type checks its invariant once at construction and raises ``ValueError``; code that
holds one trusts it. ``eq=False`` keeps identity equality: comparing tensors elementwise
inside a dataclass ``__eq__`` is ambiguous.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from torchalg.utils.grad_mode import reject_autograd


def _require_strided_matrix(tensor: torch.Tensor, name: str) -> None:
    """Refuse a tensor that is not a strided 2-D matrix with at least one row and column."""
    if tensor.layout != torch.strided:
        raise ValueError(f"{name} must be a strided tensor, got layout {tensor.layout}")
    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got {tensor.ndim}-D")
    if 0 in tensor.shape:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(tensor.shape)}")


@dataclass(frozen=True, slots=True, eq=False)
class Snapshots:
    """A snapshot ensemble: ``N`` rows of ``n`` dofs, finite and not identically zero.

    Cost:
        ``W = O(N n)`` (the finiteness and zero tests), ``Q = O(V N n)``, ``D = O(1)``,
        ``L = 2`` and ``S = 2`` (two host reads), with ``V = 8`` bytes per ``float64``.

    Attributes:
        rows (torch.Tensor): Strided matrix of shape ``(N, n)``, one snapshot per row.

    Raises:
        ValueError: If ``rows`` is not a non-empty strided 2-D floating-point tensor, holds a
            non-finite entry, or is all zero.
        AutogradUnsupported: If ``rows`` is tracked by autograd.
    """

    rows: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the layout, shape and entries once."""
        reject_autograd(self.rows)
        _require_strided_matrix(self.rows, "snapshots")
        if not self.rows.is_floating_point():
            raise ValueError(f"snapshots must be floating point, got dtype {self.rows.dtype}")
        if not bool(torch.isfinite(self.rows).all()):
            raise ValueError("snapshots must be finite")
        if not bool(self.rows.any()):
            raise ValueError("snapshots must not be all zero")

    def scaled(self, row_scales: torch.Tensor) -> Snapshots:
        """Snapshots with row ``k`` multiplied by ``row_scales[k]``: a weighted covariance.

        ``S'^T S' = sum_k scale_k^2 e_k e_k^T``. The result is validated like any ensemble, so
        scales that zero every row or produce a non-finite entry raise here and not in the fit.
        See ``preconditioners.implementations.pod.weighting`` for the schemes that compute the
        scales.

        Cost:
            ``W = O(N n)`` (the product plus the validation scans), ``Q = O(V N n)``, ``D = O(1)``,
            ``L = 4`` and ``S = 2`` (the two validation host reads), with ``N`` snapshots of ``n``
            dofs and ``V = 8`` bytes per ``float64``.

        Args:
            row_scales (torch.Tensor): Per-snapshot scale of shape ``(N,)``, cast to the rows'
                dtype and device.

        Returns:
            Snapshots: The scaled ensemble.

        Raises:
            ValueError: If ``row_scales`` does not have shape ``(N,)`` or the scaled rows are
                non-finite or all zero.
            AutogradUnsupported: If ``row_scales`` is tracked by autograd.
        """
        n_samples = self.rows.shape[0]
        if row_scales.shape != (n_samples,):
            raise ValueError(
                f"row_scales must have shape ({n_samples},), got {tuple(row_scales.shape)}"
            )
        scales = row_scales.to(dtype=self.rows.dtype, device=self.rows.device)
        return Snapshots(self.rows * scales.unsqueeze(-1))


@dataclass(frozen=True, slots=True, eq=False)
class TrialSpan:
    """A trial subspace of ``R^n``: a full-column-rank basis, not necessarily orthonormal.

    The span holds only the basis. The Gram factor a Rayleigh-Ritz reduction needs depends on
    the Ritz metric (``Q^T Q``, ``Q^T D Q``, ...), so ``select_ritz`` computes it for the metric
    it is given. Full column rank is checked once here through a Cholesky factorization of
    ``Q^T Q``, which is discarded.

    Cost:
        ``W = 2 n r^2 + r^3 / 3`` (Gram product and Cholesky), ``Q = O(V (n r + r^2))``,
        ``D = O(r)`` (the Cholesky chain), ``L = 2`` and ``S = 1`` (the factorization status
        read), with ``r`` columns of ``n`` dofs and ``V = 8`` bytes per ``float64``.

    Attributes:
        basis (torch.Tensor): Strided floating-point ``(n, r_t)`` matrix with ``r_t >= 1``.

    Raises:
        ValueError: If ``basis`` is not a non-empty strided 2-D floating-point tensor, holds a
            non-finite entry, or has dependent columns (the message names the first one).
        AutogradUnsupported: If ``basis`` is tracked by autograd.
    """

    basis: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the layout, dtype and column rank once."""
        reject_autograd(self.basis)
        _require_strided_matrix(self.basis, "basis")
        if not self.basis.is_floating_point():
            raise ValueError(f"basis must be floating point, got dtype {self.basis.dtype}")
        if not bool(torch.isfinite(self.basis).all()):
            raise ValueError("basis must be finite")
        _, info = torch.linalg.cholesky_ex(self.basis.mT @ self.basis)
        failed = int(info)
        if failed > 0:
            raise ValueError(
                f"basis has dependent columns: column {failed - 1} (0-based) lies in the "
                "span of the columns before it"
            )


@dataclass(frozen=True, slots=True, eq=False)
class CoarseBasis:
    """The only coarse-space basis the POD coarsening accepts: ``(n, r)`` with ``1 <= r <= n``.

    Attributes:
        basis (torch.Tensor): Strided finite matrix, ``r`` columns of ``n`` dofs.

    Raises:
        ValueError: If ``basis`` is not a non-empty strided 2-D tensor, has more columns than
            rows, or holds a non-finite entry.
        AutogradUnsupported: If ``basis`` is tracked by autograd.
    """

    basis: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the layout, shape and entries once."""
        reject_autograd(self.basis)
        _require_strided_matrix(self.basis, "coarse basis")
        n_dofs, width = self.basis.shape
        if width > n_dofs:
            raise ValueError(f"coarse basis needs r <= n, got {width} columns for {n_dofs} dofs")
        if not bool(torch.isfinite(self.basis).all()):
            raise ValueError("coarse basis must be finite")
