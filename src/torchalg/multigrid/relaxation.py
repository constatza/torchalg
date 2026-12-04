"""A fixed number of smoother sweeps from zero, used as a one-level preconditioner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

from torchalg.preconditioners.base import MatrixSetupPreconditioner, PreconditionerContext

if TYPE_CHECKING:
    import torch

    from .protocols import MultigridSmoother, PreparedSmoother


class RelaxationPreconditioner(MatrixSetupPreconditioner):
    """``M_s r``: ``s`` sweeps of a multigrid smoother on ``A x = r`` from ``x = 0``.

    With weighted Jacobi ``M_1 = (omega / rho) D^-1`` this is
    ``M_s = sum_{j < s} (I - M_1 A)^j M_1 = (I - S^s) A^-1``, ``S = I - M_1 A``: symmetric,
    and SPD while ``||S||_A < 1`` (``omega < 2``), so PCG may use it. It is the one-level
    operator of the deflation comparators (Tang, MacLachlan, Nabben & Vuik 2010):
    ``s = 1`` gives DPCG-1, and ``s = 2 nu`` gives DPCG-2nu, whose
    ``M_{2 nu} = M_nu + M_nu - M_nu A M_nu`` is the symmetrised smoother of a pod2g
    ``V(nu, nu)`` cycle with the same Jacobi sweep (their Thm 6.1). The smoother decides
    the matrix format: the dense or the sparse ``JacobiSmoother``.

    Cost:
        Symbols: ``s`` sweeps, ``z = nnz`` (``n^2`` dense), ``m`` the largest row count,
        ``k`` columns, ``V = 8`` bytes per ``float64``, ``w`` the index width.

        Setup:
            The smoother's ``prepare`` and nothing else: ``W = W_prepare``, ``Q = Q_prepare``, ``D =
            D_prepare``, ``L = L_prepare``, ``S = S_prepare`` (for Jacobi with the default damping
            this is the ``rho(D^-1 A)`` estimate; ``JacobiSmoother``'s Cost).

            Complexity: that of the smoother's ``prepare``, O(z) time and memory for Jacobi
            plus the Arnoldi estimate.

            Roofline: that of ``prepare`` (Arnoldi: memory-bound, W/Q below 1).

            Work-depth: that of ``prepare``.
        Apply, ``s`` sweeps of ``smooth_from_zero``, per call with ``k`` columns:
            The first sweep skips the product, so with Jacobi ``W = n k + (s - 1)(2 z + 3 n) k``,
            ``Q = (s - 1) (z (V + w) + 11 V n k) + 3 V n k``, ``D = 1 + (s - 1)(ceil(log2 m) + 4)``,
            ``L = 1 + 4 (s - 1)``, ``S = 0``. In work units (``1 WU = 2 z k``) the apply costs ``s -
            1`` WU plus ``O(n k)``.

            Complexity: O(s z k) time, O(n k) workspace.

            Roofline: W/Q is about 0.15 flop per byte sparse, 0.25 dense (memory-bound).

            Work-depth: W/D = (s - 1)(2 z + 3 n) k / D, parallel across rows within a sweep;
            the ``s`` sweeps are a dependent chain.

    Args:
        smoother: The smoother whose sweeps define ``M_s``.
        sweeps: Sweeps per application, ``s >= 1``.

    Raises:
        ValueError: If ``sweeps < 1``.
    """

    def __init__(self, smoother: MultigridSmoother, sweeps: int) -> None:
        """Store the smoother and sweep count; no matrix is bound until ``setup()``."""
        if sweeps < 1:
            raise ValueError(f"sweeps must be at least 1, got {sweeps}")
        self._smoother = smoother
        self._sweeps = sweeps
        self._prepared: PreparedSmoother | None = None
        self.placement = smoother.placement

    def setup(self, matrix: torch.Tensor, context: PreconditionerContext | None = None) -> Self:
        """Prepare the smoother for ``matrix``.

        Args:
            matrix (torch.Tensor): SPD system matrix, in the smoother's format.
            context (PreconditionerContext | None): Ignored.

        Returns:
            Self: This preconditioner, ready for ``apply``.
        """
        self._prepared = self._smoother.prepare(matrix)
        return self

    @property
    def is_ready(self) -> bool:
        """Whether ``setup`` has prepared the smoother."""
        return self._prepared is not None

    def apply(
        self, residual: torch.Tensor, context: PreconditionerContext | None = None
    ) -> torch.Tensor:
        """Return ``M_s residual``.

        Args:
            residual (torch.Tensor): Residual ``(n,)`` or block ``(n, k)``.
            context (PreconditionerContext | None): Ignored.

        Returns:
            torch.Tensor: ``s`` sweeps from zero, same shape as ``residual``.
        """
        if self._prepared is None:  # unreachable: the base class guards apply on is_ready
            raise RuntimeError("RelaxationPreconditioner.apply before setup")
        return self._prepared.smooth_from_zero(residual, self._sweeps)

    def __str__(self) -> str:
        """Name the smoother and sweep count."""
        return f"Relaxation({type(self._smoother).__name__}, sweeps={self._sweeps})"
