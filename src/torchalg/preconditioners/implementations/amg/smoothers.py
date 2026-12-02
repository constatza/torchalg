"""Multigrid smoothers.

Ported from ``neuralls.domain.solver.preconditioners.implementations.amg.smoothers``
with ``NDArray`` translated to ``torch.Tensor`` and
dense ``torch`` ops replacing numpy. A smoother object holds only configuration
(the Jacobi damping override); ``prepare(A)`` binds it to one level matrix and does
every matrix-dependent one-off computation there (diagonal inverse, spectral-radius
damping, triangular factors), returning a ``PreparedSmoother`` that only sweeps.
No ``nn.Module`` inheritance is needed for the same reason ``CoarseningStrategy``/
``MultigridCycle`` implementations don't need it: no tensor buffers to move under
``.to(device/dtype)``; the prepared state lives on the hierarchy level.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from torchalg.multigrid.block_relaxation import PreparedBlockGaussSeidel, block_pseudo_inverses
from torchalg.preconditioners.base import Placement

from ._jacobi_omega import RELAXATION_NOMINAL, jacobi_omega
from ._multicolor import PreparedMulticolorGaussSeidel, prepare_multicolor_gauss_seidel
from ._relaxation import (
    PreparedForwardBackwardGaussSeidel,
    PreparedSymmetricGaussSeidel,
    prepare_symmetric_gauss_seidel,
)

if TYPE_CHECKING:
    from .protocols import MultigridSmoother, PreparedSmoother

_NEAR_ZERO_DIAGONAL_TOL = 1e-14
"""Diagonal entries with magnitude below this are excluded from the Jacobi
update (treated as a zero step for that component)."""


class SmootherBase(ABC):
    """Base class for fixed-step iterative error dampers used in multigrid cycles.

    Smoothers are stationary iterative methods applied for a fixed number of steps
    rather than to convergence. Their role is to damp high-frequency error components
    on a single grid level, complementing the coarse-grid correction. They satisfy
    the ``MultigridSmoother`` protocol structurally (parallel nominative/structural
    hierarchies; no import dependency between them).

    Note:
        This ABC and ``MultigridSmoother`` (Protocol) are intentionally separate:
        the Protocol provides structural typing for cycle extension points; this ABC
        provides the concrete implementation hierarchy for shared documentation and
        type-safe subclassing.

    Attributes:
        placement (Placement): What bounds one sweep; each concrete smoother sets it.
    """

    placement: Placement

    @abstractmethod
    def prepare(self, A: torch.Tensor) -> PreparedSmoother:
        """Bind the smoother to ``A``, doing all matrix-dependent work once.

        Args:
            A (torch.Tensor): System matrix on this level (n x n), dense.

        Returns:
            PreparedSmoother: Smoother whose sweeps reuse the prepared state.
        """


@dataclass(frozen=True, slots=True)
class PreparedJacobi:
    """Weighted Jacobi bound to one matrix: ``x <- x + diag_inv * (rhs - A x)``.

    Cost:
        Setup: none of its own (``W = 0``, ``D = 0``, ``L = 0``, ``S = 0``); it is
        constructed with a ready ``diag_inv`` by ``JacobiSmoother.prepare``, which
        carries the work.
        Apply, one sweep of ``smooth``, dense ``(n, n)`` level matrix, ``k`` columns,
        ``V = 8`` bytes per ``float64``: ``W = 2n^2 k + 3nk`` (the dense matvec, then
        subtract, scale and add), ``Q = V(n^2 + 11nk)`` (the matrix read once, the
        ``n x k`` operands of four kernels), ``D = ceil(log2 n) + 4`` (the matvec's row
        reduction, then three dependent elementwise kernels), ``L = 4`` and ``S = 0``.
        ``smooth_from_zero`` with ``s`` sweeps skips the first matvec:
        ``W = nk + (s - 1)(2n^2 k + 3nk)``, ``L = 1 + 4(s - 1)``. ``residual`` is one
        matvec and a subtraction: ``W = 2n^2 k + nk``, ``L = 2``.
        Roofline: a sweep's ``W/Q`` is about 0.25 flop per byte for ``k = 1``
        (memory-bound on the matrix read).
        Work-depth: ``W/D = 2n^2 k / log2 n``, ample parallelism (``SPMV_BOUND``).

    Attributes:
        matrix (torch.Tensor): The level matrix ``A``, shape ``(n, n)``.
        diag_inv (torch.Tensor): ``omega / diag(A)``, zero where the diagonal is
            near zero, shape ``(n,)``. The damping is already folded in.
    """

    matrix: torch.Tensor
    diag_inv: torch.Tensor

    def residual(self, rhs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return ``rhs - A x`` with the bound level matrix.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape as ``rhs``.

        Returns:
            torch.Tensor: Residual, same shape as ``rhs``.
        """
        return rhs - self.matrix @ x

    def _scale_for(self, rhs: torch.Tensor) -> torch.Tensor:
        return self.diag_inv.unsqueeze(-1) if rhs.ndim == 2 else self.diag_inv

    def smooth(self, rhs: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` weighted Jacobi iterations from ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate (not modified), same shape as ``rhs``.
            steps (int): Number of sweeps.

        Returns:
            torch.Tensor: Updated iterate after ``steps`` sweeps.
        """
        scale = self._scale_for(rhs)
        for _ in range(steps):
            x = x + scale * (rhs - self.matrix @ x)
        return x

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` weighted Jacobi iterations from the zero iterate.

        The first sweep is ``diag_inv * rhs`` (no ``A @ 0`` matvec).

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            steps (int): Number of sweeps.

        Returns:
            torch.Tensor: Iterate after smoothing, same shape as ``rhs``.
        """
        if steps == 0:
            return torch.zeros_like(rhs)
        scale = self._scale_for(rhs)
        x = scale * rhs
        for _ in range(steps - 1):
            x = x + scale * (rhs - self.matrix @ x)
        return x


class JacobiSmoother(SmootherBase):
    """Weighted Jacobi smoother: x <- x + omega * D^{-1} (rhs - Ax).

    Applies ``steps`` stationary Jacobi iterations with damping omega, which must
    stay below ``2 / rho(D^{-1}A)`` for the iteration to converge.

    Cost:
        Setup, ``prepare`` on a dense ``(n, n)`` matrix, ``V = 8`` bytes per
        ``float64``: with the default ``omega = None`` the damping is ``1 / rho``,
        estimated by ``jacobi_spectral_radius``: ``D^-1 A`` (``W = n^2 + n``,
        ``Q = 2Vn^2``), then ``P`` Arnoldi passes of ``m = min(n, 15)`` steps
        (``P`` usually 1 to 2, see ``utils.spectral.approximate_spectral_radius``), so
        ``W = n^2 + P(2n^2 m + 4nm(m + 1)) + O(n)``, ``Q`` about ``V n^2 (2 + Pm)``,
        ``D = O(P m log n)`` (the Krylov steps are a dependent chain),
        ``L = O(P m)`` on a GPU (block Gram-Schmidt) and ``O(P m^2)`` on the CPU
        (modified), and ``S = P`` (one Hessenberg copy per pass). The estimate is
        memoized per matrix object, so a level whose aggregation coarsening already
        smoothed its prolongator with the same estimate pays none of it here.
        An explicit ``omega`` leaves the damped diagonal inverse: ``W = 2n``
        (comparison, division), ``Q = 5Vn``, ``D = 3``, ``L = 5`` and ``S = 0``.
        Apply, one sweep: ``PreparedJacobi``'s, ``W = 2n^2 k + 3nk``,
        ``D = ceil(log2 n) + 4``, ``L = 4`` and ``S = 0``.

    Args:
        omega (float | torch.Tensor | None): Damping factor. ``None``
            (default) is the relaxation rule ``1 / rho(D^{-1}A)`` (PyAMG's),
            estimated once per matrix inside ``prepare`` (see ``_jacobi_omega``);
            a float or 0-d tensor fixes it (0.67 ~= 2/3 is ``4/(3 rho)`` for
            ``rho ~= 2``) - a tensor is accepted so callers holding an
            already-computed spectral-radius-derived value never have to
            round-trip it through Python before passing it back in.
        nominal (float): Numerator of the spectral rule: ``RELAXATION_NOMINAL``
            (default, ``1 / rho``, PyAMG's relaxation default) or ``SMOOTHING_NOMINAL``
            (``(4/3) / rho``, the minimax damping over ``[rho/2, rho]``), the SA
            presets' default.

    Attributes:
        placement (Placement): ``SPMV_BOUND``; a sweep is one matvec plus vector updates.

    References:
        - Young, D. M. (1954). Iterative methods for solving partial difference
          equations of elliptic type. Trans. Amer. Math. Soc., 76, 92-111.
        - Vanek, P., Mandel, J., & Brezina, M. (1996). Algebraic multigrid by
          smoothed aggregation for second and fourth order elliptic problems.
          Computing, 56(3), 179-196. Section 3: omega = 4 / (3 * rho(D^{-1}A)).
        - Briggs, W. L., Henson, V. E., & McCormick, S. F. (2000). *A Multigrid
          Tutorial* (2nd ed.). SIAM. doi:10.1137/1.9780898719505. §2: weighted Jacobi
          with omega = 2/3 damps the oscillatory modes of the 1-D model problem
          (rho = 2) by 1/3, the ``SMOOTHING_NOMINAL`` rule.
    """

    placement = Placement.SPMV_BOUND

    def __init__(
        self, omega: float | torch.Tensor | None = None, *, nominal: float = RELAXATION_NOMINAL
    ) -> None:
        """Store the Jacobi damping override and the spectral rule's numerator.

        Args:
            omega (float | torch.Tensor | None): Damping factor, or ``None`` for
                ``nominal / rho``.
            nominal (float): Numerator of the spectral rule: ``RELAXATION_NOMINAL``
                (``1 / rho``) or ``SMOOTHING_NOMINAL`` (``(4/3) / rho``).
        """
        self._omega = omega
        self._nominal = nominal

    def prepare(self, A: torch.Tensor) -> PreparedJacobi:
        """Resolve the damping and the damped diagonal inverse of ``A``, eagerly.

        Args:
            A (torch.Tensor): System matrix (n x n), dense.

        Returns:
            PreparedJacobi: Jacobi sweeps bound to ``A``.
        """
        diag = torch.diagonal(A)
        omega = jacobi_omega(A, self._nominal, self._omega)
        diag_inv = torch.where(
            diag.abs() > _NEAR_ZERO_DIAGONAL_TOL,
            omega / diag,
            torch.zeros_like(diag),
        )
        return PreparedJacobi(matrix=A, diag_inv=diag_inv)


class GaussSeidelSmoother(SmootherBase):
    """Symmetric Gauss-Seidel smoother: one forward then one backward sweep per step.

    The smoother PyAMG's adaptive SA uses by default (``('gauss_seidel',
    {'sweep': 'symmetric'})``); with equal pre- and post-smoothing counts the
    resulting cycle is symmetric, so plain PCG is valid. Rows with a zero
    diagonal are left unchanged.

    Cost:
        Setup, ``prepare`` on a dense ``(n, n)`` matrix: ``prepare_symmetric_gauss_seidel``,
        with no zero diagonal ``W = 0`` (two strict-triangle copies),
        ``Q = 4Vn^2``, ``D = 3``, ``L = 8`` and ``S = 2`` (one frozen-row test per
        direction); see that function for frozen rows.
        Apply, one symmetric iteration, ``k`` columns: ``PreparedSymmetricGaussSeidel``'s,
        ``W = 6n^2 k + 2nk``, ``D = 2(n + ceil(log2 n) + 2)``, ``L = 6`` and ``S = 0``.

    Attributes:
        placement (Placement): ``SEQUENTIAL_SWEEP``; each sweep is a chain of dependent
            triangular solves.
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def prepare(self, A: torch.Tensor) -> PreparedSymmetricGaussSeidel:
        """Build the forward and backward triangular systems of ``A`` once.

        Args:
            A (torch.Tensor): System matrix (n x n), dense.

        Returns:
            PreparedSymmetricGaussSeidel: Gauss-Seidel sweeps bound to ``A``.
        """
        return prepare_symmetric_gauss_seidel(A)


class ForwardBackwardGaussSeidelSmoother(SmootherBase):
    """Forward Gauss-Seidel pre-smoothing, backward post-smoothing (TOMS 2018 Section 7).

    The BootCMatch paper's smoother: "one sweep of forward/backward Gauss-Seidel
    relaxation was applied as pre/post-smoother"; with ``n_pre = n_post`` the cycle is
    symmetric. See ``PreparedForwardBackwardGaussSeidel`` for how the direction follows
    the cycle's pre/post role.

    Cost:
        Setup, ``prepare`` on a dense ``(n, n)`` matrix: ``prepare_symmetric_gauss_seidel``,
        ``W = 0``, ``Q = 4Vn^2``, ``D = 3``, ``L = 8`` and ``S = 2``.
        Apply, one sweep, ``k`` columns: ``PreparedForwardBackwardGaussSeidel``'s,
        ``W = 3n^2 k + nk``, ``D = n + ceil(log2 n) + 2``, ``L = 3`` and ``S = 0``.

    Attributes:
        placement (Placement): ``SEQUENTIAL_SWEEP``; each sweep is a chain of dependent
            triangular solves.
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def prepare(self, A: torch.Tensor) -> PreparedForwardBackwardGaussSeidel:
        """Build the forward and backward triangular systems of ``A`` once.

        Args:
            A (torch.Tensor): System matrix (n x n), dense.

        Returns:
            PreparedForwardBackwardGaussSeidel: Directional sweeps bound to ``A``.
        """
        return PreparedForwardBackwardGaussSeidel(prepare_symmetric_gauss_seidel(A))


class BlockGaussSeidelSmoother(SmootherBase):
    """Symmetric block Gauss-Seidel: each node's dofs solved together, PyAMG's SA default.

    PyAMG's ``smoothed_aggregation_solver`` smooths with ``('block_gauss_seidel',
    {'sweep': 'symmetric'})``, one block per node of the level's BSR storage: the fine
    level's dofs per node, a coarse level's candidate count. ``prepare_hierarchy`` hands
    each level's ``block_size`` to ``prepare_blocks``; one dof per node (and ``prepare``)
    is ``GaussSeidelSmoother``'s pointwise sweep. Larger blocks relax as pointwise
    Gauss-Seidel on ``M = D^+ A`` with identity diagonal blocks and right-hand side
    ``D^+ b`` (``multigrid.block_relaxation``), ``D^+`` the block pseudo-inverses.

    Cost:
        Setup, ``prepare_blocks`` on a dense ``(n, n)`` matrix, ``b`` dofs per node: the
        block pseudo-inverses (``n / b`` SVDs, ``W = O(nb^2)``, ``D = O(b^2)``), the
        block-row product ``D^+ A`` (``W = 2n^2 b``, ``D = ceil(log2 b) + 1``), the
        identity blocks and ``prepare_symmetric_gauss_seidel`` on ``M``; ``L = 14``,
        ``S = 2``.
        Apply, one symmetric iteration, ``k`` columns: ``GaussSeidelSmoother``'s on ``M``
        plus the right-hand-side scaling, ``W = 6n^2 k + 2nk + 2nbk``,
        ``D = 2(n + ceil(log2 n) + 2) + ceil(log2 b) + 1``, ``L = 7`` and ``S = 0``.

    Attributes:
        placement (Placement): ``SEQUENTIAL_SWEEP``; each sweep is a chain of dependent
            triangular solves.
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def prepare(self, A: torch.Tensor) -> PreparedSymmetricGaussSeidel:
        """Pointwise symmetric Gauss-Seidel on ``A``: one dof per node.

        Args:
            A (torch.Tensor): System matrix (n x n), dense.

        Returns:
            PreparedSymmetricGaussSeidel: Gauss-Seidel sweeps bound to ``A``.
        """
        return prepare_symmetric_gauss_seidel(A)

    def prepare_blocks(
        self, A: torch.Tensor, block_size: int
    ) -> PreparedSymmetricGaussSeidel | PreparedBlockGaussSeidel:
        """Invert ``A``'s diagonal blocks and prepare the sweeps on ``M`` once.

        Args:
            A (torch.Tensor): System matrix (n x n), dense, rows node-major.
            block_size (int): Dofs per node, dividing ``n``.

        Returns:
            PreparedSymmetricGaussSeidel | PreparedBlockGaussSeidel: Pointwise sweeps for
                one dof per node, block sweeps otherwise.
        """
        if block_size == 1:
            return self.prepare(A)
        n = A.shape[0]
        nodes = n // block_size
        blocks = A.reshape(nodes, block_size, nodes, block_size).diagonal(dim1=0, dim2=2)
        inverse = block_pseudo_inverses(blocks.permute(2, 0, 1))
        scaled = (inverse @ A.reshape(nodes, block_size, n)).reshape(n, n)
        identity = torch.eye(block_size, dtype=A.dtype, device=A.device)
        scaled.reshape(nodes, block_size, nodes, block_size).diagonal(dim1=0, dim2=2).copy_(
            identity.unsqueeze(-1).expand(block_size, block_size, nodes)
        )
        return PreparedBlockGaussSeidel(A, inverse, prepare_symmetric_gauss_seidel(scaled))


class MulticolorGaussSeidelSmoother(SmootherBase):
    """Multicolour symmetric Gauss-Seidel smoother: colour classes forward, then backward.

    Dense sibling of the sparse
    ``torchalg.sparse.preconditioners.amg.smoothers.MulticolorGaussSeidelSmoother``, with
    the same greedy colouring and update order (``_multicolor``); every row of one class
    updates at once. A different smoother from ``GaussSeidelSmoother`` (red-black on a
    5-point grid), so its cycles and iteration counts differ.

    Cost:
        Setup, ``prepare`` on a dense ``(n, n)`` matrix: ``prepare_multicolor_gauss_seidel``,
        ``W = O(n^2)``, ``D = O(nnz)``, ``L = O(c)`` and ``S = c + 1`` for ``c`` colours.
        Apply, one symmetric iteration, ``k`` columns: ``PreparedMulticolorGaussSeidel``'s,
        ``W = 4n^2 k + O(nk)``, ``D = 2c(ceil(log2 n) + 3)``, ``L = 12c`` and ``S = 0``.

    Attributes:
        placement (Placement): ``SPMV_BOUND``; each colour step is a product over the
            class's rows, ``2c`` steps per iteration.
    """

    placement = Placement.SPMV_BOUND

    def prepare(self, A: torch.Tensor) -> PreparedMulticolorGaussSeidel:
        """Colour ``A`` and split each class's rows once.

        Args:
            A (torch.Tensor): System matrix (n x n), dense.

        Returns:
            PreparedMulticolorGaussSeidel: Multicolour sweeps bound to ``A``.
        """
        return prepare_multicolor_gauss_seidel(A)


def resolve_jacobi_default(
    smoother: MultigridSmoother | None,
    smoother_omega: float | None,
    nominal: float = RELAXATION_NOMINAL,
) -> MultigridSmoother:
    """Select an injected smoother or construct the preset's Jacobi default.

    ``smoother_omega`` belongs specifically to the default Jacobi strategy;
    accepting it alongside an injected smoother would silently ignore user
    configuration.

    Args:
        smoother (MultigridSmoother | None): Explicit smoother strategy.
        smoother_omega (float | None): Damping for the Jacobi default.
        nominal (float): The Jacobi default's spectral-rule numerator when
            ``smoother_omega`` is ``None`` (``RELAXATION_NOMINAL`` or ``SMOOTHING_NOMINAL``).

    Returns:
        MultigridSmoother: The explicit strategy or a weighted-Jacobi smoother.

    Raises:
        ValueError: If both an explicit smoother and Jacobi damping are supplied.
    """
    if smoother is not None and smoother_omega is not None:
        raise ValueError("smoother_omega only applies when smoother is not provided")
    if smoother is not None:
        return smoother
    return JacobiSmoother(omega=smoother_omega, nominal=nominal)
