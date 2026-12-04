"""Multigrid smoothers, sparse-CSR siblings.

Sparse-only counterparts of ``preconditioners.implementations.amg.smoothers``'s
``JacobiSmoother``/``GaussSeidelSmoother`` (dense; kept separate).
Same algorithm, separate implementation, tested against the dense result: the
sparse tree never imports the dense tree (enforced by ``tach.toml``). A smoother object holds only
configuration; ``prepare(A)`` does every matrix-dependent one-off computation
(diagonal inverse and spectral-radius damping for Jacobi, level schedules and
strict-triangle split for Gauss-Seidel) and returns the object that sweeps.
Only sparse CSR input is ever prepared - no ``is_sparse_csr`` branch anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from torchalg.multigrid.block_relaxation import PreparedBlockGaussSeidel, block_pseudo_inverses
from torchalg.preconditioners.base import Placement
from torchalg.sparse.kernels.diagonal import sparse_diagonal
from torchalg.utils.csr_index import compact_csr_indices

from ._gauss_seidel import (
    PreparedForwardBackwardGaussSeidel,
    SweepProducts,
    SymmetricGaussSeidel,
    prepare_csr_gauss_seidel,
    prepare_forward_backward_gauss_seidel,
)
from ._jacobi_omega import RELAXATION_NOMINAL, jacobi_omega

if TYPE_CHECKING:
    from torchalg.multigrid.protocols import MultigridSmoother

_NEAR_ZERO_DIAGONAL_TOL = 1e-14
"""Diagonal entries with magnitude below this are excluded from the Jacobi
update (treated as a zero step for that component)."""


@dataclass(frozen=True, slots=True)
class PreparedJacobi:
    """Weighted Jacobi bound to one sparse CSR matrix.

    Cost:
        Setup: construction only binds two tensors, ``W = 0``, ``D = 0``, ``L = 0``,
        ``S = 0``; the matrix-dependent work is ``JacobiSmoother.prepare``'s.
        Apply, one sweep ``x + D^-1 omega (rhs - A x)``, ``k`` columns, ``z = nnz``,
        ``m`` the largest row count, ``w`` the index width, ``V = 8`` bytes per
        ``float64``: ``W = (2z + 3n)k`` (SpMV, subtract, scale, add),
        ``Q = z(V + w) + (n + 1)w + 11Vnk`` (the SpMV reads ``A`` and ``x`` and writes
        ``A x``; the three vector kernels read two operands and write one),
        ``D = ceil(log2 m) + 4``, ``L = 4`` and ``S = 0``. ``smooth_from_zero``'s first
        sweep is one scaling (``W = nk``, ``L = 1``); ``residual`` is the SpMV and the
        subtraction (``W = (2z + n)k``, ``L = 2``).
        Roofline: ``W/Q`` is about 0.15 flop per byte with 4-byte indices
        (memory-bound).
        Work-depth: ``W/D`` is about ``2zk / log2 m``, fully parallel across rows,
        which is why Jacobi-smoothed cycles are ``SPMV_BOUND`` and may run on a GPU.

    Attributes:
        matrix (torch.Tensor): Sparse CSR matrix ``A``, shape ``(n, n)``, with int32
            indices where it fits (``utils.csr_index``), since every sweep and
            residual multiplies by it.
        diag_inv (torch.Tensor): ``omega / diag(A)`` with ``0`` where the
            diagonal is (near) zero, shape ``(n,)``.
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

    def _scale(self, residual: torch.Tensor) -> torch.Tensor:
        """``diag_inv * residual`` for a vector ``(n,)`` or a block ``(n, k)``."""
        if residual.ndim == 1:
            return self.diag_inv * residual
        return self.diag_inv.unsqueeze(-1) * residual

    def smooth(self, rhs: torch.Tensor, x: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` sweeps ``x <- x + omega D^-1 (rhs - A x)`` from ``x``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            x (torch.Tensor): Current iterate, same shape; not modified.
            steps (int): Number of sweeps.

        Returns:
            torch.Tensor: Updated iterate, same shape as ``x``.
        """
        if steps == 0:
            return x.clone()
        for _ in range(steps):
            x = x + self._scale(rhs - self.matrix @ x)
        return x

    def smooth_from_zero(self, rhs: torch.Tensor, steps: int) -> torch.Tensor:
        """Apply ``steps`` sweeps from the zero guess, skipping the first ``A @ 0``.

        Args:
            rhs (torch.Tensor): Right-hand side, shape ``(n,)`` or ``(n, k)``.
            steps (int): Number of sweeps.

        Returns:
            torch.Tensor: Iterate after ``steps`` sweeps, same shape as ``rhs``.
        """
        if steps == 0:
            return torch.zeros_like(rhs)
        x = self._scale(rhs)
        for _ in range(steps - 1):
            x = x + self._scale(rhs - self.matrix @ x)
        return x


class JacobiSmoother:
    """Weighted Jacobi smoother for sparse CSR matrices: x <- x + omega * D^{-1} (rhs - Ax).

    Sparse-CSR sibling of the dense
    ``preconditioners.implementations.amg.smoothers.JacobiSmoother``.

    Args:
        omega (float | torch.Tensor | None): Damping factor. ``None``
            (default) is the spectral rule ``nominal / rho(D^{-1}A)``, estimated
            in ``prepare`` (never during sweeps); a float or 0-d tensor fixes it.
        nominal (float): Numerator of the spectral rule: ``RELAXATION_NOMINAL``
            (default, ``1 / rho``, PyAMG's relaxation default) or ``SMOOTHING_NOMINAL``
            (``(4/3) / rho``, the minimax damping over ``[rho/2, rho]``; Briggs,
            Henson & McCormick 2000, §2), the SA presets' default.

    Cost:
        Setup (``prepare``, once per matrix), ``z = nnz``, ``m`` the largest row
        count: the diagonal, ``omega`` and ``omega / diag`` cost ``W = z + 3n``,
        ``Q = O(z(V + w))``, ``D = m + O(1)``, ``L = 16`` and ``S = 0`` for a fixed
        ``omega``. The default ``omega = 1 / rho(D^-1 A)`` adds one Arnoldi estimate
        on a memo miss (``jacobi_spectral_radius``'s Cost: ``P`` passes of
        ``m_A = 15`` steps, ``W = z + n + P(2z m_A + 4n m_A(m_A + 1))``,
        ``D = P m_A (ceil(log2 n) + 1) * O(1)``, ``L = O(P m_A)`` on a GPU and
        ``O(P m_A^2)`` on the CPU, ``S = P``); an aggregation-coarsened level has
        already paid it for the same matrix, so its smoother adds nothing.
        Apply, one sweep of the returned ``PreparedJacobi``, ``k`` columns:
        ``W = (2z + 3n)k``, ``D = ceil(log2 m) + 4``, ``L = 4``, ``S = 0``.

    Attributes:
        placement (Placement): ``SPMV_BOUND``; a sweep is one SpMV plus vector updates.
    """

    placement = Placement.SPMV_BOUND

    def __init__(
        self, omega: float | torch.Tensor | None = None, *, nominal: float = RELAXATION_NOMINAL
    ) -> None:
        """Store the Jacobi damping factor and the spectral rule's numerator.

        Args:
            omega (float | None): Damping factor, or ``None`` for ``nominal / rho``.
            nominal (float): Numerator of the spectral rule: ``RELAXATION_NOMINAL``
                (``1 / rho``) or ``SMOOTHING_NOMINAL`` (``(4/3) / rho``).
        """
        self._omega = omega
        self._nominal = nominal

    def prepare(self, A: torch.Tensor) -> PreparedJacobi:
        """Extract the diagonal and resolve the damping, once, for ``A``.

        Args:
            A (torch.Tensor): System matrix (n x n), sparse CSR.

        Returns:
            PreparedJacobi: Jacobi sweeps bound to ``A``.
        """
        diag = sparse_diagonal(A)
        omega = jacobi_omega(A, self._nominal, self._omega)
        diag_inv = torch.where(
            diag.abs() > _NEAR_ZERO_DIAGONAL_TOL,
            omega / diag,
            torch.zeros_like(diag),
        )
        return PreparedJacobi(matrix=compact_csr_indices(A), diag_inv=diag_inv)


class GaussSeidelSmoother:
    """Symmetric Gauss-Seidel smoother for sparse CSR matrices.

    Sparse-CSR sibling of the dense
    ``preconditioners.implementations.amg.smoothers.GaussSeidelSmoother``.
    No factorization step: each sweep is a direct triangular solve against
    ``A``'s own entries; ``prepare`` splits ``A`` and prepares the vendor
    triangular solves once. Its sweeps take their strict-triangle products from
    the solves (``SweepProducts.FROM_SOLVES``), within rounding of the explicit
    products. On the CPU a float64 matrix gets the native sweeps instead
    (``GAUSS_SEIDEL_BY_DEVICE``, ``NativeSymmetricGaussSeidel``'s Cost); the costs below
    are the torch sweeps'.

    Cost:
        Setup (``prepare``, once per matrix) is ``prepare_csr_gauss_seidel`` with
        ``FROM_SOLVES``, ``z = nnz``: ``W = 3z + O(n)`` (three diagonal scatters; the
        split only moves entries), ``Q = O(z(V + w))``, ``D = O(log z)``, ``L = 89``
        and ``S = 19`` (the masked selects and bincounts that size the triangle
        extractions, and the pivot tests).
        Apply, one symmetric iteration (forward plus backward sweep), ``k`` columns,
        ``lv_f`` and ``lv_b`` the dependency levels of ``D + L`` and ``D + U``:
        ``W = (2z + 7n)k`` (two vendor triangular solves and three vector kernels),
        plus ``(z - n)k`` once per ``smooth`` call for ``U x``, ``D = lv_f + lv_b + 3``,
        ``L = 5`` (plus one per call for ``U x``) and ``S = 0``; see
        ``PreparedSymmetricGaussSeidel`` for the bytes and the explicit-product sweep.

    Attributes:
        placement (Placement): ``SEQUENTIAL_SWEEP``; each sweep is a chain of dependent
            triangular solves.
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def prepare(self, A: torch.Tensor) -> SymmetricGaussSeidel:
        """Prepare symmetric Gauss-Seidel on ``A``.

        Args:
            A (torch.Tensor): System matrix (n x n), sparse CSR.

        Returns:
            SymmetricGaussSeidel: Symmetric Gauss-Seidel bound to ``A``.
        """
        return prepare_csr_gauss_seidel(A, SweepProducts.FROM_SOLVES)


class ForwardBackwardGaussSeidelSmoother:
    """Forward Gauss-Seidel pre-smoothing, backward post-smoothing (TOMS 2018 Section 7).

    Sparse-CSR sibling of the dense ``smoothers.ForwardBackwardGaussSeidelSmoother``.
    The BootCMatch paper's smoother: "one sweep of forward/backward Gauss-Seidel
    relaxation was applied as pre/post-smoother"; with ``n_pre = n_post`` the cycle is
    symmetric. See ``PreparedForwardBackwardGaussSeidel`` for how the direction follows
    the cycle's pre/post role.

    Cost:
        Setup (``prepare``, once per matrix): two strict-triangle extractions and two
        ``prepare_triangular_solve`` calls, ``W = O(z)``, ``Q = O(z(V + w))``,
        ``D = O(log z)``, ``L = O(1)`` and ``S = O(1)`` (the masked selects' sizes and
        the pivot tests, as ``prepare_csr_gauss_seidel``'s torch path).
        Apply, one sweep: ``PreparedForwardBackwardGaussSeidel``'s, ``W = (2z + 2n)k``,
        ``D = lv + ceil(log2 m) + 2``, ``L = 3`` and ``S = 0``.

    Attributes:
        placement (Placement): ``SEQUENTIAL_SWEEP``; each sweep is a chain of dependent
            triangular solves.
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def prepare(self, A: torch.Tensor) -> PreparedForwardBackwardGaussSeidel:
        """Prepare the forward and backward sweeps on ``A``.

        Args:
            A (torch.Tensor): System matrix (n x n), sparse CSR.

        Returns:
            PreparedForwardBackwardGaussSeidel: Directional sweeps bound to ``A``.
        """
        return prepare_forward_backward_gauss_seidel(A)


def _ascending_columns(matrix: torch.Tensor) -> torch.Tensor:
    """``matrix`` with each row's columns ascending, as the Gauss-Seidel sweeps require.

    MKL's CSR product may leave a row's columns unsorted; a product's rows hold no
    duplicates, so sorting by ``(row, column)`` alone orders them.
    """
    n = matrix.shape[0]
    crow, col = matrix.crow_indices(), matrix.col_indices()
    rows = torch.repeat_interleave(
        torch.arange(n, dtype=col.dtype, device=col.device), crow.diff(), output_size=col.numel()
    )
    order = (rows.to(torch.int64) * n + col).argsort()
    return torch.sparse_csr_tensor(
        crow, col[order], matrix.values()[order], matrix.shape, check_invariants=False
    )


class BlockGaussSeidelSmoother:
    """Symmetric block Gauss-Seidel for sparse CSR matrices, PyAMG's SA default.

    Sparse-CSR sibling of the dense
    ``preconditioners.implementations.amg.smoothers.BlockGaussSeidelSmoother``: each
    node's dofs solved together with its diagonal block's pseudo-inverse.
    ``prepare_hierarchy`` hands each level's ``block_size`` to ``prepare_blocks``; one
    dof per node (and ``prepare``) is ``GaussSeidelSmoother``'s pointwise sweep. Larger
    blocks relax as pointwise Gauss-Seidel on ``M = D^+ A`` with identity diagonal
    blocks and right-hand side ``D^+ b`` (``multigrid.block_relaxation``), so the sweeps
    on ``M`` are ``GaussSeidelSmoother``'s, native on the CPU. A float64 CPU block level
    exports into the native whole cycle (``_native_cycle``: ``LevelBlockGaussSeidel``,
    the right-hand side scaled by ``D^+`` in the extension, the residual on ``A``).

    Cost:
        Setup (``prepare_blocks``, once per matrix), ``z = nnz``, ``b`` dofs per node,
        ``z_o`` the entries outside the diagonal blocks: the diagonal blocks' scatter and
        pseudo-inverses (``n / b`` SVDs, ``W = O(z + nb^2)``), the entries of ``M``
        (``W = bz_o + n``, one sort to coalesce them, ``D = O(log(bz_o))``), then
        ``GaussSeidelSmoother``'s setup on ``M``; ``L = 30`` plus that setup's, ``S = 1``
        plus its.
        Apply, one symmetric iteration, ``k`` columns: ``GaussSeidelSmoother``'s on ``M``
        (``nnz(M) <= bz_o + n``) plus the right-hand-side scaling, ``W = 2nbk``,
        ``D = ceil(log2 b) + 1``, ``L = 1`` and ``S = 0`` more.

    Attributes:
        placement (Placement): ``SEQUENTIAL_SWEEP``; each sweep is a chain of dependent
            triangular solves.
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def prepare(self, A: torch.Tensor) -> SymmetricGaussSeidel:
        """Pointwise symmetric Gauss-Seidel on ``A``: one dof per node.

        Args:
            A (torch.Tensor): System matrix (n x n), sparse CSR.

        Returns:
            SymmetricGaussSeidel: Symmetric Gauss-Seidel bound to ``A``.
        """
        return prepare_csr_gauss_seidel(A, SweepProducts.FROM_SOLVES)

    def prepare_blocks(
        self, A: torch.Tensor, block_size: int
    ) -> SymmetricGaussSeidel | PreparedBlockGaussSeidel:
        """Invert ``A``'s diagonal blocks and prepare the sweeps on ``M`` once.

        Args:
            A (torch.Tensor): System matrix (n x n), sparse CSR, rows node-major.
            block_size (int): Dofs per node, dividing ``n``.

        Returns:
            SymmetricGaussSeidel | PreparedBlockGaussSeidel: Pointwise sweeps for one dof
                per node, block sweeps otherwise.
        """
        if block_size == 1:
            return self.prepare(A)
        n = A.shape[0]
        values = A.values()
        rows = torch.repeat_interleave(
            torch.arange(n, device=A.device), A.crow_indices().diff(), output_size=values.numel()
        )
        cols = A.col_indices().to(rows.dtype)
        node = rows // block_size
        inside = node == cols // block_size
        blocks = torch.zeros(
            n // block_size, block_size, block_size, dtype=A.dtype, device=A.device
        )
        blocks.index_put_(
            (node[inside], rows[inside] % block_size, cols[inside] % block_size),
            values[inside],
            accumulate=True,
        )
        inverse = block_pseudo_inverses(blocks)
        index = A.crow_indices().dtype
        off_blocks = torch.sparse_csr_tensor(
            A.crow_indices(),
            A.col_indices(),
            torch.where(inside, 0.0, values),
            (n, n),
            check_invariants=False,
        )
        # Row I*b + i of D^+ holds row i of D_I^+ at node I's columns.
        block_columns = (torch.arange(n, dtype=index, device=A.device) // block_size) * block_size
        block_diagonal = torch.sparse_csr_tensor(
            torch.arange(0, n * block_size + 1, block_size, dtype=index, device=A.device),
            (
                block_columns.unsqueeze(1) + torch.arange(block_size, dtype=index, device=A.device)
            ).flatten(),
            inverse.flatten(),
            (n, n),
            check_invariants=False,
        )
        identity = torch.sparse_csr_tensor(
            torch.arange(n + 1, dtype=index, device=A.device),
            torch.arange(n, dtype=index, device=A.device),
            torch.ones(n, dtype=A.dtype, device=A.device),
            (n, n),
            check_invariants=False,
        )
        scaled = _ascending_columns(block_diagonal @ off_blocks + identity)
        return PreparedBlockGaussSeidel(
            compact_csr_indices(A),
            inverse,
            prepare_csr_gauss_seidel(scaled, SweepProducts.FROM_SOLVES),
        )


class MulticolorGaussSeidelSmoother:
    """Multicolour symmetric Gauss-Seidel smoother for sparse CSR matrices.

    Sparse-CSR sibling of the dense
    ``preconditioners.implementations.amg.smoothers.MulticolorGaussSeidelSmoother``, same
    colouring and order. ``prepare`` colours the matrix greedily
    (``native.greedy_coloring``: rows in ascending order, each the smallest colour its
    neighbours in ``A + A^T`` leave free); one symmetric iteration then sweeps the
    colour classes in ascending then descending colour, every row of a class at once.
    On the CPU a float64 matrix gets the extension's sweeps, each class's rows split
    over ``torch.get_num_threads()`` threads (``NativeSymmetricGaussSeidel`` with
    ``order="multicolor"``); other operands get ``PreparedMulticolorGaussSeidel``. The
    update order differs from ``GaussSeidelSmoother``'s, so the cycle and the iteration
    counts differ too (red-black on a 5-point grid).

    References:
        - Adams, M. F. (2001). A distributed memory unstructured Gauss-Seidel algorithm
          for multigrid smoothers. In *Proceedings of the 2001 ACM/IEEE Conference on
          Supercomputing (SC '01)*. doi:10.1145/582034.582038.
        - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
          §3.3.3 Algorithm 3.6 (greedy multicolouring), §12.4 (multicolour orderings).

    Cost:
        Setup (``prepare``, once per matrix), ``z = nnz``, ``c`` colours: the greedy
        colouring, ``W = O(z)`` host work over the indices (``D = O(z)``), plus the
        native copy that sorts each row's entries by colour, ``W = O(z log(z/n))``,
        ``L = 4``, ``S = 0``; the torch path builds two row slices per class instead,
        ``W = O(cz)``, ``L = O(c)``, ``S = O(c)``.
        Apply, one symmetric iteration, ``k`` columns: ``W = (2(z - n) + 4n)k`` native
        (each off-diagonal entry once, ``z - n`` more once per ``smooth`` call),
        ``D = 2c`` parallel steps of one row each, ``L = 1`` per call and ``S = 0``;
        the torch path ``W = (2z + 6n)k``, ``D = 2c(log2(z/n) + 3)``, ``L = 12c``.

    Attributes:
        placement (Placement): ``SPMV_BOUND``; each colour step is a product over the
            class's rows, ``2c`` steps per iteration.
    """

    placement = Placement.SPMV_BOUND

    def prepare(self, A: torch.Tensor) -> SymmetricGaussSeidel:
        """Colour ``A`` and prepare its multicolour sweeps.

        Args:
            A (torch.Tensor): System matrix (n x n), sparse CSR.

        Returns:
            SymmetricGaussSeidel: Multicolour symmetric Gauss-Seidel bound to ``A``.
        """
        return prepare_csr_gauss_seidel(A, SweepProducts.EXPLICIT, "multicolor")


class GaussSeidelMemo:
    """Identity memo of the prepared Gauss-Seidel of each distinct matrix, for one setup stage.

    Setup algorithms (compatible relaxation, adaptive and bootstrap stages)
    relax the same level matrices many times, through callables and cycles that
    only receive the matrix. A stage owns one of these for its duration: the
    first sweep on a matrix prepares its ``PreparedSymmetricGaussSeidel`` and
    every later sweep on that same tensor object reuses it. The memo is keyed
    by tensor identity and holds the matrices alive, so it must not outlive the
    stage (and matrices must not be mutated in place within it); there is no
    process-global instance.

    It is a ``MultigridSmoother``: compatible relaxation, test-vector
    relaxation and the setup cycle all bind it to level matrices with ``prepare``,
    so that protocol verb is memoized rather than renamed; the result is the
    same kind of frozen object a fresh ``GaussSeidelSmoother().prepare(A)`` returns,
    except that its sweeps apply the strict-triangle products explicitly
    (``SweepProducts.EXPLICIT``): setup coarsening and fitting amplify the
    ``1e-16`` rounding of products read off the solves to ``1e-10`` in the
    hierarchy, so explicit products keep every torch-sweep setup bit-identical. The
    native CPU sweeps ignore the choice and build the same hierarchies, not bit-identical
    ones.
    """

    placement = Placement.SEQUENTIAL_SWEEP

    def __init__(self) -> None:
        """Start with no prepared matrices."""
        self._prepared: dict[int, tuple[torch.Tensor, SymmetricGaussSeidel]] = {}

    def prepare(self, A: torch.Tensor) -> SymmetricGaussSeidel:
        """Return the prepared Gauss-Seidel of ``A``, preparing it on first use.

        Args:
            A (torch.Tensor): System matrix (n x n), sparse CSR.

        Returns:
            SymmetricGaussSeidel: Shared by every later call with this tensor.
        """
        key = id(A)
        entry = self._prepared.get(key)
        if entry is None:
            # The matrix is stored beside its preparation so its id cannot be reused
            # while the entry lives.
            entry = (A, prepare_csr_gauss_seidel(A, SweepProducts.EXPLICIT))
            self._prepared[key] = entry
        return entry[1]


def resolve_jacobi_default(
    smoother: MultigridSmoother | None,
    smoother_omega: float | None,
    nominal: float = RELAXATION_NOMINAL,
) -> MultigridSmoother:
    """Select an injected smoother or construct the preset's sparse Jacobi default.

    Sparse-CSR sibling of
    ``preconditioners.implementations.amg.smoothers.resolve_jacobi_default``
    - same name and logic, own copy, since the sparse tree never imports
    the dense tree (enforced by ``tach.toml``).

    Args:
        smoother (MultigridSmoother | None): Explicit smoother strategy.
        smoother_omega (float | None): Damping for the sparse Jacobi default.
        nominal (float): The Jacobi default's spectral-rule numerator when
            ``smoother_omega`` is ``None`` (``RELAXATION_NOMINAL`` or ``SMOOTHING_NOMINAL``).

    Returns:
        MultigridSmoother: The explicit strategy or a sparse weighted-Jacobi
            smoother.

    Raises:
        ValueError: If both an explicit smoother and Jacobi damping are supplied.
    """
    if smoother is not None and smoother_omega is not None:
        raise ValueError("smoother_omega only applies when smoother is not provided")
    if smoother is not None:
        return smoother
    return JacobiSmoother(omega=smoother_omega, nominal=nominal)
