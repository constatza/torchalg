"""Typed stub for the compiled Rust extension built from ``native/``.

Array arguments are borrowed, not copied: kernels read them with the GIL released. No
other thread may mutate an array passed in until the call returns, or the kernel reads
torn data. Prepared operators (``TriangularSolver``, ``GaussSeidel``, ``Multigrid``) own
validated copies, so their source arrays may change after construction.

Invalid input raises ``ValueError``; a size that overflows or cannot be allocated raises
``MemoryError``.
"""

from typing import Literal, Self

import numpy as np
from numpy.typing import NDArray

type IndexArray = NDArray[np.int32] | NDArray[np.int64]

def build_profile() -> Literal["release", "debug"]:
    """Return the Cargo profile the extension was compiled with."""

def build_rustflags() -> str:
    """Return the rustflags the extension was compiled with, space-separated."""

def level_schedule(
    dep_row: IndexArray,
    dep_col: IndexArray,
    n: int,
    direction: Literal["forward", "backward"],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return ``(row_order, level_sizes)`` for strict dependency edges."""

def depth_neighborhood(
    crow: IndexArray,
    col: IndexArray,
    n: int,
    depth: int,
    threads: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return int64 ``(crow, col)`` of the off-diagonal depth-``depth`` reach."""

def ls_candidates(
    crow: IndexArray,
    col: IndexArray,
    coarse_mask: NDArray[np.bool_],
    depth: int,
    threads: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return int64 ``(local_row, col)``: each fine row's coarse depth-``depth`` reach."""

class IC0Breakdown(ValueError):
    """IC(0) met a non-positive pivot; ``args`` are ``(row, pivot)``."""

def ic0_factor(
    crow: IndexArray,
    col: IndexArray,
    values: NDArray[np.float64],
    n: int,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
]:
    """Return ``(crow, col, values, upper_crow, upper_col, transpose_perm)`` of the IC(0) factor."""

def standard_aggregation(
    crow: IndexArray,
    col: IndexArray,
    n: int,
    order: Literal["sorted", "stored"] = "sorted",
) -> NDArray[np.int64]:
    """Return the int64 aggregate index per node of a strength graph (``-1`` for isolated), neighbours walked in ``order``."""

def dense_ic0_factor(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the dense lower IC(0) factor; raises ``IC0Breakdown`` on a non-positive pivot."""

def dense_ilu0_factor(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the dense packed ILU(0) factor."""

def bootcmatch_matching(
    crow: IndexArray,
    col: IndexArray,
    values: NDArray[np.float64],
    fine_only: NDArray[np.bool_],
) -> NDArray[np.int64]:
    """Return ``match_of`` (``-1`` unmatched) of the locally-dominant-edge matching."""

def ilu0_factor(
    crow: IndexArray,
    col: IndexArray,
    values: NDArray[np.float64],
    n: int,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
]:
    """Return ``(values, lower_crow, lower_col, lower_values, upper_crow, upper_col, upper_values)``."""

def csr_diagonal(
    crow: IndexArray,
    col: IndexArray,
    values: NDArray[np.float64],
    n_rows: int,
    n_cols: int,
) -> NDArray[np.float64]:
    """Return the float64 diagonal of a CSR matrix (``0.0`` where none is stored)."""

def independent_set(
    measure: NDArray[np.float64],
    eligible: NDArray[np.bool_],
    fine: NDArray[np.bool_],
    crow: IndexArray,
    col: IndexArray,
) -> NDArray[np.bool_]:
    """Return the boolean mask of the compatible-relaxation independent set."""

def strength_of_connection(
    crow: IndexArray,
    col: IndexArray,
    values: NDArray[np.float64],
    n: int,
    theta: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return int64 ``(crow, col)`` of the strong off-diagonal pattern."""

def node_strength(
    crow: IndexArray,
    col: IndexArray,
    values: NDArray[np.float64],
    n: int,
    theta_sq: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return int64 ``(crow, col)`` of the strong node pattern (one dof per node)."""

def strength_aggregation(
    crow: IndexArray,
    col: IndexArray,
    values: NDArray[np.float64],
    n: int,
    theta: float,
) -> NDArray[np.int64]:
    """Return the int64 aggregate index per node of the strength graph (``-1`` isolated)."""

class TriangularSolver:
    """Validated, immutable native copy of one CSR triangle."""

    def solve(self, rhs: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the solution of ``T x = rhs`` for ``(n, k)`` right-hand sides."""
    def __deepcopy__(self, memo: object) -> Self: ...
    def __copy__(self) -> Self: ...

def triangular_solver(
    crow: IndexArray,
    col: IndexArray,
    values: NDArray[np.float64],
    n: int,
    direction: Literal["forward", "backward"],
) -> TriangularSolver:
    """Return the solver of a CSR lower (``"forward"``) or upper (``"backward"``) triangle."""

class GaussSeidel:
    """Validated, immutable native copy of a CSR matrix for symmetric Gauss-Seidel."""

    def smooth(
        self,
        rhs: NDArray[np.float64],
        x: NDArray[np.float64] | None,
        steps: int,
        active: NDArray[np.bool_] | None = None,
        threads: int = 1,
    ) -> NDArray[np.float64]:
        """Return the iterate after ``steps`` symmetric iterations from ``x`` (``None``: zero).

        Rows outside ``active`` keep their starting value. The call runs on the shared pool
        of ``threads`` threads; the result does not depend on it.
        """
    def __deepcopy__(self, memo: object) -> Self: ...
    def __copy__(self) -> Self: ...

type SweepOrderName = Literal["natural", "multicolor"]
"""The row orders of ``gauss_seidel``: the values of ``utils.native.SweepOrder``."""

def gauss_seidel(
    crow: IndexArray,
    col: IndexArray,
    values: NDArray[np.float64],
    n: int,
    zero_pivot_tol: float,
    order: SweepOrderName = "natural",
) -> GaussSeidel:
    """Return symmetric Gauss-Seidel on a square CSR matrix swept in ``order``; small pivots freeze their row."""

def greedy_coloring(crow: IndexArray, col: IndexArray, n: int) -> NDArray[np.int64]:
    """Return the greedy colour of each row of a square CSR pattern, symmetrized."""

type CsrArg = tuple[IndexArray, IndexArray, NDArray[np.float64], int, int]
"""``(crow, col, values, n_rows, n_cols)`` of a CSR matrix; ``crow`` and ``col`` share one
dtype. int64 indices are narrowed to 32 bits and raise ``ValueError`` when a dimension or
the stored count does not fit."""

type MultigridSmoother = (
    tuple[Literal["jacobi"], CsrArg, NDArray[np.float64]]
    | tuple[Literal["gauss_seidel"], CsrArg, float, str]
    | tuple[Literal["forward_backward_gauss_seidel"], CsrArg, float]
    | tuple[
        Literal["block_gauss_seidel"],
        CsrArg,
        NDArray[np.float64],
        int,
        CsrArg,
        float,
        str,
    ]
)
"""Weighted Jacobi ``("jacobi", A, omega / diag(A))``, symmetric Gauss-Seidel
``("gauss_seidel", A, zero_pivot_tol, order)``, or forward/backward Gauss-Seidel
``("forward_backward_gauss_seidel", A, zero_pivot_tol)``, or block Gauss-Seidel
``("block_gauss_seidel", A, inverse_blocks, block, M, zero_pivot_tol, order)`` (the flat
node-major ``(nodes * block * block,)`` pseudo-inverses scale the right-hand side, the
sweeps run on ``M``, the residual on ``A``); the leading kind tags each."""

type MultigridTransfer = tuple[CsrArg, CsrArg] | NDArray[np.float64]
"""CSR ``(P, R)`` or a dense ``(n, c)`` basis ``Phi`` with ``R = Phi^T``."""

type MultigridLevel = tuple[MultigridSmoother, MultigridTransfer]
"""``(smoother, transfer)`` of one non-coarsest level."""

type CoarseArrays = tuple[NDArray[np.float64], NDArray[np.int32]] | NDArray[np.float64]
"""The coarsest solve: ``getrf``'s ``(lu, 1-based pivots)`` or a dense (pseudo-)inverse."""

class Multigrid:
    """Validated, immutable multigrid hierarchy that applies one cycle per call."""

    def apply(self, rhs: NDArray[np.float64], threads: int) -> NDArray[np.float64]:
        """Return one cycle from the zero guess for a ``(n,)`` column or C-contiguous ``(n, k)`` block on ``threads`` threads."""
    def __deepcopy__(self, memo: object) -> Self: ...
    def __copy__(self) -> Self: ...

def multigrid(
    levels: list[MultigridLevel],
    coarse: CoarseArrays,
    gamma: Literal[1, 2],
    n_pre: int,
    n_post: int,
) -> Multigrid:
    """Return a V- (``gamma`` 1) or W-cycle (``gamma`` 2) over ``levels``, finest first."""

def k_cycle_multigrid(
    levels: list[MultigridLevel],
    coarse: CoarseArrays,
    threshold: float,
    n_pre: int,
    n_post: int,
) -> Multigrid:
    """Return Notay's K-cycle over ``levels``, finest first; ``threshold`` ends an inner solve after one step."""

class MultigridComposite:
    """Validated, immutable composite of multigrid hierarchies over one matrix (BootCMatch)."""

    def apply(self, rhs: NDArray[np.float64], threads: int) -> NDArray[np.float64]:
        """Return one composite apply from the zero guess for a ``(n,)`` column or C-contiguous ``(n, k)`` block on ``threads`` threads."""
    def __deepcopy__(self, memo: object) -> Self: ...
    def __copy__(self) -> Self: ...

def multigrid_composite(
    matrix: CsrArg, components: list[Multigrid], order: list[int]
) -> MultigridComposite:
    """Return a composite applying ``components[j]`` for each ``j`` of ``order`` in turn, each on ``rhs - A x``."""

type PcgPreconditionerArg = (
    NDArray[np.float64]
    | tuple[TriangularSolver, TriangularSolver]
    | Multigrid
    | MultigridComposite
    | None
)
"""Jacobi's inverse diagonal, a ``(forward, backward)`` substitution pair, a compiled
multigrid cycle or composite, or the identity."""

type F64 = NDArray[np.float64]

def arnoldi(
    matrix: CsrArg,
    first: F64,
    steps: int,
    threads: int,
) -> tuple[F64, F64]:
    """Run ``steps`` Arnoldi steps from the unit vector ``first``.

    Returns the flat row-major basis and Hessenberg arrays.
    """

type CsrArrays = tuple[NDArray[np.int64], NDArray[np.int64], F64]
"""``(crow, col, values)`` of a CSR result: int64 indices, columns ascending per row."""

def galerkin(prolongation: CsrArg, matrix: CsrArg) -> CsrArrays:
    """Return the Galerkin operator ``P^T A P``, entries that cancel to zero kept."""

def smoothed_prolongation(
    matrix: CsrArg, tentative: CsrArg, omega: float, near_zero: float
) -> CsrArrays:
    """Return ``P0 - omega D^-1 A P0``, a diagonal at most ``near_zero`` in magnitude read as 1."""

type Stop = tuple[float, float, float, int]
"""``(rhs_norm, rtol, atol, maxiter)``: stop once ``||r|| <= max(rtol * rhs_norm, atol)``
or after ``maxiter`` iterations."""

type DeflationArg = tuple[F64, F64, F64]
"""``(A Z, Z, factor)``: C-contiguous ``(n, k)`` blocks and the ``(k, k)`` lower Cholesky
factor of ``E = Z^T A Z``."""

class PcgRun:
    """The native PCG loop's final vectors, histories and outcome; immutable."""

    x: F64
    r: F64
    w: F64
    d: F64
    q: F64
    residual_norms: F64
    """Iteration 0 and every iteration after it."""
    energy_decrements: F64
    """One ``alpha * (r, w)`` per iteration."""
    error_norms: F64
    """One ``||x_exact - x||_A`` per residual norm; empty without ``x_exact``."""
    rw: float
    """The last ``(r, w)``; 0 before any iteration."""
    iterations: int
    status: Literal["converged", "max_iterations", "non_finite"]

def pcg(
    matrix: CsrArg,
    b: F64,
    x0: F64 | None,
    preconditioner: PcgPreconditionerArg,
    stop: Stop,
    x_exact: F64 | None,
    deflation: DeflationArg | None,
    threads: int,
) -> PcgRun:
    """Run PCG from ``x0`` (zero for ``None``) on ``threads`` threads, on ``P A`` given a ``deflation``."""

class PcgScratch:
    """The working blocks of ``pcg_block``, kept across calls; one call at a time."""

    def __init__(self) -> None: ...

def pcg_block(
    matrix: CsrArg,
    b: F64,
    preconditioner: PcgPreconditionerArg,
    iterations: int,
    scratch: PcgScratch,
    threads: int,
) -> F64:
    """Return the ``(n, k)`` iterate after exactly ``iterations`` batched PCG steps from zero on the C-contiguous block ``b``, reusing ``scratch``'s blocks. Raises ``RuntimeError`` if another call holds ``scratch``."""

def damped_block(
    matrix: CsrArg,
    start: F64,
    preconditioner: PcgPreconditionerArg,
    sweeps: int,
    qr_every: int,
    threads: int,
) -> F64:
    """Return the orthonormal ``(n, w)`` block of ``sweeps`` sweeps ``E <- E - M (A E)`` on the C-contiguous block ``start``, with a thin QR after every ``qr_every`` sweeps and at the end."""

def pcg_block_trace(
    matrix: CsrArg,
    b: F64,
    preconditioner: PcgPreconditionerArg,
    iterations: int,
    threads: int,
) -> tuple[F64, F64]:
    """Return the ``(iterations + 1, n, k)`` residual and iterate histories of ``pcg_block``."""
