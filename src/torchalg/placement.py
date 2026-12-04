"""Cost-based CPU/GPU placement of a solve.

``solve()`` used to move every operand to CUDA whenever a GPU was visible. The cost audit
shows that this is wrong for most small and medium problems: a GPU kernel pays a launch and
synchronization latency of about 0.1 to 0.2 ms whatever its size, a sparse CPU kernel at
``n`` below 10^5 costs microseconds, and a level-scheduled triangular solve issues about 13
kernels per dependency level, which measured 30 to 165 times slower than the CPU.

The decision therefore depends on what bounds the work (:class:`Placement`) and on its size,
and is made in one place, :func:`choose_device`, from a :class:`PlacementProblem`. An
explicit ``device=`` argument of ``solve()`` bypasses it, and ``solve()`` consults it only
for a CPU-resident system matrix: one already on an accelerator stays there, since moving it
to the CPU would copy it back on every solve.

The two thresholds come from an RTX 4090 against 4 CPU threads; a machine with a different
CPU cache or GPU moves the crossover.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from torchalg.preconditioners.base import Placement

# Measured on an RTX 4090 against 4 CPU threads, float64, 3-D 7-point Laplacians. The CPU side of
# the crossover follows its cache size, so re-measure on a machine with a different CPU.
SPMV_GPU_MIN_NNZ = 2_500_000
"""Stored entries from which an SpMV-bound PCG iteration beats the CPU: a Jacobi-PCG iteration
lost at 1.81 million entries (0.42 against 0.51 ms) and won at 3.55 million (3.15 against
0.73 ms). The CUDA iteration is launch-bound at about 0.5-0.7 ms whatever the size, while a
bare SpMV already wins from about 10 000 rows; the loop's per-iteration floor sets the bound.

POD-2G shares this bound although its coarse step is two dense products with the ``n x c``
basis. On the 3-D 7-point Laplacian at ``n = 10 648`` that step ties the GPU at ``c = 100``
(0.059 against 0.062 ms) and the whole native CPU iteration takes 0.29 ms, under the CUDA
floor, so a POD-2G solve stays on the CPU below this stored-entry bound. The coarse step alone
wins on the GPU from about ``n c = 10^6`` basis entries, once the basis leaves the CPU cache;
the stored-entry bound does not track that size."""

DENSE_GPU_MIN_N = 2_000
"""Rows from which dense products beat the CPU (``A @ Φ`` with 100 columns won 3.4 times at
``n = 2 940``; a dense 100 x 100 LU factorization still loses 6 times, so this is for products,
not factorizations)."""

_CPU = torch.device("cpu")
_CUDA = torch.device("cuda")


@dataclass(slots=True, frozen=True)
class PlacementProblem:
    """The size and the bound of one solve, as the placement policy sees it.

    Attributes:
        n: Number of unknowns.
        nnz: Stored entries of the system matrix (``n * n`` for a dense one).
        kind: What bounds one preconditioned iteration.
    """

    n: int
    nnz: int
    kind: Placement


def choose_device(problem: PlacementProblem) -> torch.device:
    """Pick CUDA or CPU for ``problem``; CPU whenever no GPU is visible.

    Args:
        problem (PlacementProblem): Size and bound of the solve.

    Returns:
        torch.device: ``cuda`` only where the GPU is expected to beat the CPU.
    """
    if not torch.cuda.is_available():
        return _CPU
    match problem.kind:
        case Placement.SEQUENTIAL_SWEEP:
            return _CPU
        case Placement.SPMV_BOUND:
            return _CUDA if problem.nnz >= SPMV_GPU_MIN_NNZ else _CPU
        case Placement.DENSE_BOUND:
            return _CUDA if problem.n >= DENSE_GPU_MIN_N else _CPU


def placement_problem(matrix: torch.Tensor, preconditioner: object) -> PlacementProblem:
    """Describe the solve of ``matrix`` with ``preconditioner`` for :func:`choose_device`.

    A preconditioner with sequential sweeps decides the kind alone. Otherwise the matrix
    format does: a strided matrix makes every product dense, a sparse one keeps it
    SpMV-bound. Anything that is not a torchalg preconditioner counts as SpMV-bound.

    Args:
        matrix (torch.Tensor): System matrix.
        preconditioner (object): The solver's preconditioner, if any.

    Returns:
        PlacementProblem: Size and bound of the solve.
    """
    n = matrix.shape[0]
    dense = matrix.layout == torch.strided
    nnz = n * n if dense else matrix._nnz()
    declared = getattr(preconditioner, "placement", Placement.SPMV_BOUND)
    if declared is Placement.SPMV_BOUND and dense:
        return PlacementProblem(n=n, nnz=nnz, kind=Placement.DENSE_BOUND)
    return PlacementProblem(n=n, nnz=nnz, kind=declared)
