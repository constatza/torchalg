"""AMG (Algebraic Multigrid) preconditioner package.

Ported from ``neuralls.domain.solver.preconditioners.implementations.amg``
in Stage 5, dense-only throughout - no
``scipy.sparse``, no ``torch.sparse``. Two renames from the reference (both
noted in the Stage 5 port report): ``SparseAggregationCoarsening`` ->
``AggregationCoarsening`` and ``SparseTransferOperator`` ->
``DenseTransferOperator``, since both are now dense-``torch.Tensor``-backed,
not scipy-sparse-backed.

Public API:
    Presets (recommended entry points):
        - vcycle_amg: SA-AMG with V-cycle; standard default.
        - wcycle_amg: SA-AMG with W-cycle; more robust, higher cost per cycle.
        - AdaptiveSAPreconditioner: alpha-SA, a port of PyAMG's
          ``adaptive_sa_solver``; learns the near-null-space candidates from A
          (``adaptive_sa_hierarchy``) instead of assuming constants. Setup
          retains symmetric GS while the solve-time cycle defaults to Jacobi.
        - BootstrapAMGPreconditioner: Bootstrap AMG (BAMG); derives the C/F
          split, strength measure and interpolation weights from test
          vectors via compatible relaxation, algebraic distance and
          weighted least squares (``bootstrap.py``), instead of assuming an
          M-matrix sign structure. Its paper-aligned solve default remains GS.

    Core (for custom wiring):
        - AMGPreconditioner: Top-level preconditioner; implements Preconditioner + BindableInputs.

    Protocols (OCP extension points):
        - TransferOperator: P/R interface (dense, neural, ...).
        - MultigridSmoother: Smoothing interface (Jacobi, Gauss-Seidel, ...);
          ``prepare(A)`` binds it to a level matrix.
        - PreparedSmoother: Smoother bound to one level matrix (``smooth``,
          ``smooth_from_zero``).
        - CoarseningStrategy: Coarsening interface (aggregation, RS, neural, ...).
        - MultigridCycle: Cycle interface (V, W, F, ...).

    Smoother hierarchy:
        - SmootherBase: ABC for fixed-step error dampers.
        - JacobiSmoother: Weighted Jacobi smoother (SmootherBase).
        - GaussSeidelSmoother: Symmetric Gauss-Seidel smoother (SmootherBase).
        - BlockGaussSeidelSmoother: Symmetric block Gauss-Seidel, one block per node.
        - MulticolorGaussSeidelSmoother: Multicolour symmetric Gauss-Seidel smoother.

    Cycles:
        - VCycle: Recursive V-cycle (gamma = 1).
        - WCycle: W-cycle with two coarse-grid corrections (gamma = 2).

    Coarsening:
        - AggregationCoarsening: Smoothed aggregation (SA-AMG).
        - TargetDimensionCoarsening: Aggregation coarsening driven by a
          target coarse dimension instead of theta, via exhaustive search.
        - BAMGCoarsening: Bootstrap AMG coarsening (compatible relaxation +
          algebraic distance + least-squares interpolation); the
          CoarseningStrategy extension point of the BAMG family.
        - NeuralCoarseningStrategy: Neural coarsening strategy (stub).

    Transfer operators:
        - DenseTransferOperator: P/R backed by a dense torch.Tensor.
        - NeuralTransferOperator: P/R backed by neural predictors (stub).

    Data:
        - MultigridHierarchy, MultigridFineLevel, MultigridCoarsestLevel: Frozen dataclasses
          for the grid hierarchy; ``MultigridLevel`` is their union.
"""

from .adaptive import AdaptiveSAPreconditioner, AdaptiveSAResult, adaptive_sa_hierarchy
from .amg import AMGPreconditioner
from .bootstrap import (
    BAMGCoarsening,
    BootstrapAMGPreconditioner,
    BootstrapAMGResult,
    BootstrapSetup,
)
from .coarsening import AggregationCoarsening, NeuralCoarseningStrategy, TargetDimensionCoarsening
from .cycle import VCycle, WCycle
from .hierarchy import (
    MultigridCoarsestLevel,
    MultigridFineLevel,
    MultigridHierarchy,
    MultigridLevel,
)
from .protocols import (
    CoarseningStrategy,
    MultigridCycle,
    MultigridSmoother,
    PreparedSmoother,
    TransferOperator,
)
from .smoothers import (
    BlockGaussSeidelSmoother,
    GaussSeidelSmoother,
    JacobiSmoother,
    MulticolorGaussSeidelSmoother,
    SmootherBase,
)
from .transfer import DenseTransferOperator, NeuralTransferOperator
from .variants import vcycle_amg, wcycle_amg

__all__ = [
    # Presets
    "vcycle_amg",
    "wcycle_amg",
    "AdaptiveSAPreconditioner",
    "AdaptiveSAResult",
    "adaptive_sa_hierarchy",
    "BootstrapAMGPreconditioner",
    "BootstrapAMGResult",
    "BootstrapSetup",
    # Core
    "AMGPreconditioner",
    # Protocols
    "TransferOperator",
    "MultigridSmoother",
    "PreparedSmoother",
    "CoarseningStrategy",
    "MultigridCycle",
    # Smoother hierarchy
    "SmootherBase",
    "JacobiSmoother",
    "GaussSeidelSmoother",
    "BlockGaussSeidelSmoother",
    "MulticolorGaussSeidelSmoother",
    # Cycles
    "VCycle",
    "WCycle",
    # Coarsening
    "AggregationCoarsening",
    "TargetDimensionCoarsening",
    "BAMGCoarsening",
    "NeuralCoarseningStrategy",
    # Transfer operators
    "DenseTransferOperator",
    "NeuralTransferOperator",
    # Data
    "MultigridHierarchy",
    "MultigridCoarsestLevel",
    "MultigridFineLevel",
    "MultigridLevel",
]
