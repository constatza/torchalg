"""Format-agnostic multigrid engine, shared by the dense and sparse AMG trees.

Promoted out of ``torchalg.preconditioners.implementations.amg`` because,
after a full read, ``hierarchy.py``/``cycle.py``/``amg.py``/
``protocols.py`` were found to never commit to a dense or sparse matrix
format anywhere except the coarsest-level direct solve (which is itself
injectable via each cycle's ``coarse_solver`` parameter). ``build_hierarchy``
only calls the injected ``CoarseningStrategy.build_transfer``; ``VCycle``/
``WCycle`` only do ``matrix @ x`` (works for dense or sparse CSR) and call
the injected ``MultigridSmoother``/``TransferOperator``; ``AMGPreconditioner``
only treats its matrix as an opaque buffer. Both ``torchalg.preconditioners
.implementations.amg`` (dense) and ``torchalg.sparse.preconditioners.amg``
(sparse) consume this package instead of duplicating it; the dense tree's
old ``amg/{amg,cycle,hierarchy,protocols}.py`` modules are now thin
re-export shims pointing here, so existing imports keep working unchanged.
"""

from __future__ import annotations

from .amg import AMGPreconditioner
from .candidates import (
    CandidateDefect,
    CandidateRowsMismatchError,
    CandidateShapeError,
    DegenerateCandidateError,
    NothingToCoarsenError,
    UnreachableCoarseLimitError,
)
from .coarse_solve import (
    CoarseSolve,
    CoarseSolverFactory,
    HierarchyNotPreparedError,
    lu_coarse_solver,
    pseudo_inverse_coarse_solver,
)
from .cycle import (
    CYCLE_EXPORT_BY_DEVICE,
    CycleCompiler,
    CycleExport,
    KCycle,
    VCycle,
    WCycle,
    export_registered,
    keep_torch_cycle,
    register_cycle_export,
)
from .depth import (
    DEFAULT_COARSE_LIMIT,
    DEFAULT_MAX_COARSE,
    DEFAULT_MAX_LEVELS,
    TWO_GRID,
    CoarseningStop,
    CoarseSizeLimit,
    HierarchyDepth,
    LevelCount,
    coarsens_further,
    depth_met,
    ends_without_coarse_node,
    is_stalled,
)
from .facts import DegenerateLevelError, HierarchyFacts, LevelFacts, hierarchy_facts
from .hierarchy import (
    Compiled,
    CycleForm,
    CycleShape,
    DecidedForm,
    KCycleGamma,
    MultigridCoarsestLevel,
    MultigridFineLevel,
    MultigridHierarchy,
    MultigridLevel,
    PreparedCoarsestLevel,
    PreparedFineLevel,
    PreparedHierarchy,
    PreparedLevel,
    PreparedLevels,
    Refused,
    TorchCycle,
    TorchCycleCause,
    Undecided,
    VGamma,
    WGamma,
    assemble_hierarchy,
    build_hierarchy,
    prepare_hierarchy,
)
from .multiplicative import CompositeOrder, MultiplicativeComposite
from .protocols import (
    BuildsHierarchy,
    CoarseningStrategy,
    CompiledCycle,
    CompilesCycle,
    ExposesCycleForm,
    MultigridBlockSmoother,
    MultigridCycle,
    MultigridSmoother,
    TransferOperator,
)
from .sweeps import DEFAULT_TRIAL_SWEEPS, TrialSweeps

__all__ = [
    "AMGPreconditioner",
    "BuildsHierarchy",
    "KCycle",
    "VCycle",
    "WCycle",
    "CYCLE_EXPORT_BY_DEVICE",
    "Compiled",
    "CycleCompiler",
    "CycleExport",
    "CycleForm",
    "DecidedForm",
    "CycleShape",
    "KCycleGamma",
    "VGamma",
    "WGamma",
    "CompiledCycle",
    "CompilesCycle",
    "CompositeOrder",
    "ExposesCycleForm",
    "MultiplicativeComposite",
    "export_registered",
    "keep_torch_cycle",
    "register_cycle_export",
    "CoarseSolve",
    "CoarseSolverFactory",
    "HierarchyNotPreparedError",
    "lu_coarse_solver",
    "pseudo_inverse_coarse_solver",
    "MultigridHierarchy",
    "MultigridCoarsestLevel",
    "MultigridFineLevel",
    "MultigridLevel",
    "PreparedCoarsestLevel",
    "PreparedFineLevel",
    "PreparedHierarchy",
    "PreparedLevel",
    "PreparedLevels",
    "Refused",
    "TorchCycle",
    "TorchCycleCause",
    "Undecided",
    "prepare_hierarchy",
    "assemble_hierarchy",
    "build_hierarchy",
    "CoarseningStrategy",
    "CandidateDefect",
    "CandidateRowsMismatchError",
    "CandidateShapeError",
    "DegenerateCandidateError",
    "NothingToCoarsenError",
    "UnreachableCoarseLimitError",
    "CoarseningStop",
    "CoarseSizeLimit",
    "DEFAULT_COARSE_LIMIT",
    "DEFAULT_MAX_COARSE",
    "DEFAULT_MAX_LEVELS",
    "HierarchyDepth",
    "DegenerateLevelError",
    "HierarchyFacts",
    "LevelFacts",
    "hierarchy_facts",
    "LevelCount",
    "TWO_GRID",
    "DEFAULT_TRIAL_SWEEPS",
    "TrialSweeps",
    "coarsens_further",
    "depth_met",
    "ends_without_coarse_node",
    "is_stalled",
    "MultigridBlockSmoother",
    "MultigridCycle",
    "MultigridSmoother",
    "TransferOperator",
]
