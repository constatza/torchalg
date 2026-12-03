"""Iterative solvers and preconditioners on PyTorch tensors, with a Rust extension for the CPU hot paths."""

from .batched_cg import BatchedPCGSolver, BatchedTrace
from .comparison import (
    CGComparisonResult,
    ComparisonRecommendations,
    RankedRecommendation,
    format_results_summary,
    run_cg_comparison,
    summarize_best_combinations,
)
from .factories import flexible_cg, pcg
from .models.execution import (
    DesignatedReason,
    ExecutionReport,
    LoopPolicy,
    LoopReport,
    NativeApply,
    NativeLoop,
    NativeLoopUnavailable,
    PlacementDecision,
    PlacementSource,
    RefusalReason,
    TorchLoop,
    TorchReason,
)
from .utils.grad_mode import AutogradUnsupported

__all__ = [
    "AutogradUnsupported",
    "BatchedPCGSolver",
    "BatchedTrace",
    "CGComparisonResult",
    "ComparisonRecommendations",
    "ExecutionReport",
    "LoopPolicy",
    "LoopReport",
    "NativeApply",
    "NativeLoop",
    "NativeLoopUnavailable",
    "PlacementDecision",
    "PlacementSource",
    "RankedRecommendation",
    "TorchLoop",
    "TorchReason",
    "DesignatedReason",
    "RefusalReason",
    "flexible_cg",
    "format_results_summary",
    "pcg",
    "run_cg_comparison",
    "summarize_best_combinations",
]
