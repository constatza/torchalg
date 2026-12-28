"""Registry of symbols that document their cost, and the parser of their ``Cost:`` section.

The registry is the single source for ``tests/test_cost_docstrings.py`` (which enforces the
convention) and ``benchmarks.cost.summary`` (which renders the summary pages). Each source
area has its own commented block so concurrent edits append without conflicts.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from enum import StrEnum
from functools import reduce
from typing import Any

_AMG = "torchalg.sparse.preconditioners.amg"
_SPARSE = "torchalg.sparse.preconditioners"
_DENSE = "torchalg.preconditioners.implementations"
_DENSE_AMG = f"{_DENSE}.amg"
_SPARSE_KERNELS = "torchalg.sparse.kernels"
_UTILS = "torchalg.utils"
_MULTIGRID = "torchalg.multigrid"

SETUP_AND_APPLY = ("Setup", "Apply")
APPLY_ONLY = ("Apply",)
SOLVER_PHASES = ("Setup", "Iteration")
ITERATION_ONLY = ("Iteration",)
WHOLE_SECTION: tuple[str, ...] = ()


class Group(StrEnum):
    """Role of a documented symbol; decides which summary page and section lists it."""

    KERNEL = "Kernels"
    SMOOTHER = "Smoothers"
    COARSENING = "Coarsenings"
    COARSE_SOLVE = "Coarse solves"
    PRECONDITIONER = "Preconditioners"
    SOLVER = "Solvers"


@dataclass(slots=True, frozen=True)
class Documented:
    """A symbol whose docstring must carry a ``Cost:`` section.

    Attributes:
        module: Dotted module path holding the symbol.
        qualname: Dotted attribute path of the symbol inside the module.
        phases: Phase paragraphs the section must have; empty for one whole section.
        group: Role of the symbol, used to group the summary pages.
    """

    module: str
    qualname: str
    phases: tuple[str, ...]
    group: Group


def _entry(
    module: str,
    qualname: str,
    group: Group,
    phases: tuple[str, ...] = WHOLE_SECTION,
) -> Documented:
    return Documented(module, qualname, phases, group)


K, S, C, CS, P, V = (
    Group.KERNEL,
    Group.SMOOTHER,
    Group.COARSENING,
    Group.COARSE_SOLVE,
    Group.PRECONDITIONER,
    Group.SOLVER,
)


def _entries(
    module: str, group: Group, *names: str, phases: tuple[str, ...] = WHOLE_SECTION
) -> list[Documented]:
    """Register several symbols of one ``module`` that share a group and phase shape."""
    return [_entry(module, name, group, phases) for name in names]


_SPARSE_PATTERN = f"{_SPARSE}._pattern_index"
_NATIVE = f"{_UTILS}.native"
_DENSE_POD = f"{_DENSE}.pod"

DOCUMENTED: list[Documented] = [
    # --- Sparse kernels.
    *_entries(f"{_SPARSE_KERNELS}.algebraic_distance", K, "sparse_algebraic_distance"),
    *_entries(f"{_SPARSE_KERNELS}.bootcmatch_matching", K, "bootcmatch_parallel_matching"),
    *_entries(f"{_SPARSE_KERNELS}.bootcmatch_weights", K, "bootcmatch_edge_weights"),
    *_entries(
        f"{_SPARSE_KERNELS}.depth_neighborhood",
        K,
        "sparse_depth_neighborhood",
        "sparse_ls_candidates",
    ),
    *_entries(f"{_SPARSE_KERNELS}.diagonal", K, "sparse_diagonal"),
    *_entries(f"{_SPARSE_KERNELS}.galerkin", K, "form_sparse_sparse"),
    *_entries(f"{_SPARSE_KERNELS}.lsr_correction", K, "sparse_lsr_correction"),
    *_entries(
        f"{_SPARSE_KERNELS}.prolongation",
        K,
        "sparse_piecewise_constant_prolongation",
        "sparse_interpolation_prolongation",
    ),
    *_entries(f"{_SPARSE_KERNELS}.row_max", K, "sparse_row_max"),
    *_entries(f"{_SPARSE_KERNELS}.rowscale", K, "sparse_row_scale"),
    *_entries(
        f"{_SPARSE_KERNELS}.strength",
        K,
        "sparse_strength_of_connection",
        "sparse_strength_graph",
    ),
    *_entries(
        f"{_SPARSE_KERNELS}.triangular",
        K,
        "LevelSchedule",
        "level_schedule",
        "prepare_triangular_solve",
    ),
    *_entries(
        f"{_SPARSE_KERNELS}.triangular",
        K,
        "PreparedTriangularSolve",
        "LibraryTriangularSolve",
        "NativeTriangularSolve",
        phases=SETUP_AND_APPLY,
    ),
    # --- Utils.
    *_entries(
        f"{_UTILS}.numerics",
        K,
        "is_finite",
        "pair_is_finite",
        "read_flags",
        "both_finite",
        "stable_dot_product",
    ),
    *_entries(f"{_UTILS}.spectral", K, "approximate_spectral_radius"),
    *_entries(
        f"{_UTILS}.pod_basis",
        K,
        "BasisRoute",
        "_gram_basis",
        "fit_pod",
        "span_of",
    ),
    *_entries(f"{_UTILS}.span_selection", K, "select_ritz"),
    *_entries(
        f"{_UTILS}.ls_interpolation",
        K,
        "ls_interpolation_row",
        "select_interpolatory_set",
        "padded_candidate_sets",
        "batched_select_interpolatory_set",
        "batched_ls_interpolation_rows",
    ),
    *_entries(f"{_UTILS}.bootcmatch_aggregation", K, "bootcmatch_aggregates_from_matching"),
    *_entries(f"{_UTILS}.tentative", K, "fit_candidates", "fit_candidates_csr"),
    *_entries(f"{_UTILS}.theta_search", K, "adaptive_theta_scan"),
    *_entries(f"{_UTILS}.test_vector_weights", K, "test_vector_weights"),
    *_entries(f"{_UTILS}.cg_kernels", K, "inner", "two_term_direction", "cg_update"),
    *_entries(f"{_UTILS}.energy", K, "energy_dot"),
    *_entries(f"{_UTILS}.dense_transfer", K, "DenseTransferOperator", phases=SETUP_AND_APPLY),
    # --- Native wrappers.
    *_entries(
        f"{_NATIVE}.kernels",
        K,
        "level_schedule",
        "depth_neighborhood",
        "ls_candidates",
        "ic0_factor",
        "standard_aggregation",
        "dense_ic0_factor",
        "dense_ilu0_factor",
        "bootcmatch_matching",
        "ilu0_factor",
        "csr_diagonal",
        "independent_set",
        "strength_of_connection",
        "node_strength",
        "strength_aggregation",
        "triangular_solver",
        "triangular_solve",
        "gauss_seidel",
        "greedy_coloring",
        "gauss_seidel_smooth",
        "arnoldi",
    ),
    *_entries(
        f"{_NATIVE}._multigrid",
        K,
        "galerkin",
        "smoothed_prolongation",
        "multigrid",
        "k_cycle_multigrid",
        "multigrid_composite",
        "multigrid_apply",
    ),
    *_entries(f"{_NATIVE}._pcg", V, "pcg", "pcg_block", "pcg_block_trace", "damped_block"),
    # --- Sparse preconditioners.
    *_entries(_SPARSE_PATTERN, K, "structural_index", "build_lookup", "lookup", "row_pointer"),
    *_entries(f"{_SPARSE}._ic0_pattern", K, "IC0Pattern", "analyze_ic0"),
    *_entries(f"{_SPARSE}._ilu0_pattern", K, "ILU0Pattern", "analyze_ilu0"),
    *_entries(f"{_SPARSE}._triangular", K, "PreparedTriangularPair", phases=SETUP_AND_APPLY),
    *_entries(
        f"{_SPARSE}._triangular",
        K,
        "transpose_cholesky_factor",
        "build_sparse_cholesky_solve_cache",
        "build_sparse_lu_solve_cache",
    ),
    *_entries(f"{_SPARSE}.ic0", K, "_factorize", "_torch_factors", "_native_factors", "sparse_ic0"),
    *_entries(
        f"{_SPARSE}.ilu", K, "_factorize", "_torch_factors", "_native_factors", "sparse_ilu0"
    ),
    _entry(f"{_SPARSE}.jacobi", "JacobiPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_SPARSE}.ic0", "IC0Preconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_SPARSE}.ilu", "ILUPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_SPARSE}.icholesky", "ICholeskyPreconditioner", P, SETUP_AND_APPLY),
    # --- Dense preconditioners.
    _entry("torchalg.preconditioners.base", "Identity", P, SETUP_AND_APPLY),
    *_entries(
        f"{_DENSE}._masked_factorization",
        K,
        "ic0_sparsity_mask",
        "_torch_ic0",
        "_torch_ilu0",
        "_native_ic0",
        "_native_ilu0",
        "dense_ic0",
        "dense_ilu0",
    ),
    *_entries(f"{_DENSE}._triangular", K, "cholesky_factor_solve"),
    _entry(f"{_DENSE}.jacobi", "JacobiPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE}.ic0", "IC0Preconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE}.ilu", "ILUPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE}.icholesky", "ICholeskyPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE}.callable", "CallablePreconditioner", P, APPLY_ONLY),
    _entry(f"{_DENSE}.linear_operator", "LinearOperatorPreconditioner", P, APPLY_ONLY),
    _entry(f"{_DENSE}.neural", "NeuralPreconditioner", P, APPLY_ONLY),
    _entry(f"{_DENSE}.scheduled", "ScheduledPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE}.pod.variants", "pod2g_preconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE}.pod.variants", "coarse_only_pod_preconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE}.pod.variants", "smoothed_pod_preconditioner", P, SETUP_AND_APPLY),
    *_entries(
        f"{_DENSE_POD}.weighting",
        K,
        "l2_row_norms",
        "energy_row_norms",
        "power_norm_scales",
        "smoother_persistence_scales",
    ),
    # --- Sparse AMG.
    _entry(f"{_AMG}._compatible_relaxation", "_independent_set_of", C),
    _entry(f"{_AMG}._compatible_relaxation", "compatible_relaxation_coarsening", C),
    _entry(f"{_AMG}._node_strength", "sparse_node_strength", C),
    _entry(f"{_AMG}._presets", "PrebuiltCoarsening.build_transfer", C),
    _entry(f"{_AMG}._prolongation", "sparse_make_bridge", C),
    _entry(f"{_AMG}.aggregation", "sparse_standard_aggregation", C),
    _entry(f"{_AMG}.aggregation", "sparse_strong_aggregation", C),
    _entry(f"{_AMG}.aggregation", "sparse_smoothed_prolongation", C),
    _entry(f"{_AMG}.transfer", "SparseTransferOperator", C),
    _entry(f"{_AMG}._jacobi_omega", "jacobi_omega", S),
    _entry(f"{_AMG}._jacobi_omega", "jacobi_spectral_radius", S),
    _entry(f"{_AMG}.smoothers", "JacobiSmoother", S, SETUP_AND_APPLY),
    _entry(f"{_AMG}.smoothers", "GaussSeidelSmoother", S, SETUP_AND_APPLY),
    _entry(f"{_AMG}.smoothers", "BlockGaussSeidelSmoother", S, SETUP_AND_APPLY),
    _entry(f"{_AMG}.smoothers", "MulticolorGaussSeidelSmoother", S, SETUP_AND_APPLY),
    _entry(f"{_AMG}.smoothers", "ForwardBackwardGaussSeidelSmoother", S, SETUP_AND_APPLY),
    _entry(f"{_AMG}._gauss_seidel", "PreparedSymmetricGaussSeidel", S, APPLY_ONLY),
    _entry(f"{_AMG}._gauss_seidel", "NativeSymmetricGaussSeidel", S, APPLY_ONLY),
    _entry(f"{_AMG}._gauss_seidel", "PreparedMulticolorGaussSeidel", S, APPLY_ONLY),
    _entry(f"{_AMG}._gauss_seidel", "PreparedForwardBackwardGaussSeidel", S, APPLY_ONLY),
    _entry(f"{_AMG}._gauss_seidel", "prepare_csr_gauss_seidel", S),
    _entry(f"{_AMG}._gauss_seidel", "prepare_forward_backward_gauss_seidel", S),
    _entry(f"{_AMG}.coarsening", "AggregationCoarsening.build_transfer", C),
    _entry(f"{_AMG}.coarsening", "TargetDimensionCoarsening.build_transfer", C),
    _entry(f"{_AMG}.bootcmatch_coarsening", "BootCMatchCoarsening.build_transfer", C),
    _entry(f"{_AMG}.bootcmatch", "BootCMatchPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_MULTIGRID}.multiplicative", "MultiplicativeComposite", P, SETUP_AND_APPLY),
    _entry(f"{_AMG}.bootcmatch", "toms2018_preconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_AMG}.bootstrap", "BAMGCoarsening.build_transfer", C),
    _entry(f"{_AMG}.bootstrap", "BootstrapAMGPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_AMG}.adaptive", "adaptive_sa_hierarchy", P),
    _entry(f"{_AMG}.adaptive", "AdaptiveSAPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_AMG}.variants", "vcycle_amg", P, SETUP_AND_APPLY),
    _entry(f"{_AMG}.variants", "wcycle_amg", P, SETUP_AND_APPLY),
    _entry(f"{_AMG}._native_cycle", "NativeCycle", P, SETUP_AND_APPLY),
    _entry(f"{_AMG}._native_cycle", "compile_native_cycle", P),
    _entry(f"{_AMG}._native_cycle", "compile_native_composite", P),
    _entry(f"{_AMG}._presets", "gs_setup_cycle", P, SETUP_AND_APPLY),
    _entry(f"{_AMG}._presets", "prebuilt_cycle", P, SETUP_AND_APPLY),
    _entry(f"{_AMG}.coarse_solve", "dense_lu_coarse_solver", CS, SETUP_AND_APPLY),
    _entry(f"{_AMG}.coarse_solve", "dense_pseudo_inverse_coarse_solver", CS, SETUP_AND_APPLY),
    # --- Dense AMG and POD.
    _entry(f"{_DENSE}.pod.coarsening", "PODCoarseningStrategy", C),
    _entry(f"{_DENSE}.pod.coarsening", "PODCoarseningStrategy.build_transfer", C),
    _entry(f"{_DENSE}.pod.local_prolongator", "LocalProlongatorCoarsening.build_transfer", C),
    _entry(f"{_DENSE}.pod.local_prolongator", "LocalProlongatorCoarsening.build_hierarchy", C),
    _entry(f"{_DENSE}.pod.local_prolongator", "local_prolongator_amg", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE}.pod.local_prolongator", "frozen_prolongator_amg", P, SETUP_AND_APPLY),
    *_entries(
        f"{_DENSE_AMG}._aggregation",
        K,
        "strength_ratios",
        "strong_at",
        "strength_of_connection",
        "standard_aggregation",
        "piecewise_constant_prolongation",
        "smoothed_prolongation",
    ),
    *_entries(
        f"{_DENSE_AMG}._algebraic_distance",
        K,
        "algebraic_distance",
        "strength_graph",
        "_residual_corrected_vectors",
    ),
    *_entries(f"{_DENSE_AMG}._bootcmatch_matching", K, "bootcmatch_parallel_matching"),
    *_entries(f"{_DENSE_AMG}._bootcmatch_weights", K, "bootcmatch_edge_weights"),
    *_entries(f"{_DENSE_AMG}._graph", K, "depth_neighborhood", "NeighborhoodMemo.__call__"),
    *_entries(f"{_DENSE_AMG}._jacobi_omega", K, "scaled_by_inverse_diagonal"),
    *_entries(f"{_DENSE_AMG}._least_squares", K, "lsr_correction"),
    *_entries(
        f"{_DENSE_AMG}._mge",
        K,
        "composite_transfer_metrics",
        "coarsest_eigenpairs",
        "refine_eigenpair",
        "multigrid_eigensolver",
    ),
    *_entries(f"{_DENSE_AMG}._node_strength", K, "node_strength"),
    *_entries(f"{_DENSE_AMG}._presets", K, "prebuilt_cycle", "seeded_draw"),
    *_entries(f"{_DENSE_AMG}._prolongation", K, "jacobi_prolongation", "make_bridge"),
    *_entries(
        f"{_DENSE_AMG}._test_vectors",
        K,
        "apply_jacobi_damping",
        "apply_jacobi_damping_trajectory",
    ),
    _entry(f"{_DENSE_AMG}._compatible_relaxation", "_independent_set_of", C),
    _entry(f"{_DENSE_AMG}._compatible_relaxation", "compatible_relaxation_coarsening", C),
    _entry(f"{_DENSE_AMG}._presets", "PrebuiltCoarsening.build_transfer", C),
    _entry(f"{_DENSE_AMG}.coarsening", "AggregationCoarsening.build_transfer", C),
    _entry(f"{_DENSE_AMG}.coarsening", "TargetDimensionCoarsening.build_transfer", C),
    _entry(f"{_DENSE_AMG}.coarsening", "NeuralCoarseningStrategy.build_transfer", C),
    _entry(f"{_DENSE_AMG}.bootcmatch_coarsening", "BootCMatchCoarsening.build_transfer", C),
    _entry(f"{_DENSE_AMG}.bootstrap", "BAMGCoarsening.build_transfer", C),
    _entry(f"{_DENSE_AMG}._jacobi_omega", "jacobi_omega", S),
    _entry(f"{_DENSE_AMG}._jacobi_omega", "jacobi_spectral_radius", K),
    _entry(f"{_DENSE_AMG}.smoothers", "JacobiSmoother", S, SETUP_AND_APPLY),
    _entry(f"{_DENSE_AMG}.smoothers", "GaussSeidelSmoother", S, SETUP_AND_APPLY),
    _entry(f"{_DENSE_AMG}.smoothers", "BlockGaussSeidelSmoother", S, SETUP_AND_APPLY),
    _entry(f"{_DENSE_AMG}.smoothers", "MulticolorGaussSeidelSmoother", S, SETUP_AND_APPLY),
    _entry(f"{_DENSE_AMG}.smoothers", "ForwardBackwardGaussSeidelSmoother", S, SETUP_AND_APPLY),
    _entry(f"{_DENSE_AMG}._multicolor", "PreparedMulticolorGaussSeidel", S, APPLY_ONLY),
    _entry(f"{_DENSE_AMG}._multicolor", "prepare_multicolor_gauss_seidel", S),
    _entry(f"{_DENSE_AMG}._relaxation", "PreparedSymmetricGaussSeidel", S, APPLY_ONLY),
    _entry(f"{_DENSE_AMG}._relaxation", "PreparedForwardBackwardGaussSeidel", S, APPLY_ONLY),
    _entry(f"{_DENSE_AMG}._relaxation", "prepare_symmetric_gauss_seidel", S),
    _entry(f"{_DENSE_AMG}.bootcmatch", "BootCMatchPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE_AMG}.bootcmatch", "toms2018_preconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE_AMG}.bootstrap", "BootstrapAMGPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE_AMG}.adaptive", "adaptive_sa_hierarchy", P),
    _entry(f"{_DENSE_AMG}.adaptive", "AdaptiveSAPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE_AMG}.variants", "vcycle_amg", P, SETUP_AND_APPLY),
    _entry(f"{_DENSE_AMG}.variants", "wcycle_amg", P, SETUP_AND_APPLY),
    # --- Multigrid (format-free engine, coarse solves, deflation).
    _entry(f"{_MULTIGRID}.amg", "AMGPreconditioner", P, SETUP_AND_APPLY),
    _entry(f"{_MULTIGRID}.cycle", "VCycle", P, SETUP_AND_APPLY),
    _entry(f"{_MULTIGRID}.cycle", "WCycle", P, SETUP_AND_APPLY),
    _entry(f"{_MULTIGRID}.cycle", "KCycle", P, SETUP_AND_APPLY),
    _entry(f"{_MULTIGRID}.bootcmatch_composite", "BootCMatchComposite", P, SETUP_AND_APPLY),
    _entry(f"{_MULTIGRID}.multiplicative", "application_order", K),
    _entry(f"{_MULTIGRID}.multiplicative", "composite_form", K),
    _entry(f"{_MULTIGRID}.multiplicative", "multiplicative_sweep", K),
    _entry(f"{_MULTIGRID}.relaxation", "RelaxationPreconditioner", S, SETUP_AND_APPLY),
    _entry(f"{_MULTIGRID}.jacobi", "PreparedJacobi", S, SETUP_AND_APPLY),
    _entry(f"{_MULTIGRID}.block_relaxation", "PreparedBlockGaussSeidel", S, APPLY_ONLY),
    _entry(f"{_MULTIGRID}.block_relaxation", "block_pseudo_inverses", K),
    _entry(f"{_MULTIGRID}.multicolor", "multicolor_sweeps", S),
    _entry(f"{_MULTIGRID}.hierarchy", "prepare_hierarchy", S),
    _entry(f"{_MULTIGRID}.hierarchy", "assemble_hierarchy", K),
    _entry(f"{_MULTIGRID}.hierarchy", "build_hierarchy", C),
    _entry(f"{_MULTIGRID}.residual", "level_residual", K),
    *[
        _entry(f"{_MULTIGRID}.aggregation", name, C)
        for name in (
            "AggregationCoarseningCore.fine_candidates",
            "AggregationCoarseningCore.build_level",
            "AggregationCoarseningCore.build_transfer",
            "AggregationCoarseningCore.build_hierarchy",
            "TargetDimensionCoarseningCore.build_transfer",
        )
    ],
    *_entries(f"{_MULTIGRID}.compatible_relaxation", C, "hcr_operator", "cr_rate", "cr_loop"),
    *[
        _entry(f"{_MULTIGRID}.coarse_solve", name, CS, SETUP_AND_APPLY)
        for name in (
            "LUCoarseSolve",
            "PseudoInverseCoarseSolve",
            "lu_coarse_solver",
            "pseudo_inverse_coarse_solver",
        )
    ],
    _entry(f"{_MULTIGRID}.bootstrap_setup", "BootstrapSetup.run", C),
    _entry(f"{_MULTIGRID}.bootcmatch_setup", "BootCMatchSetup.run", C),
    _entry("torchalg.deflation", "Deflation", P, SETUP_AND_APPLY),
    # --- Solvers.
    _entry("torchalg.batched_cg", "BatchedPCGSolver", V, SOLVER_PHASES),
    _entry("torchalg.conjugate_gradient", "PCGSolver", V, SOLVER_PHASES),
    _entry(
        "torchalg.conjugate_gradient", "ConjugateGradientSolver._iterate_step", V, ITERATION_ONLY
    ),
    _entry("torchalg.factories", "deflated_pcg", V, SOLVER_PHASES),
]

assert len({(e.module, e.qualname) for e in DOCUMENTED}) == len(DOCUMENTED), "duplicate entry"

# A phase head is a line holding only the phase name and its qualifier, ending in a colon.
PHASE_START = re.compile(r"^\s*(Setup|Apply|Iteration)\b[^:]*:\s*$")
LABEL_START = re.compile(r"^\s*(Breakdown|Complexity|Roofline|Work-depth):")


def resolve(module_path: str, qualname: str) -> Any:
    """Import ``module_path`` and return the attribute at ``qualname``."""
    module = importlib.import_module(module_path)
    return reduce(getattr, qualname.split("."), module)


def docstring_of(module_path: str, qualname: str) -> str:
    """Return the docstring of a symbol, or the empty string."""
    return resolve(module_path, qualname).__doc__ or ""


def cost_section(docstring: str) -> str:
    """Return the lines of the ``Cost:`` section, up to the next section at its indent."""
    lines = docstring.splitlines()
    starts = [index for index, line in enumerate(lines) if line.strip() == "Cost:"]
    if not starts:
        return ""
    start = starts[0]
    indent = len(lines[start]) - len(lines[start].lstrip())
    section: list[str] = []
    for line in lines[start + 1 :]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        section.append(line)
    return "\n".join(section)


def phase_text(section: str, phase: str) -> str:
    """Return the paragraphs of ``section`` from a line starting ``phase`` to the next phase."""
    collected: list[str] = []
    inside = False
    for line in section.splitlines():
        match = PHASE_START.match(line)
        if match:
            inside = match.group(1) == phase
        if inside:
            collected.append(line)
    return "\n".join(collected)


def quantity_text(text: str) -> str:
    """Return the quantity paragraph of a phase: the lines before its first labelled one."""
    lines: list[str] = []
    for line in text.splitlines():
        if LABEL_START.match(line):
            break
        lines.append(line)
    return "\n".join(lines)
