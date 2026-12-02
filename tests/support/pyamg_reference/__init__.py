"""PyAMG-backed oracles for the AMG-family preconditioners (test-only).

PyAMG is a dev dependency used purely as an independent reference: nothing
under ``src/`` imports it. The helpers here translate torchalg tensors and
hierarchies into PyAMG objects so the two implementations can be run on
*identical operators* and compared elementwise.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import pyamg
import scipy.sparse as sp
import torch
from pyamg.aggregation.aggregate import standard_aggregation
from pyamg.aggregation.tentative import fit_candidates
from pyamg.multilevel import MultilevelSolver
from pyamg.relaxation.smoothing import change_smoothers
from pyamg.strength import symmetric_strength_of_connection

from tests.support.rounding import assert_within_rounding, hierarchy_conditions
from torchalg.preconditioners.implementations.amg.hierarchy import (
    MultigridFineLevel,
    MultigridHierarchy,
)
from torchalg.utils.tentative import NearNullSpace, ScalarTentative


def to_csr(matrix: torch.Tensor) -> sp.csr_matrix:
    """Convert a dense torch matrix to a SciPy CSR matrix.

    Args:
        matrix (torch.Tensor): Dense 2-D tensor.

    Returns:
        sp.csr_matrix: CSR copy of ``matrix``.
    """
    return sp.csr_matrix(matrix.detach().cpu().numpy())


def pyamg_tentative(
    aggregate: torch.Tensor, vectors: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """PyAMG's ``fit_candidates`` for a torchalg aggregation and test-vector block.

    Args:
        aggregate (torch.Tensor): Aggregate index per node, ``-1`` if isolated.
        vectors (torch.Tensor): Test vectors, shape ``(n, m)``.

    Returns:
        tuple[np.ndarray, np.ndarray]: Dense ``(Q, R)`` with PyAMG's layout
            (``m`` columns per aggregate).
    """
    n, n_agg = aggregate.shape[0], int(aggregate.max().item()) + 1
    assigned = (aggregate >= 0).nonzero().flatten()
    agg_op = sp.csr_matrix(
        (np.ones(len(assigned)), (assigned.numpy(), aggregate[assigned].numpy())),
        shape=(n, n_agg),
    )
    q, r = fit_candidates(agg_op, vectors.numpy(), tol=0.0)
    return q.toarray(), r


def multilevel_from_hierarchy(
    hierarchy: MultigridHierarchy, omega: float, n_pre: int, n_post: int
) -> MultilevelSolver:
    """Build a PyAMG multilevel solver from torchalg's operators.

    Reuses torchalg's ``A_l`` and ``P_l`` verbatim (``R = P^T``), so only the
    cycle and smoother implementations differ between the two sides.

    Args:
        hierarchy (MultigridHierarchy): Built torchalg hierarchy.
        omega (float): Weighted-Jacobi damping.
        n_pre (int): Pre-smoothing sweeps.
        n_post (int): Post-smoothing sweeps.

    Returns:
        MultilevelSolver: PyAMG solver with weighted-Jacobi smoothing.
    """
    levels = []
    for index, level in enumerate(hierarchy.levels):
        lvl = MultilevelSolver.Level()
        lvl.A = to_csr(level.matrix)
        if isinstance(level, MultigridFineLevel):
            coarse_dim = hierarchy.levels[index + 1].matrix.shape[0]
            p = level.transfer.prolongate(torch.eye(coarse_dim, dtype=level.matrix.dtype))
            prolongation = sp.csr_matrix(p.numpy())
            lvl.P = prolongation  # ty: ignore[unresolved-attribute]
            lvl.R = prolongation.T.tocsr()  # ty: ignore[unresolved-attribute]
        levels.append(lvl)
    solver = MultilevelSolver(levels, coarse_solver="pinv")
    change_smoothers(
        solver,
        ("jacobi", {"omega": omega, "iterations": n_pre, "withrho": False}),
        ("jacobi", {"omega": omega, "iterations": n_post, "withrho": False}),
    )
    return solver


def as_torch_preconditioner(
    solver: MultilevelSolver, cycle: str, dtype: torch.dtype
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap a PyAMG solver as a torch ``r -> M^{-1} r`` callable (zero initial guess).

    Args:
        solver (MultilevelSolver): PyAMG multilevel solver.
        cycle (str): ``"V"`` or ``"W"``.
        dtype (torch.dtype): Output dtype.

    Returns:
        Callable[[torch.Tensor], torch.Tensor]: One cycle applied to a residual.
    """
    operator = solver.aspreconditioner(cycle=cycle)
    return lambda residual: torch.from_numpy(operator.matvec(residual.numpy())).to(dtype)


def pyamg_adaptive_sa(matrix: torch.Tensor, seed: int, **kwargs: object) -> MultilevelSolver:
    """PyAMG's adaptive smoothed aggregation solver, seeded for reproducibility.

    Args:
        matrix (torch.Tensor): SPD system matrix.
        seed (int): NumPy seed (PyAMG draws its random candidates from the global RNG).
        **kwargs (object): Forwarded to ``pyamg.aggregation.adaptive_sa_solver``.

    Returns:
        MultilevelSolver: The adapted multilevel solver.
    """
    np.random.seed(seed)
    solver, _ = pyamg.aggregation.adaptive_sa_solver(to_csr(matrix), **kwargs)
    return solver


def pyamg_sa_two_level(
    matrix: torch.Tensor,
    vectors: torch.Tensor,
    theta: float,
    omega: float,
    n_pre: int,
    n_post: int,
    *,
    improve_candidates: bool = False,
    blocksize: int = 1,
) -> tuple[MultilevelSolver, float]:
    """PyAMG smoothed aggregation with given test vectors, plus its effective prolongator omega.

    PyAMG's Jacobi prolongator smoother uses ``omega_eff = omega / rho`` with
    ``rho ~ rho(D^-1 A)`` estimated by a short *randomly started* Arnoldi run
    (1 % tolerance), so ``omega_eff`` is not reproducible from the arguments.
    It is recovered here from the returned ``T`` (tentative) and ``P``, letting
    a torchalg strategy be built with the identical damping.

    Args:
        matrix (torch.Tensor): SPD matrix.
        vectors (torch.Tensor): Test vectors, shape ``(n, m)``.
        theta (float): Symmetric strength-of-connection threshold.
        omega (float): PyAMG's nominal prolongator omega (4/3 is the SA default).
        n_pre (int): Pre-smoothing sweeps (weighted Jacobi, fixed 0.67).
        n_post (int): Post-smoothing sweeps.
        improve_candidates (bool): Apply PyAMG's default candidate improvement (four
            symmetric Gauss-Seidel sweeps on ``A x = 0``) instead of none.
        blocksize (int): Dofs per node; above 1 PyAMG reads the matrix as BSR.

    Returns:
        tuple[MultilevelSolver, float]: Two-level solver and ``omega_eff``.
    """
    smoother = ("jacobi", {"omega": 0.67, "withrho": False})
    operand = (
        to_csr(matrix)
        if blocksize == 1
        else sp.bsr_matrix(matrix.numpy(), blocksize=(blocksize, blocksize))
    )
    improve: dict[str, object] = {} if improve_candidates else {"improve_candidates": None}
    solver = pyamg.smoothed_aggregation_solver(
        operand,
        B=vectors.numpy(),
        max_levels=2,
        max_coarse=1,
        **improve,
        keep=True,
        strength=("symmetric", {"theta": theta}),
        aggregate="standard",
        smooth=("jacobi", {"omega": omega}),
        presmoother=(smoother[0], {**smoother[1], "iterations": n_pre}),
        postsmoother=(smoother[0], {**smoother[1], "iterations": n_post}),
        coarse_solver="pinv",
    )
    level = solver.levels[0]
    dense = matrix.numpy()
    step = (dense / np.diag(dense)[:, None]) @ level.T.toarray()
    omega_eff = float((step * (level.T.toarray() - level.P.toarray())).sum() / (step * step).sum())
    return solver, omega_eff


def aggregation_operator(aggregate: torch.Tensor) -> sp.csr_matrix:
    """PyAMG-style aggregation operator ``(n_nodes, n_aggregates)`` from an index vector.

    Args:
        aggregate (torch.Tensor): Aggregate index per node, ``-1`` if isolated.

    Returns:
        sp.csr_matrix: 0/1 operator with an empty row for isolated nodes.
    """
    n_agg = max(int(aggregate.max().item()) + 1, 1)
    nodes = (aggregate >= 0).nonzero().flatten().numpy()
    return sp.csr_matrix(
        (np.ones(len(nodes)), (nodes, aggregate[nodes].numpy())), shape=(len(aggregate), n_agg)
    )


def replay_draw(seed: int) -> Callable[[int], torch.Tensor]:
    """Uniform ``[0, 1)`` draws replaying NumPy's global stream for ``np.random.seed(seed)``.

    PyAMG draws its random start vectors with ``np.random.rand``; feeding the
    same stream to torchalg makes both implementations consume identical
    numbers in identical order.

    Args:
        seed (int): Seed shared with ``np.random.seed`` on the PyAMG side.

    Returns:
        Callable[[int], torch.Tensor]: ``n -> float64`` tensor of length ``n``.
    """
    generator = np.random.RandomState(seed)
    return lambda n: torch.from_numpy(generator.rand(n, 1).ravel())


def pinned_specs(
    aggregates: tuple[torch.Tensor, ...], strengths: tuple[torch.Tensor, ...]
) -> dict[str, list[tuple[str, dict[str, sp.csr_matrix]]]]:
    """PyAMG ``aggregate=``/``strength=`` lists that pin the given aggregation and strength.

    Args:
        aggregates (tuple[torch.Tensor, ...]): Aggregate index per node, per level.
        strengths (tuple[torch.Tensor, ...]): Boolean node strength graph, per level.

    Returns:
        dict: Keyword arguments for ``adaptive_sa_solver``.
    """
    return {
        "aggregate": [("predefined", {"AggOp": aggregation_operator(a)}) for a in aggregates],
        "strength": [
            ("predefined", {"C": sp.csr_matrix(s.numpy().astype(float) + np.eye(len(s)))})
            for s in strengths
        ],
    }


def pyamg_strong_pairs(matrix: torch.Tensor, theta: float, blocksize: int = 1) -> np.ndarray:
    """Off-diagonal mask of PyAMG's symmetric strength graph (node graph for ``blocksize > 1``).

    Args:
        matrix (torch.Tensor): Dense symmetric matrix.
        theta (float): Strength-of-connection threshold.
        blocksize (int): Dofs per node; above 1 PyAMG reads the matrix as BSR.

    Returns:
        np.ndarray: Boolean ``(n_nodes, n_nodes)`` mask, ``False`` on the diagonal.
    """
    dense = matrix.numpy()
    operand = (
        sp.csr_matrix(dense)
        if blocksize == 1
        else sp.bsr_array(dense, blocksize=(blocksize, blocksize))
    )
    strong = symmetric_strength_of_connection(operand, theta).toarray() != 0
    np.fill_diagonal(strong, False)
    return strong


def pyamg_standard_aggregates(matrix: torch.Tensor, theta: float) -> np.ndarray:
    """PyAMG's standard aggregation of its symmetric strength graph, as an index vector.

    Args:
        matrix (torch.Tensor): Dense symmetric matrix.
        theta (float): Strength-of-connection threshold.

    Returns:
        np.ndarray: Aggregate index per node, ``-1`` for an isolated node.
    """
    strength = symmetric_strength_of_connection(to_csr(matrix), theta)
    operator = standard_aggregation(strength)[0].toarray()
    return np.where(operator.any(1), operator.argmax(1), -1)


def sa_level_in_basis(
    solver: MultilevelSolver, tentative: ScalarTentative
) -> tuple[np.ndarray, np.ndarray]:
    """PyAMG's first ``P`` and second-level ``A`` in the tentative basis ``tentative`` builds.

    With one candidate ``b`` PyAMG's tentative prolongator has unit-norm columns
    ``b / |b_agg|`` (``ScalarTentative.NORMALIZED``, returned as is);
    ``ScalarTentative.INDICATOR`` has columns ``b`` restricted to each aggregate (0/1
    for the constant candidate). The smoothed ``P`` and the Galerkin ``A_c`` differ
    only by that diagonal column scaling, ``T^T b``.

    Args:
        solver (MultilevelSolver): Solver built with ``keep=True`` and one candidate.
        tentative (ScalarTentative): The basis to express them in.

    Returns:
        tuple[np.ndarray, np.ndarray]: Dense ``(P, A_c)``.
    """
    prolongation = solver.levels[0].P.toarray()
    coarse = solver.levels[1].A.toarray()
    match tentative:
        case ScalarTentative.NORMALIZED:
            return prolongation, coarse
        case ScalarTentative.INDICATOR:
            level = solver.levels[0]
            sizes = np.asarray(level.T.T @ level.B).ravel()
            return prolongation * sizes, sizes[:, None] * coarse * sizes


type ParityProblemName = Literal["poisson2d_40", "poisson3d_12", "aniso_rot_40", "jump2d_40"]
"""The realistic full-hierarchy parity problems."""

PARITY_PROBLEM_NAMES: tuple[ParityProblemName, ...] = (
    "poisson2d_40",
    "poisson3d_12",
    "aniso_rot_40",
    "jump2d_40",
)

ROTATED_ANISOTROPY_EPSILON = 0.01
ROTATED_ANISOTROPY_ANGLE = np.pi / 8
JUMP_COEFFICIENT = 1e3
"""Diffusion coefficient in the centre square of ``jump2d``; 1 elsewhere."""
JUMP_SHIFT = 1e-2
"""Reaction term ``JUMP_SHIFT * k`` on the diagonal: a Dirichlet-like shift keeping it SPD."""


@dataclass(frozen=True, slots=True)
class ParityProblem:
    """A realistic SPD operator on a structured grid, with the grid's coordinates.

    Attributes:
        name (ParityProblemName): Fixture id.
        matrix (sp.csr_array): The operator, sorted int32 indices (PyAMG's kernels need int32).
        coordinates (np.ndarray): Grid point coordinates in ``[0, 1]^dim``, shape ``(n, dim)``.
    """

    name: ParityProblemName
    matrix: sp.csr_array
    coordinates: np.ndarray

    @property
    def candidates(self) -> np.ndarray:
        """The constant and the coordinates as SA candidates, shape ``(n, dim + 1)``.

        Returns:
            np.ndarray: ``[1, x, y(, z)]`` per grid point.
        """
        return np.column_stack([np.ones(self.matrix.shape[0]), self.coordinates])


def _grid_coordinates(side: int, dim: int) -> np.ndarray:
    axes = np.meshgrid(*[np.linspace(0.0, 1.0, side)] * dim, indexing="ij")
    return np.column_stack([axis.ravel() for axis in axes])


def _jump_2d(side: int) -> sp.csr_array:
    """5-point finite-volume diffusion with harmonic-mean face coefficients."""
    coefficient = np.ones((side, side))
    quarter = side // 4
    coefficient[quarter : 3 * quarter, quarter : 3 * quarter] = JUMP_COEFFICIENT
    index = np.arange(side * side).reshape(side, side)
    rows, cols, vals = [], [], []
    diagonal = JUMP_SHIFT * coefficient.ravel()
    for di, dj in ((1, 0), (0, 1)):
        a = index[: side - di, : side - dj].ravel()
        b = index[di:, dj:].ravel()
        ka = coefficient[: side - di, : side - dj].ravel()
        kb = coefficient[di:, dj:].ravel()
        face = 2 * ka * kb / (ka + kb)
        rows += [a, b]
        cols += [b, a]
        vals += [-face, -face]
        np.add.at(diagonal, a, face)
        np.add.at(diagonal, b, face)
    rows.append(np.arange(side * side))
    cols.append(np.arange(side * side))
    vals.append(diagonal)
    n = side * side
    return sp.csr_array(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )


def parity_problem(name: ParityProblemName) -> ParityProblem:
    """Build one realistic parity problem.

    Args:
        name (ParityProblemName): Which problem.

    Returns:
        ParityProblem: The operator (sorted int32 CSR) and its grid coordinates.
    """
    match name:
        case "poisson2d_40":
            matrix, side, dim = pyamg.gallery.poisson((40, 40), format="csr"), 40, 2
        case "poisson3d_12":
            matrix, side, dim = pyamg.gallery.poisson((12, 12, 12), format="csr"), 12, 3
        case "aniso_rot_40":
            stencil = pyamg.gallery.diffusion_stencil_2d(
                epsilon=ROTATED_ANISOTROPY_EPSILON, theta=ROTATED_ANISOTROPY_ANGLE, type="FE"
            )
            matrix, side, dim = pyamg.gallery.stencil_grid(stencil, (40, 40), format="csr"), 40, 2
        case "jump2d_40":
            matrix, side, dim = _jump_2d(40), 40, 2
    csr = sp.csr_array(matrix)
    csr.sort_indices()
    csr.indices = csr.indices.astype(np.int32)
    csr.indptr = csr.indptr.astype(np.int32)
    return ParityProblem(name, csr, _grid_coordinates(side, dim))


def scipy_to_torch_csr(matrix: sp.csr_array | sp.csr_matrix) -> torch.Tensor:
    """A SciPy CSR matrix as a float64 torch sparse CSR tensor, in SciPy's stored order.

    Args:
        matrix (sp.csr_array | sp.csr_matrix): Square or rectangular CSR matrix.

    Returns:
        torch.Tensor: Sparse CSR tensor with int64 indices, columns as SciPy stores them.
    """
    csr = sp.csr_array(matrix)
    return torch.sparse_csr_tensor(
        torch.from_numpy(csr.indptr.astype(np.int64)),
        torch.from_numpy(csr.indices.astype(np.int64)),
        torch.from_numpy(csr.data.astype(np.float64)),
        size=csr.shape,
        check_invariants=False,
    )


def sorted_aggregation(aggregate: Callable[..., tuple]) -> Callable[..., tuple]:
    """Wrap PyAMG's ``standard_aggregation`` to aggregate a sorted-index copy of ``C``.

    PyAMG aggregates the strength graph in SciPy's stored order, and a SpGEMM leaves the
    coarse levels' columns unsorted; torchalg aggregates in ascending column order. Pass
    two of the three-pass algorithm attaches a node to its first aggregated neighbour, so
    the two orders give different (equally valid) aggregates. Sorting first makes PyAMG
    the reference for torchalg's canonical order.

    Args:
        aggregate (Callable[..., tuple]): PyAMG's ``standard_aggregation``.

    Returns:
        Callable[..., tuple]: The same function on a sorted copy of its first argument.
    """

    def on_sorted(strength: sp.csr_array, **kwargs: object) -> tuple:
        ordered = sp.csr_array(strength).copy()
        ordered.sort_indices()
        return aggregate(ordered, **kwargs)

    return on_sorted


def aggregate_vector(aggregation: sp.csr_array | sp.csr_matrix) -> np.ndarray:
    """PyAMG's ``AggOp`` as an aggregate index per node, ``-1`` for an isolated node.

    Args:
        aggregation (sp.csr_array | sp.csr_matrix): 0/1 operator ``(n_nodes, n_aggregates)``.

    Returns:
        np.ndarray: int64 aggregate index per node.
    """
    operator = sp.csr_array(aggregation)
    assigned = np.diff(operator.indptr) > 0
    vector = np.full(operator.shape[0], -1, dtype=np.int64)
    vector[assigned] = operator.indices[operator.indptr[:-1][assigned]]
    return vector


def strong_structure(strength: sp.csr_array | sp.csr_matrix) -> np.ndarray:
    """Off-diagonal structure of a PyAMG strength graph as a dense boolean mask.

    PyAMG's aggregation reads only the stored pattern of ``C`` (a stored zero is still a
    neighbour), so the pattern, not the values, is compared.

    Args:
        strength (sp.csr_array | sp.csr_matrix): Strength graph ``C``.

    Returns:
        np.ndarray: Boolean ``(n, n)``, ``False`` on the diagonal.
    """
    csr = sp.csr_array(strength)
    pattern = sp.csr_array(
        (np.ones(csr.nnz, dtype=bool), csr.indices, csr.indptr), shape=csr.shape
    ).toarray()
    np.fill_diagonal(pattern, False)
    return pattern


def dense_numpy(tensor: torch.Tensor) -> np.ndarray:
    """A strided or sparse tensor as a dense NumPy array.

    Args:
        tensor (torch.Tensor): Any-layout CPU tensor.

    Returns:
        np.ndarray: Dense copy.
    """
    return (tensor if tensor.layout == torch.strided else tensor.to_dense()).numpy()


class AdaptiveHierarchy(Protocol):
    """The fields the dense and the sparse ``AdaptiveSAResult`` share."""

    @property
    def matrices(self) -> tuple[torch.Tensor, ...]: ...

    @property
    def prolongations(self) -> tuple[torch.Tensor, ...]: ...

    @property
    def candidates(self) -> torch.Tensor: ...

    @property
    def aggregates(self) -> tuple[torch.Tensor, ...]: ...

    @property
    def strengths(self) -> tuple[torch.Tensor, ...]: ...


def assert_hierarchy_matches_pyamg(result: AdaptiveHierarchy, reference: MultilevelSolver) -> None:
    """Discrete decisions equal, operators within the rounding bound, level by level.

    Level sizes, strength graphs and aggregates must be identical; ``A_l``, ``P_l`` and
    the fine candidates must agree within ``assert_within_rounding`` with ``n`` the fine
    size and ``cond`` the running maximum of the reference levels' condition numbers.

    Args:
        result (AdaptiveHierarchy): torchalg's setup (either tree).
        reference (MultilevelSolver): PyAMG's setup built with ``keep=True``.
    """
    levels = reference.levels
    assert [m.shape[0] for m in result.matrices] == [lvl.A.shape[0] for lvl in levels]
    for level, (strength, aggregate) in enumerate(
        zip(result.strengths, result.aggregates, strict=True)
    ):
        assert np.array_equal(dense_numpy(strength), strong_structure(levels[level].C)), (
            f"C[{level}]"
        )
        assert np.array_equal(aggregate.numpy(), aggregate_vector(levels[level].AggOp)), (
            f"AggOp[{level}]"
        )
    reference_matrices = [lvl.A.toarray() for lvl in levels]
    conditions = hierarchy_conditions(reference_matrices)
    n = reference_matrices[0].shape[0]
    for level, (ours, ref) in enumerate(zip(result.matrices, reference_matrices, strict=True)):
        assert_within_rounding(
            dense_numpy(ours), ref, n=n, cond=conditions[level], err_msg=f"A[{level}]"
        )
    for level, ours in enumerate(result.prolongations):
        assert_within_rounding(
            dense_numpy(ours),
            levels[level].P.toarray(),
            n=n,
            cond=conditions[level],
            err_msg=f"P[{level}]",
        )
    assert_within_rounding(
        result.candidates.numpy(), levels[0].B, n=n, cond=conditions[0], err_msg="B"
    )


POINTWISE_GAUSS_SEIDEL = ("gauss_seidel", {"sweep": "symmetric", "iterations": 1})
"""PyAMG's symmetric Gauss-Seidel V(1,1) smoother on a CSR level."""


def with_pointwise_gauss_seidel(solver: MultilevelSolver) -> MultilevelSolver:
    """Store every level of ``solver`` as CSR and smooth with pointwise symmetric Gauss-Seidel.

    A multi-candidate level keeps ``A`` as BSR with one block per node, and PyAMG's
    ``gauss_seidel`` then relaxes block by block, solving with each diagonal block;
    torchalg's ``GaussSeidelSmoother`` relaxes point by point. On CSR levels PyAMG relaxes
    point by point too, so the two cycles on the same hierarchy differ only by rounding.

    Args:
        solver (MultilevelSolver): PyAMG solver, modified in place.

    Returns:
        MultilevelSolver: ``solver``.
    """
    for level in solver.levels:
        level.A = level.A.tocsr()
    change_smoothers(solver, POINTWISE_GAUSS_SEIDEL, POINTWISE_GAUSS_SEIDEL)
    return solver


def assert_sa_hierarchy_matches_pyamg(
    hierarchy: MultigridHierarchy, reference: MultilevelSolver, fine_candidates: NearNullSpace
) -> None:
    """Every ``A_l``, every ``P_l`` and the fine candidates within rounding of PyAMG's SA.

    Args:
        hierarchy (MultigridHierarchy): torchalg's SA hierarchy (either tree).
        reference (MultilevelSolver): ``smoothed_aggregation_solver`` built with ``keep=True``.
        fine_candidates (NearNullSpace): torchalg's improved fine-level candidates.
    """
    reference_matrices = [level.A.toarray() for level in reference.levels]
    conditions = hierarchy_conditions(reference_matrices)
    n = reference_matrices[0].shape[0]
    for level, (ours, ref) in enumerate(zip(hierarchy.levels, reference_matrices, strict=True)):
        assert_within_rounding(
            dense_numpy(ours.matrix), ref, n=n, cond=conditions[level], err_msg=f"A[{level}]"
        )
    for level, ours in enumerate(hierarchy.levels[:-1]):
        assert isinstance(ours, MultigridFineLevel)
        coarse_dim = hierarchy.levels[level + 1].matrix.shape[0]
        prolongation = ours.transfer.prolongate(torch.eye(coarse_dim, dtype=torch.float64))
        assert_within_rounding(
            prolongation.numpy(),
            reference.levels[level].P.toarray(),
            n=n,
            cond=conditions[level],
            err_msg=f"P[{level}]",
        )
    assert_within_rounding(
        fine_candidates.vectors.numpy(), reference.levels[0].B, n=n, cond=conditions[0], err_msg="B"
    )
