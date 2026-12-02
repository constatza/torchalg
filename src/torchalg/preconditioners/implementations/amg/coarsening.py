"""Coarsening strategies for AMG hierarchy construction.

Ported from ``neuralls.domain.solver.preconditioners.implementations.amg.coarsening``
(the dense tree stays dense-only). ``SparseAggregationCoarsening``
is renamed to ``AggregationCoarsening`` and now builds dense ``torch.Tensor``
P/R operators instead of ``scipy.sparse`` matrices - the five-step SA-AMG
algorithm itself (Vanek, Mandel & Brezina 1996) is unchanged; only the
storage of the intermediate strength/aggregation/prolongation arrays moves
from CSR to dense. The step-by-step kernels live in ``_aggregation.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from torchalg.multigrid import MultigridHierarchy, assemble_hierarchy
from torchalg.utils.tentative import (
    NearNullSpace,
    ScalarTentative,
    fit_candidates,
    require_coarse_node,
)
from torchalg.utils.theta_search import adaptive_theta_scan
from torchalg.utils.weak_cache import weak_memo

from ._aggregation import (
    piecewise_constant_prolongation,
    smoothed_prolongation,
    standard_aggregation,
    strength_of_connection,
    strength_ratios,
    strong_at,
)
from ._jacobi_omega import PROLONGATION_NOMINAL, jacobi_omega
from ._node_strength import node_strength
from .smoothers import GaussSeidelSmoother
from .transfer import DenseTransferOperator, NeuralTransferOperator

IMPROVE_CANDIDATE_SWEEPS = 4
"""PyAMG's ``improve_candidates`` default: four symmetric Gauss-Seidel sweeps on ``A x = 0``.

Dense sibling of the sparse tree's constant of the same name (see its rationale).
"""

if TYPE_CHECKING:
    from ...ports import ExtraInputPredictorPort


@weak_memo
def _cached_aggregation_build_transfer(
    A: torch.Tensor, theta: float, omega: float | None
) -> tuple[torch.Tensor, DenseTransferOperator]:
    """Build (and cache) one `AggregationCoarsening` candidate for `(A, theta, omega)`.

    `A` hashes and compares by object identity (the default for
    `torch.Tensor`), so this only dedupes calls sharing the exact matrix
    object already resident from one search - never a false hit across two
    distinct, coincidentally-equal matrices. Backs
    `TargetDimensionCoarsening`'s `cache_candidates=True` option.
    """
    return AggregationCoarsening(theta=theta, omega=omega, improve_candidates=0).build_transfer(A)


class AggregationCoarsening:
    """Smoothed aggregation AMG coarsening using dense tensors (SA-AMG).

    Dense-only. See ``torchalg.sparse.preconditioners.amg.coarsening
    .AggregationCoarsening`` for the sparse-CSR sibling (same name,
    disambiguated by package; same algorithm, separate implementation,
    tested against the dense result) - the
    caller picks which one to construct based on their matrix's actual
    format, this class never imports or dispatches to the sparse one.

    Implements the five-step coarsening algorithm from Vanek, Mandel & Brezina
    (1996):

    1. Strength-of-connection: mark strong off-diagonal entries via
       ``|a_ij| / sqrt(|a_ii| * |a_jj|) >= theta`` (Vanek, Mandel & Brezina
       1996's Cauchy-Schwarz strength measure, not Stuben's classical/RS
       measure - see ``strength_of_connection``'s docstring).
    2. Aggregation: partition nodes into non-overlapping aggregates using
       the strong-connection graph via ``standard_aggregation``'s
       field-standard three-pass algorithm (PyAMG's
       ``amg_core::standard_aggregation`` - see that function's docstring
       for the full three-pass description).
    3. Tentative prolongation P0: piecewise-constant indicator matrix
       (aggregate membership).
    4. Smoothed prolongation: ``P = (I - omega D^{-1} A) P0`` with
       ``omega = (4/3) / rho(D^{-1}A)`` by default (Vanek et al. 1996,
       Eq. 3.2; PyAMG's rule), ~= 2/3 for isotropic SPD.
    5. Galerkin coarse matrix: ``A_coarse = P.T @ A @ P``.

    Args:
        theta (float): Strength-of-connection threshold theta in (0, 1).
            Default 0.25 is a literature/practice-standard default (e.g.
            hypre BoomerAMG's ``strong_threshold``, PyAMG's
            ``smoothed_aggregation_solver``), not from Stuben (2001).
        omega (float | torch.Tensor | None): Jacobi damping for the
            prolongation smoother. ``None`` (default) is ``(4/3) /
            rho(D^{-1}A)``, estimated once per level matrix and shared with
            the relaxation (see ``_jacobi_omega``); a float or 0-d tensor
            fixes it.
        candidates (torch.Tensor | None): Fine-level near-null-space candidates
            ``(n, k)``, node-major (rigid-body modes for elasticity). ``None`` is
            ``kron(1, I_d)``.
        dofs_per_node (int): Dofs per node of the fine matrix (node-major rows).
        improve_candidates (int): Symmetric Gauss-Seidel sweeps relaxing the fine-level
            candidates on ``A x = 0``; 0 keeps them as given.
        tentative (ScalarTentative): Tentative columns of one scalar candidate:
            ``NORMALIZED`` (default, PyAMG's) or ``INDICATOR``.

    Near-null space: as the sparse sibling (its docstring has the full account). One
    scalar candidate gives unit-norm columns with the norms as the coarse candidate
    (``NORMALIZED``) or the candidate-scaled indicator columns with the constant as the
    coarse candidate (``INDICATOR``); several candidates or dofs per node use node strength and
    ``fit_candidates``, and ``build_hierarchy`` threads ``R`` to the next level.

    References:
        - Vanek, P., Mandel, J., & Brezina, M. (1996). Algebraic multigrid by
          smoothed aggregation for second and fourth order elliptic problems.
          Computing, 56(3), 179-196.
        - Xu, J., & Zikatanov, L. (2017). Algebraic multigrid methods. Acta
          Numerica, 26, 591-721 (arXiv:1611.01917).
        - Brezina, M., Falgout, R., MacLachlan, S., Manteuffel, T., McCormick, S.,
          & Ruge, J. (2004). Adaptive smoothed aggregation (alpha-SA). SIAM J. Sci.
          Comput., 25(6), 1896-1920 (relaxing on ``A x = 0`` exposes the near-null
          space).
        - Bell, N., Olson, L. N., Schroder, J. B., & Southworth, B. (2022). PyAMG:
          algebraic multigrid solvers in Python. J. Open Source Softw., 7(72), 4142
          (``improve_candidates``, four symmetric Gauss-Seidel sweeps, by default).
    """

    def __init__(
        self,
        theta: float = 0.25,
        omega: float | torch.Tensor | None = None,
        *,
        candidates: torch.Tensor | None = None,
        dofs_per_node: int = 1,
        improve_candidates: int = IMPROVE_CANDIDATE_SWEEPS,
        tentative: ScalarTentative = ScalarTentative.NORMALIZED,
    ) -> None:
        """Store the threshold, damping and fine-level near-null-space settings.

        Args:
            theta (float): Strength-of-connection threshold theta in (0, 1).
            omega (float | torch.Tensor | None): Jacobi damping, or ``None``
                for ``(4/3) / rho``.
            candidates (torch.Tensor | None): Fine-level candidates ``(n, k)``, or
                ``None`` for ``kron(1, I_d)``.
            dofs_per_node (int): Dofs per node of the fine matrix.
            improve_candidates (int): Fine-level relaxation sweeps on the candidates.
            tentative (ScalarTentative): Tentative columns of one scalar candidate.

        Raises:
            ValueError: If ``dofs_per_node`` is below 1 or ``improve_candidates`` negative.
        """
        if dofs_per_node < 1:
            raise ValueError(f"dofs_per_node must be at least 1, got {dofs_per_node}")
        if improve_candidates < 0:
            raise ValueError(f"improve_candidates must be at least 0, got {improve_candidates}")
        self._theta = theta
        self._omega = omega
        self._candidates = candidates
        self._dofs_per_node = dofs_per_node
        self._improve_candidates = improve_candidates
        self._tentative = tentative

    @property
    def theta(self) -> float:
        """Strength-of-connection threshold.

        Returns:
            float: The value passed at construction.
        """
        return self._theta

    @property
    def omega(self) -> float | torch.Tensor | None:
        """Prolongation-smoothing Jacobi damping.

        Returns:
            float | torch.Tensor | None: The value passed at construction;
                ``None`` means torchalg's own per-matrix spectral-radius rule
                is used instead of a fixed value.
        """
        return self._omega

    def __str__(self) -> str:
        """Human-readable structural summary.

        Cannot include the realized coarse dimension: unlike
        ``TargetDimensionCoarsening``, this class holds no matrix and caches
        no dimension — the coarse dimension only exists transiently inside
        ``build_transfer(A)``'s return value.

        Returns:
            str: e.g. ``"AggregationCoarsening(theta=0.25, omega=0.67)"``,
                or ``"...omega=auto)"`` when omega is unset.
        """
        omega = self._omega
        if isinstance(omega, torch.Tensor):
            omega = omega.item()
        omega_text = "auto" if omega is None else f"{omega:.3g}"
        return f"AggregationCoarsening(theta={self._theta:.3g}, omega={omega_text})"

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, DenseTransferOperator]:
        """Build one coarse level from a dense fine-grid matrix A.

        Dense-only - see ``torchalg.sparse.preconditioners.amg.coarsening
        .AggregationCoarsening`` for the sparse-CSR sibling: same algorithm,
        separate implementation, tested against the dense result.

        Cost:
            Dense ``(n, n)`` matrix, ``c`` the realized coarse dimension, ``s`` the
            number of strong connections, ``V = 8`` bytes per ``float64``, once per
            level. Strength ratios and threshold: ``W = 5n^2`` (absolute values,
            the outer product of the diagonal and its square root, the division,
            the comparison), ``Q`` about ``10Vn^2``, about 10 kernels. Aggregation:
            one ``nonzero`` of the strength matrix copied to the host, then three
            sequential Python passes over the ``n`` nodes and ``s`` neighbor
            entries (``O(n + s)`` host steps, depth ``3n``, no flops). Tentative
            prolongator: one host read of the aggregate count, then an ``n x c``
            scatter. Damping: ``W_rho`` of ``jacobi_spectral_radius`` (see
            ``JacobiSmoother``'s cost; ``P`` Arnoldi passes of ``2n^2 m + 4nm(m + 1)``
            flops), memoized per matrix and so shared with a Jacobi smoother on the
            same level, or none for an explicit ``omega``. Smoothed prolongator
            ``P = P0 - omega D^-1 A P0``: one dense GEMM, ``2n^2 c + 3nc``. Galerkin
            ``(P^T A) P``: ``2cn^2 + 2c^2 n``.
            In total ``W = 4n^2 c + 2c^2 n + 5n^2 + W_rho + O(nc)``,
            ``Q`` about ``V(12n^2 + 4nc)`` plus the Arnoldi bytes,
            ``D = 3n + O(log n) + D_rho`` (the host aggregation passes dominate),
            ``L = 31 + L_rho`` approximately and ``S = 5 + P`` (the ``nonzero`` and its
            host copy, the aggregate count, the two boolean-mask gathers of the
            tentative prolongator scatter, one Hessenberg copy per Arnoldi pass).
            Roofline: the two GEMMs are compute-bound (``W/Q`` about ``c / 4``
            flops per byte); the rest is memory- or host-bound.
            Work-depth: the ``3n``-step host aggregation and the Arnoldi recurrence
            bound the depth; the GEMMs parallelize fully.

        Args:
            A (torch.Tensor): Dense fine-grid matrix ``A``, shape
                ``(n, n)``. Named to match the ``CoarseningStrategy``
                protocol's parameter name exactly (structural typing checks
                parameter names for positional-or-keyword parameters).

        Returns:
            tuple[torch.Tensor, DenseTransferOperator]: ``(A_coarse,
                transfer)`` where ``A_coarse`` is a dense ``(n_c, n_c)``
                tensor (the coarse dimension is small by construction).
        """
        coarse_matrix, transfer, _ = self.build_level(A, self.fine_candidates(A))
        return coarse_matrix, transfer

    def fine_candidates(self, A: torch.Tensor) -> NearNullSpace:
        """The fine level's candidates: given or ``kron(1, I_d)``, then relaxed on ``A x = 0``.

        Cost:
            ``improve_candidates`` symmetric Gauss-Seidel iterations on ``k`` columns
            (``GaussSeidelSmoother``'s Cost) plus its ``prepare``; nothing when it is 0.

        Args:
            A (torch.Tensor): Dense fine-grid matrix ``(n, n)``.

        Returns:
            NearNullSpace: The candidates the fine level aggregates against.

        Raises:
            ValueError: If ``candidates`` does not have ``n`` rows.
        """
        if self._candidates is None:
            candidates = NearNullSpace.constant(A, self._dofs_per_node)
        else:
            candidates = NearNullSpace(
                self._candidates.to(dtype=A.dtype, device=A.device), self._dofs_per_node
            )
        if candidates.vectors.shape[0] != A.shape[0]:
            raise ValueError(
                f"candidates have {candidates.vectors.shape[0]} rows, the matrix {A.shape[0]}"
            )
        if self._improve_candidates == 0:
            return candidates
        vectors = candidates.vectors
        relaxed = (
            GaussSeidelSmoother()
            .prepare(A)
            .smooth(torch.zeros_like(vectors), vectors, self._improve_candidates)
        )
        return NearNullSpace(relaxed, candidates.dofs_per_node)

    def build_level(
        self, A: torch.Tensor, candidates: NearNullSpace
    ) -> tuple[torch.Tensor, DenseTransferOperator, NearNullSpace]:
        """Build one coarse level of ``A`` against ``candidates``.

        Cost: ``build_transfer``'s, with the tentative step ``fit_candidates`` (or, for
        one scalar candidate with ``ScalarTentative.INDICATOR``, the indicator matrix
        scaled by the candidate), after node strength and standard aggregation when
        there are several candidates or dofs per node.

        Args:
            A (torch.Tensor): Dense level matrix ``(n, n)``.
            candidates (NearNullSpace): The level's near-null-space candidates.

        Returns:
            tuple[torch.Tensor, DenseTransferOperator, NearNullSpace]: ``(A_coarse,
                transfer, coarse_candidates)``.
        """
        vectors = candidates.vectors
        if candidates.is_single_scalar:
            aggregate = standard_aggregation(strength_of_connection(A, self._theta))
            tentative, coarse_vectors = self._scalar_tentative(aggregate, vectors)
        else:
            strength = node_strength(A, candidates.dofs_per_node, self._theta)
            tentative, coarse_vectors = fit_candidates(standard_aggregation(strength), vectors)
        omega = jacobi_omega(A, PROLONGATION_NOMINAL, self._omega)
        prolongation = smoothed_prolongation(A, tentative, omega)
        coarse_matrix = prolongation.T @ A @ prolongation
        return (
            coarse_matrix,
            DenseTransferOperator(prolongation),
            NearNullSpace(coarse_vectors, vectors.shape[1]),
        )

    def _scalar_tentative(
        self, aggregate: torch.Tensor, vectors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dense tentative ``T`` and coarse candidate of one scalar candidate ``(n, 1)``.

        Args:
            aggregate (torch.Tensor): Each node's aggregate, ``-1`` if isolated.
            vectors (torch.Tensor): The candidate, shape ``(n, 1)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``(T, coarse_vectors)``.

        Raises:
            ValueError: If every node is isolated (no strong connection at this level).
        """
        match self._tentative:
            case ScalarTentative.NORMALIZED:
                require_coarse_node(aggregate)
                return fit_candidates(aggregate, vectors)
            case ScalarTentative.INDICATOR:
                tentative = (
                    piecewise_constant_prolongation(aggregate, dtype=vectors.dtype) * vectors
                )
                coarse = torch.ones(
                    tentative.shape[1], 1, dtype=vectors.dtype, device=vectors.device
                )
                return tentative, coarse

    def build_hierarchy(self, matrix: torch.Tensor, n_levels: int) -> MultigridHierarchy:
        """Build ``n_levels`` levels, each aggregating against its finer level's ``R``.

        Cost: ``fine_candidates`` once, then ``build_level`` per coarse level.

        Args:
            matrix (torch.Tensor): Dense finest matrix.
            n_levels (int): Total number of levels, including the finest.

        Returns:
            MultigridHierarchy: The unprepared hierarchy.
        """
        candidates = self.fine_candidates(matrix)
        matrices, transfers, block_sizes = [matrix], [], []
        for _ in range(n_levels - 1):
            block_sizes.append(candidates.dofs_per_node)
            coarse_matrix, transfer, candidates = self.build_level(matrices[-1], candidates)
            matrices.append(coarse_matrix)
            transfers.append(transfer)
        return assemble_hierarchy(matrices, transfers, block_sizes)


class TargetDimensionCoarsening:
    """Reaches a target coarse dimension by searching `AggregationCoarsening`'s theta.

    `theta` is a strength-of-connection threshold — the coarse dimension it
    produces is emergent, not chosen, and empirically a *step function* of
    `theta` rather than a smooth or even monotonic one (a small change in
    `theta` can jump the realized dimension by a large amount, or not move
    it at all). This wraps `AggregationCoarsening` from the outside — it
    only calls its existing public ``build_transfer`` and never modifies it
    — to give aggregation coarsening the same "set the coarse dimension
    directly" ergonomics a fixed-rank strategy like `PODCoarseningStrategy`
    already has.

    **Why exhaustive grid search, not bisection or a black-box optimizer**:
    re-verified directly against `standard_aggregation` (the current
    field-standard three-pass algorithm, not the single-pass
    `greedy_aggregation` this class originally wrapped) that realized
    dimension is genuinely, not just theoretically, non-monotonic in
    `theta` on realistic heterogeneous stiffness matrices — a 5x5 2D
    5-point-stencil grid (n=25) with a central disk-shaped "soft
    inclusion" patch (radius 2, 13 of 25 nodes, stencil weights scaled
    1000x softer — the "soft sphere in a stiffer medium" case this class
    exists to serve) jumps from a realized dimension of 6 at theta=0.01 to
    8 at theta=0.02, and a 20x20 analog with the same soft-inclusion
    construction (49-node patch, both 10x and 1000x softness) shows further
    non-monotone jumps deeper into its theta range (e.g. 70 -> 74
    aggregates from theta=0.08 to 0.09). See
    `tests/.../conftest.py::soft_inclusion_2d_stiffness` and
    `TestTargetDimensionCoarsening.test_realized_dimension_is_not_monotonic_in_theta`
    for the exact fixture and reproduction. The mechanism: `standard_aggregation`'s
    Pass 1 is a left-to-right, order-dependent seeding process (which node
    becomes unblocked first, and therefore seeds, depends on the exact
    strength graph at each `theta`), so a stricter `theta` can change which
    node claims a given neighbor and shift the aggregate count either way,
    even though the underlying strength-of-connection graph only ever
    shrinks as `theta` grows. On the flat, homogeneous `poisson_1d` fixture
    this never surfaces (see
    `tests/.../test_amg.py::TestTargetDimensionCoarsening`'s two-plateau
    docstring) — uniform stencils don't create the local competition
    between seeds that produces it — which is exactly why that fixture
    alone was insufficient to settle the question; heterogeneous stiffness
    is required to trigger it. Bisection assumes monotonicity and can
    converge to the wrong plateau given a matrix like the one above. A
    sampler built for expensive, high-dimensional, exploitably-smooth
    objectives (Optuna, Bayesian optimization) earns nothing here either:
    `theta` is a single bounded scalar, each trial is one cheap dimension
    probe, and there is no smooth trend to model. `_search` uses
    `adaptive_theta_scan` (`_theta_search.py`): a `step`-spaced *coarse*
    pass (log-spaced, not linear — see that module's docstring) followed
    by bisection of every disagreeing interval down past `step`. A plain
    fixed `step` grid, linear or log, is not enough on its own: on a
    heterogeneous 25x25 soft-inclusion grid, the true `theta -> dim` staircase has plateaus
    only ~0.003-0.006 wide sitting between much wider ones, so a `step`
    anywhere near a typical default (0.01-0.1) can straddle and skip them
    outright — silently handing back the same, coarser-than-intended
    dimension for two genuinely different `target_coarse_dim` requests.
    `adaptive_theta_scan` closes that: any plateau boundary the coarse
    pass detects (i.e. two adjacent coarse samples disagree) gets bisected
    down near machine precision, not just to `step`, so a plateau
    narrower than `step` but sandwiched between two disagreeing coarse
    points is still found. The one case no finite-budget grid can catch
    is a plateau narrower than the coarse spacing whose neighbors happen
    to agree on *both* sides.

    The search itself is isolated in `_search` precisely so it can be
    swapped later (e.g. for bisection) without touching `build_transfer`
    or any caller, should a future coarsening strategy make the
    `theta -> realized dimension` relationship monotonic.

    Args:
        target_coarse_dim (int): Desired realized coarse dimension.
        theta_min (float): Lower bound of the `theta` search grid.
        theta_max (float): Upper bound of the `theta` search grid.
        step (float): Grid spacing; smaller values give finer resolution at
            proportionally higher cost (one `build_transfer` call per step).
        omega (float): Prolongation Jacobi-smoothing damping, forwarded to
            each candidate `AggregationCoarsening`.
        cache_candidates (bool): If ``True``, the winning candidate's full
            `AggregationCoarsening.build_transfer` is memoized by
            `(A, theta, omega)` (object identity on `A`) via a shared
            `weak_memo` (entries die with the matrix), so a sibling instance searching the same
            matrix and landing on the same `theta` reuses the build instead
            of repeating it. Off by default - opt in only when multiple
            instances against the same matrix are expected (e.g. several
            `target_coarse_dim` values in one comparison sweep); the cache
            keeps matrix tensors alive up to `maxsize` entries, an
            unnecessary memory trade-off for a single one-shot instance.
    """

    def __init__(
        self,
        target_coarse_dim: int,
        *,
        theta_min: float,
        theta_max: float,
        step: float,
        omega: float | None = None,
        cache_candidates: bool = False,
    ) -> None:
        """Store the target dimension and search parameters; unbuilt until `build_transfer`.

        Args:
            target_coarse_dim (int): Desired realized coarse dimension.
            theta_min (float): Lower bound of the `theta` search grid.
            theta_max (float): Upper bound of the `theta` search grid.
            step (float): Grid spacing for the exhaustive search.
            omega (float | None): Prolongation Jacobi-smoothing damping, or
                ``None`` for the spectral rule ``(4/3) / rho(D^-1 A)``.
            cache_candidates (bool): Share the winning candidate's full
                build across instances against the same matrix - see the
                class docstring.
        """
        self._target_coarse_dim = target_coarse_dim
        self._theta_min = theta_min
        self._theta_max = theta_max
        self._step = step
        self._omega = omega
        self._cache_candidates = cache_candidates
        self._theta: float | None = None
        self._realized_coarse_dim: int | None = None

    @property
    def target_coarse_dim(self) -> int:
        """The requested coarse dimension.

        Returns:
            int: The value passed at construction.
        """
        return self._target_coarse_dim

    def realized_coarse_dim(self, A: torch.Tensor) -> int:
        """The actual coarse dimension the closest-matching theta produced.

        Triggers ``build_transfer(A)`` if the search hasn't run yet (lazy,
        cached — a second call never repeats the search). Named to match
        the ``A`` parameter name convention used throughout this module.

        Args:
            A (torch.Tensor): Fine-grid matrix, forwarded to
                ``build_transfer`` only if not already built.

        Returns:
            int: The realized coarse dimension.
        """
        if self._realized_coarse_dim is None:
            self.build_transfer(A)
        assert self._realized_coarse_dim is not None
        return self._realized_coarse_dim

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: e.g. ``"TargetDimensionCoarsening(target_coarse_dim=3,
                realized_coarse_dim=3)"``, or a "not yet built" variant
                before the first ``build_transfer``/``realized_coarse_dim``
                call.
        """
        if self._realized_coarse_dim is None:
            return f"TargetDimensionCoarsening(target_coarse_dim={self._target_coarse_dim}, not yet built)"
        return (
            f"TargetDimensionCoarsening(target_coarse_dim={self._target_coarse_dim}, "
            f"realized_coarse_dim={self._realized_coarse_dim})"
        )

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, DenseTransferOperator]:
        """Search `theta`, then build the coarse level at the closest-matching value.

        The winning `theta` and its realized coarse dimension are cached as
        ``self._theta``/``self._realized_coarse_dim`` afterward (mirroring
        `AggregationCoarsening`'s own private-attribute convention), so
        callers that already have this object can read the result directly
        instead of triggering a second full search.

        Cost:
            Dense ``(n, n)`` matrix, ``T`` the number of ``theta`` probes the
            adaptive scan takes (coarse grid plus bisections, set by ``step`` and
            the plateau boundaries found), ``s_t`` the strong connections at probe
            ``t``. The strength ratios are computed once (``W = 4n^2``, about 9
            kernels); each probe is one ``n^2`` comparison plus a host aggregation
            (``O(n + s_t)`` host steps, depth ``3n``) and one count read, and the
            winning ``theta`` gets one full ``AggregationCoarsening.build_transfer``
            (``W_agg``, ``D_agg``, ``L_agg``, ``S_agg`` as documented there).
            ``W = 4n^2 + T n^2 + W_agg``, ``Q`` about ``8Vn^2 + T(n^2 + 8s_t)``
            bytes plus the build's, ``D = 3nT + D_agg`` (the probes run one after
            the other on the host), ``L = 9 + 3T + L_agg`` and ``S = 3T + S_agg``
            (each probe's ``nonzero``, its host copy and the count read). With
            ``cache_candidates`` a repeated ``(A, theta, omega)`` skips the full
            build. The search is host-bound: ``T`` sequential aggregations, not the
            one Galerkin product, set its time for large ``T``.

        Args:
            A (torch.Tensor): Fine-grid matrix ``A``, shape ``(n, n)``. Named
                to match the ``CoarseningStrategy`` protocol's parameter
                name exactly (structural typing checks parameter names for
                positional-or-keyword parameters).

        Returns:
            tuple[torch.Tensor, DenseTransferOperator]:
                ``(A_coarse, transfer)`` from the `AggregationCoarsening`
                candidate whose realized coarse dimension is closest to
                ``target_coarse_dim``.
        """
        theta, a_coarse, transfer = self._search(A)
        self._theta = theta
        self._realized_coarse_dim = int(a_coarse.shape[0])
        return a_coarse, transfer

    def _search(self, A: torch.Tensor) -> tuple[float, torch.Tensor, DenseTransferOperator]:
        """Adaptively scan the `theta` grid, keeping the closest match to `target_coarse_dim`.

        The sole extension point for swapping the search algorithm (e.g.
        for bisection, if a future coarsening strategy makes
        ``theta -> realized dimension`` monotonic) — everything else on
        this class (`build_transfer`'s caching, the constructor) is
        independent of how the search itself is performed.

        Dense: builds against dense `AggregationCoarsening`. See
        ``torchalg.sparse.preconditioners.amg.coarsening
        .TargetDimensionCoarsening`` for the sparse-CSR sibling (same
        search algorithm, via the shared `torchalg.utils.theta_search
        .adaptive_theta_scan`, built against the sparse `AggregationCoarsening`
        instead). Sampling uses a cheap dimension-only probe (strength +
        aggregation, skipping prolongation smoothing and the Galerkin
        product) for every candidate `theta`; the full
        `AggregationCoarsening.build_transfer` is called exactly once, at
        the winning `theta`.

        Args:
            A (torch.Tensor): Dense fine-grid matrix, shape ``(n, n)``.

        Returns:
            tuple[float, torch.Tensor, DenseTransferOperator]:
                ``(theta, A_coarse, transfer)`` for the candidate whose
                realized coarse dimension is closest to
                ``target_coarse_dim``.
        """
        ratios = strength_ratios(A)

        def realized_dimension(theta: float) -> int:
            aggregate = standard_aggregation(strong_at(ratios, theta))
            return int(aggregate.max().item()) + 1 if aggregate.numel() else 0

        samples = adaptive_theta_scan(
            self._theta_min, self._theta_max, self._step, realized_dimension
        )
        theta = min(samples, key=lambda sample: abs(sample[1] - self._target_coarse_dim))[0]
        if self._cache_candidates:
            a_coarse, transfer = _cached_aggregation_build_transfer(A, theta, self._omega)
        else:
            a_coarse, transfer = AggregationCoarsening(
                theta=theta, omega=self._omega, improve_candidates=0
            ).build_transfer(A)
        return theta, a_coarse, transfer


class NeuralCoarseningStrategy:
    """Coarsening with neural prolongation/restriction operators.

    Implements both ``CoarseningStrategy`` and ``BindableInputs`` so that
    static domain data (positions, theta) can be bound before the hierarchy
    is built. Injected predictors are already loaded; this class does not
    load models (that is the factory's job).

    Args:
        prolongator (ExtraInputPredictorPort): Neural predictor for
            coarse->fine mapping.
        restrictor (ExtraInputPredictorPort | None): Neural predictor for
            fine->coarse mapping, or ``None`` to use a placeholder
            (``build_transfer`` will raise).

    Note:
        ``build_transfer`` raises ``NotImplementedError`` until the neural
        operators are fully tested against a specific checkpoint format.
        The class structure is stable; only the forward pass needs wiring.
    """

    def __init__(
        self,
        prolongator: ExtraInputPredictorPort,
        restrictor: ExtraInputPredictorPort | None,
    ) -> None:
        """Store the injected neural predictors (already loaded).

        Args:
            prolongator (ExtraInputPredictorPort): Neural predictor for
                coarse->fine mapping.
            restrictor (ExtraInputPredictorPort | None): Neural predictor
                for fine->coarse mapping, or ``None`` to use a placeholder.
        """
        self._prolongator = prolongator
        self._restrictor = restrictor
        self._bound: dict[str, torch.Tensor] = {}

    @property
    def extra_input_names(self) -> tuple[str, ...]:
        """Union of required inputs from both predictors, deduplicated.

        Returns:
            tuple[str, ...]: Deduplicated names of extra tensors required by
                the prolongator and (if bound) the restrictor.
        """
        names: list[str] = list(self._prolongator.required_inputs)
        if self._restrictor is not None:
            names.extend(self._restrictor.required_inputs)
        return tuple(dict.fromkeys(names))

    def bind_inputs(self, **inputs: torch.Tensor) -> None:
        """Pre-bind domain data (positions, theta, ...) before ``build_transfer``.

        Args:
            **inputs (torch.Tensor): Named tensors; only those in
                ``extra_input_names`` are kept.
        """
        self._bound = {k: v for k, v in inputs.items() if k in self.extra_input_names}

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, NeuralTransferOperator]:
        """Build neural transfer operator for this coarse level.

        Args:
            A (torch.Tensor): Fine-grid matrix ``A``, shape ``(n, n)``. Named
                to match the ``CoarseningStrategy`` protocol's parameter
                name exactly (structural typing checks parameter names for
                positional-or-keyword parameters).

        Cost:
            Until the forward pass is wired the call raises before any tensor
            work: ``W = 0``, ``Q = 0``, ``D = 0``, ``L = 0`` and ``S = 0``. Once wired,
            it is one prolongator forward pass (``W_net``, ``D_net``, ``L_net``) plus
            the dense Galerkin product ``P^T A P``, ``2cn^2 + 2c^2 n`` flops for a
            coarse dimension ``c``.

        Returns:
            tuple[torch.Tensor, NeuralTransferOperator]: ``(A_coarse,
                transfer)`` - A_coarse uses Galerkin projection; transfer
                applies the neural P/R operators.

        Raises:
            NotImplementedError: Until the neural forward pass is wired to
                a specific checkpoint format and the coarse matrix computation
                is verified.
        """
        raise NotImplementedError(
            "NeuralCoarseningStrategy.build_transfer is not yet implemented. "
            "Wire the neural prolongator/restrictor to produce P, then compute "
            "A_coarse = P.T @ A @ P and return NeuralTransferOperator."
        )
