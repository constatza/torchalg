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

from torchalg.multigrid.aggregation import (
    AggregationCoarseningCore,
    AggregationKernels,
    TargetDimensionBackend,
    TargetDimensionCoarseningCore,
)
from torchalg.utils.tentative import fit_candidates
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

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...ports import ExtraInputPredictorPort


def _scalar_aggregate(A: torch.Tensor, theta: float) -> torch.Tensor:
    return standard_aggregation(strength_of_connection(A, theta))


def _node_aggregate(A: torch.Tensor, dofs_per_node: int, theta: float) -> torch.Tensor:
    return standard_aggregation(node_strength(A, dofs_per_node, theta))


def _indicator_tentative(aggregate: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    return piecewise_constant_prolongation(aggregate, dtype=vectors.dtype) * vectors


def _prolongation_omega(A: torch.Tensor, explicit: float | torch.Tensor | None) -> torch.Tensor:
    return jacobi_omega(A, PROLONGATION_NOMINAL, explicit)


def _galerkin(prolongation: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    return prolongation.T @ A @ prolongation


_DENSE_KERNELS = AggregationKernels(
    relaxation=GaussSeidelSmoother,
    scalar_aggregate=_scalar_aggregate,
    node_aggregate=_node_aggregate,
    fit_candidates=fit_candidates,
    indicator_tentative=_indicator_tentative,
    prolongation_omega=_prolongation_omega,
    smoothed_prolongation=smoothed_prolongation,
    galerkin=_galerkin,
    make_transfer=DenseTransferOperator,
)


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


class AggregationCoarsening(AggregationCoarseningCore[DenseTransferOperator]):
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

    _KERNELS = _DENSE_KERNELS

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, DenseTransferOperator]:
        """Build one coarse level from a dense fine-grid matrix A.

        Dense-only - see ``torchalg.sparse.preconditioners.amg.coarsening
        .AggregationCoarsening`` for the sparse-CSR sibling: same algorithm,
        separate implementation, tested against the dense result.

        Cost:
            Dense ``(n, n)`` matrix, ``c`` the realized coarse dimension, ``s`` the
            number of strong connections, ``nu_c`` the ``improve_candidates`` sweeps (four by
            default), ``V = 8`` bytes per ``float64``, once per level:
            ``W = 4 n^2 c + 2 c^2 n + 5 n^2 + W_rho + nu_c (6 n^2 + 2 n) + O(n c)``,
            ``Q = V (12 n^2 + 4 n c)`` (about) plus the Arnoldi bytes,
            ``D = 3 n + O(log n) + D_rho`` (the host aggregation passes dominate),
            ``L = 31 + L_rho`` approximately and ``S = 5 + P`` (the ``nonzero`` and its
            host copy, the aggregate count, the two boolean-mask gathers of the
            tentative prolongator scatter, one Hessenberg copy per Arnoldi pass).

            Breakdown: strength ratios and threshold cost ``5 n^2`` flops (absolute values, the
            outer product of the diagonal and its square root, the division, the comparison)
            and about ``10 V n^2`` bytes in about 10 kernels. Aggregation: one ``nonzero`` of
            the strength matrix copied to the host, then three sequential Python passes over
            the ``n`` nodes and ``s`` neighbor entries (``I = O(n^2 + n + s)`` index steps,
            depth ``3n``, no flops). Tentative prolongator: one host read of the aggregate
            count, then an ``n x c`` scatter. Damping: ``W_rho`` of ``jacobi_spectral_radius``
            (see ``JacobiSmoother``'s cost; ``P`` Arnoldi passes of ``2 n^2 m + 2 n m (m + 1)
            + 25 m^3 + 3 n (m + 1)`` flops with CPU modified Gram-Schmidt), memoized per matrix
            and so shared with a Jacobi smoother on the same level, or none for an explicit
            ``omega``. Smoothed prolongator ``P = P0 - omega D^-1 A P0``: one dense GEMM,
            ``2 n^2 c + 3 n c``. Galerkin ``(P^T A) P``: ``2 c n^2 + 2 c^2 n``. The candidate
            improvement runs ``nu_c`` dense symmetric Gauss-Seidel iterations on the fine
            level, ``nu_c (6 n^2 + 2 n)``.

            Complexity: ``O(n^2 c)`` time, ``O(n^2 + n c + c^2)`` memory (the strength
            matrix, ``P`` and ``A_c``).

            Roofline: ``W/Q`` is about ``(4c + 5) / 96`` flops per byte over the
            phase; the two GEMMs are compute-bound once ``c`` exceeds the machine
            balance (each ``W/Q`` about ``c / 4``), the strength and scatter steps are
            memory- or host-bound; the aggregation is integer-bound (``W = 0``).

            Work-depth: the ``3n``-step host aggregation and the Arnoldi recurrence
            bound the depth; the GEMMs parallelize fully (``W/D`` about
            ``4 n^2 c / log n``).

        Args:
            A (torch.Tensor): Dense fine-grid matrix ``A``, shape
                ``(n, n)``. Named to match the ``CoarseningStrategy``
                protocol's parameter name exactly (structural typing checks
                parameter names for positional-or-keyword parameters).

        Returns:
            tuple[torch.Tensor, DenseTransferOperator]: ``(A_coarse, transfer)``, where
                ``A_coarse`` is a dense ``(n_c, n_c)`` tensor (the coarse dimension is
                small by construction).
        """
        return super().build_transfer(A)


def _aggregate_at(A: torch.Tensor) -> Callable[[float], torch.Tensor]:
    ratios = strength_ratios(A)
    return lambda theta: standard_aggregation(strong_at(ratios, theta))


_DENSE_TARGET_BACKEND = TargetDimensionBackend(
    coarsening_cls=AggregationCoarsening,
    cached_build=_cached_aggregation_build_transfer,
    aggregate_at=_aggregate_at,
)


class TargetDimensionCoarsening(TargetDimensionCoarseningCore[DenseTransferOperator]):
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

    _BACKEND = _DENSE_TARGET_BACKEND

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
            ``t``, ``V = 8`` bytes. The strength ratios are computed once (``4 n^2``
            flops, about 9 kernels); each probe is one ``n^2`` comparison plus a host
            aggregation (``I = O(n^2 + n + s_t)`` index steps, depth ``3n``) and one count
            read, and the winning ``theta`` gets one full
            ``AggregationCoarsening.build_transfer`` (``W_agg``, ``D_agg``, ``L_agg``,
            ``S_agg`` as documented there).
            ``W = 4 n^2 + T n^2 + W_agg``, ``Q = 8 V n^2 + T (n^2 + 8 s_t)`` (about) bytes
            plus the build's, ``D = 3 n T + D_agg`` (the probes run one after the other on
            the host), ``L = 9 + 3 T + L_agg`` and ``S = 3 T + S_agg`` (each probe's
            ``nonzero``, its host copy and the count read). With ``cache_candidates`` a
            repeated ``(A, theta, omega)`` skips the full build.

            Complexity: ``O(T n^2 + n^2 c)`` time, ``O(n^2)`` memory.

            Roofline: ``W/Q`` is below 0.5 flops per byte over the probes (memory- and
            host-bound; the aggregation is integer-bound), then the build's roofline.

            Work-depth: the search is host-bound: ``T`` sequential aggregations, not the
            one Galerkin product, set its time for large ``T``; ``W/D`` is about
            ``n / 3`` over the probes.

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
        return super().build_transfer(A)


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

        Cost:
            Until the forward pass is wired the call raises before any tensor
            work: ``W = 0``, ``Q = 0``, ``D = 0``, ``L = 0`` and ``S = 0``. Once wired,
            it is one prolongator forward pass (``W_net``, ``D_net``, ``L_net``) plus
            the dense Galerkin product ``P^T A P``, ``2 c n^2 + 2 c^2 n`` flops for a
            coarse dimension ``c``.

            Complexity: ``O(1)`` time now; ``O(W_net + c n^2)`` once wired.

            Roofline: no work now (``W = 0``); the wired Galerkin product is
            ``W/Q`` about ``c / 4`` flops per byte.

            Work-depth: ``W/D = 0`` now; the wired product is a parallel GEMM chain.

        Args:
            A (torch.Tensor): Fine-grid matrix ``A``, shape ``(n, n)``. Named
                to match the ``CoarseningStrategy`` protocol's parameter
                name exactly (structural typing checks parameter names for
                positional-or-keyword parameters).

        Returns:
            tuple[torch.Tensor, NeuralTransferOperator]: ``(A_coarse, transfer)``;
                ``A_coarse`` uses Galerkin projection, ``transfer`` applies the neural
                P/R operators.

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
