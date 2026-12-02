"""Sparse-native SA-AMG coarsening, sparse-CSR sibling.

Sparse-CSR counterpart of
``preconditioners.implementations.amg.coarsening.AggregationCoarsening``
(dense; kept unmodified for comparison).
Same algorithm, separate implementation, tested against the dense result: the
sparse tree never imports the dense tree (enforced by ``tach.toml``).
Builds the strength/aggregation/prolongation chain via this package's own
sparse-native kernels end to end, never densifying the fine-grid matrix.

``TargetDimensionCoarsening`` here is the sparse-CSR sibling of the dense
``TargetDimensionCoarsening`` - same algorithm (adaptive theta search via
the shared, format-agnostic ``torchalg.utils.theta_search.adaptive_theta_scan``,
wrapping this module's own ``AggregationCoarsening``), disambiguated by
package: same public shape, same name, dense and sparse never import each
other.
"""

from __future__ import annotations

import torch

from torchalg.multigrid import MultigridHierarchy, assemble_hierarchy
from torchalg.sparse.kernels.galerkin import form_sparse_sparse
from torchalg.sparse.kernels.prolongation import sparse_piecewise_constant_prolongation
from torchalg.sparse.preconditioners.amg._jacobi_omega import PROLONGATION_NOMINAL, jacobi_omega
from torchalg.sparse.preconditioners.amg._node_strength import sparse_node_strength
from torchalg.sparse.preconditioners.amg.aggregation import (
    sparse_smoothed_prolongation,
    sparse_standard_aggregation,
    sparse_strong_aggregation,
)
from torchalg.sparse.preconditioners.amg.smoothers import GaussSeidelSmoother
from torchalg.sparse.preconditioners.amg.transfer import SparseTransferOperator
from torchalg.utils.tentative import (
    NearNullSpace,
    ScalarTentative,
    fit_candidates_csr,
    require_coarse_node,
)
from torchalg.utils.theta_search import adaptive_theta_scan
from torchalg.utils.weak_cache import weak_memo

IMPROVE_CANDIDATE_SWEEPS = 4
"""PyAMG's ``improve_candidates`` default: four symmetric Gauss-Seidel sweeps on ``A x = 0``.

Relaxation damps the high-frequency part of each fine-level candidate, so ``B``
approaches the true near-null space. On ``D A D`` (a diagonally scaled Laplacian,
near-null space ``D^-1 1``) PCG drops from 90 to 14 iterations at n = 5 041, for about
5-8 % more setup; on Poisson-type matrices the count is unchanged.
"""


class AggregationCoarsening:
    """Smoothed aggregation AMG coarsening using sparse CSR tensors (SA-AMG).

    Sparse-CSR sibling of the dense
    ``preconditioners.implementations.amg.coarsening.AggregationCoarsening``
    - same name, disambiguated by package. Implements the same five-step
    coarsening algorithm from Vanek, Mandel & Brezina (1996) as the dense
    class, entirely via sparse-native kernels (no dense ``(n, n)``
    intermediate at any step):

    1. Strength-of-connection (``sparse_strength_of_connection``).
    2. Aggregation (``sparse_standard_aggregation``); on the CPU both run as one native
       call, ``sparse_strong_aggregation``.
    3. Tentative prolongation P0 (``fit_candidates_csr``, or
       ``sparse_piecewise_constant_prolongation`` scaled by the candidate).
    4. Smoothed prolongation (``sparse_smoothed_prolongation``).
    5. Galerkin coarse matrix (``form_sparse_sparse``).

    Near-null space: each level aggregates against candidates ``B``
    (``NearNullSpace``). The fine level starts from ``candidates`` (default: PyAMG's
    ``kron(1, I_d)``, the constant for a scalar matrix) and relaxes them with
    ``improve_candidates`` symmetric Gauss-Seidel sweeps on ``A x = 0`` (PyAMG's
    ``improve_candidates``, fine level only). One scalar candidate ``b`` keeps the fused
    strength-and-aggregation path on every level; its tentative columns follow
    ``tentative`` (``ScalarTentative``): by default PyAMG's unit-norm ``b_agg / |b_agg|``
    with the column norms as the coarse candidate, or ``b`` restricted to each
    aggregate with the constant as the coarse candidate. Several candidates or dofs per
    node go through node strength, standard aggregation and ``fit_candidates`` (PyAMG's
    QR per aggregate),
    and the coarse level inherits ``R`` with ``k`` dofs per node. ``build_hierarchy``
    threads the coarse candidates from level to level; ``build_transfer`` builds one
    level as a fine level.

    Args:
        theta (float): Strength-of-connection threshold theta in (0, 1).
        omega (float | torch.Tensor | None): Jacobi damping for the
            prolongation smoother. ``None`` (default) is ``(4/3) /
            rho(D^{-1}A)``, estimated once per level matrix; a float or 0-d
            tensor fixes it.
        candidates (torch.Tensor | None): Fine-level near-null-space candidates
            ``(n, k)``, node-major (rigid-body modes for elasticity). ``None`` is
            ``kron(1, I_d)``.
        dofs_per_node (int): Dofs per node of the fine matrix (node-major rows).
        improve_candidates (int): Symmetric Gauss-Seidel sweeps relaxing the fine-level
            candidates on ``A x = 0``; 0 keeps them as given.
        tentative (ScalarTentative): Tentative columns of one scalar candidate:
            ``NORMALIZED`` (default, PyAMG's) or ``INDICATOR``.

    References:
        - Vanek, P., Mandel, J., & Brezina, M. (1996). Algebraic multigrid by
          smoothed aggregation for second and fourth order elliptic problems.
          Computing, 56(3), 179-196.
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
            float | torch.Tensor | None: The value passed at construction.
        """
        return self._omega

    def __str__(self) -> str:
        """Human-readable structural summary.

        Returns:
            str: e.g. ``"AggregationCoarsening(theta=0.25, omega=0.67)"``.
        """
        omega = self._omega
        if isinstance(omega, torch.Tensor):
            omega = omega.item()
        omega_text = "auto" if omega is None else f"{omega:.3g}"
        return f"AggregationCoarsening(theta={self._theta:.3g}, omega={omega_text})"

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, SparseTransferOperator]:
        """Build one coarse level from a sparse CSR fine-grid matrix A.

        Cost:
            Per level, ``z = nnz(A)``, ``z_S`` the strong entries, ``m = 15``
            Arnoldi steps, ``P`` Arnoldi passes (1 to 2 in practice):
            strength ``W = O(z)`` (a constant number of passes over the
            ``z``-sized index and value arrays); aggregation ``W = 0``,
            ``I = O(n + z_S)``, ``D = 3n + z_S`` (``sparse_standard_aggregation``,
            host-sequential; on the CPU strength and aggregation are one native call with no
            data-sized strength-filter syncs); tentative ``P0`` ``O(n)``; spectral estimate
            ``W = P (2zm + 2nm(m + 1) + 25m^3)`` (``jacobi_spectral_radius`` with
            the CPU's modified Gram-Schmidt and the host eigensolve, paid
            once per level matrix because the smoother of the same level
            shares the memoized value); smoothed prolongation ``AP0`` ``W = 2z``
            (each stored entry of ``A`` meets one entry of ``P0``) plus an
            ``O(z)`` row scaling; Galerkin ``W = 2 sum nnz(P_k:) + 2 sum
            nnz((AP)_i:)`` (``form_sparse_sparse``).
            Totals: ``W = 2z + P (2zm + 2nm(m + 1) + 25m^3) + W_gal + O(z)``;
            ``D = 3n + z_S + P m (ceil(log2 n) + 1) * O(1) + O(log z)``, dominated by
            the host-sequential aggregation and the Arnoldi recurrence (the other
            stages are maps, scans, sorts and sparse products of logarithmic depth),
            so setup does not speed up with workers; ``L = O(P m)`` Arnoldi kernels
            (``O(P m^2)`` with the CPU's modified Gram-Schmidt, about 540 per pass
            at ``m = 15``) plus 81 for the other stages; ``S = P + 11``: on a memo
            miss the Hessenberg copy of each Arnoldi pass and the row expansion of
            its scaled matrix, then four data-sized outputs in the strength filter
            (a row expansion, two mask gathers, a ``bincount``), the two host index
            copies of the aggregation (native call), three reads sizing the tentative
            prolongation (a count read and two mask gathers) and the row expansion
            of the ``AP0`` scaling (a GPU's sparse products and coalesces add their
            own sizing reads). A fixed ``omega`` or a memo hit drops the ``P + 1``
            spectral terms (``S = 10``, ``L = 81``).
            Roofline: every stage has ``W/Q`` below 1 flop per byte (the
            index work has none), so setup is memory- and host-bound.
            Work-depth: strength, ``AP0`` and the Galerkin product are
            parallel (large ``W/D``); aggregation and Arnoldi are not.

        Args:
            A (torch.Tensor): Fine-grid matrix ``A``, shape ``(n, n)``,
                sparse CSR. Named to match the ``CoarseningStrategy``
                protocol's parameter name exactly.

        Returns:
            tuple[torch.Tensor, SparseTransferOperator]: ``(A_coarse,
                transfer)`` where ``A_coarse`` is a sparse CSR ``(n_c, n_c)``
                tensor (``form_sparse_sparse`` never densifies - see
                ``torchalg.sparse.kernels.galerkin``'s docstring). Only the
                coarsest level in a hierarchy is eventually densified, by
                the coarse solver, not here.
        """
        coarse_matrix, transfer, _ = self.build_level(A, self.fine_candidates(A))
        return coarse_matrix, transfer

    def fine_candidates(self, A: torch.Tensor) -> NearNullSpace:
        """The fine level's candidates: given or ``kron(1, I_d)``, then relaxed on ``A x = 0``.

        Cost:
            ``improve_candidates`` symmetric Gauss-Seidel iterations on ``k`` columns
            (``GaussSeidelSmoother``'s Cost) plus its ``prepare``; nothing when it is 0.

        Args:
            A (torch.Tensor): Fine-grid matrix, sparse CSR ``(n, n)``.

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
    ) -> tuple[torch.Tensor, SparseTransferOperator, NearNullSpace]:
        """Build one coarse level of ``A`` against ``candidates``.

        Cost: ``build_transfer``'s, with the tentative step ``fit_candidates_csr`` (or,
        for one scalar candidate with ``ScalarTentative.INDICATOR``, the indicator
        scatter scaled by the candidate), after node strength and standard aggregation
        when there are several candidates or dofs per node.

        Args:
            A (torch.Tensor): Level matrix, sparse CSR ``(n, n)``.
            candidates (NearNullSpace): The level's near-null-space candidates.

        Returns:
            tuple[torch.Tensor, SparseTransferOperator, NearNullSpace]: ``(A_coarse,
                transfer, coarse_candidates)``.
        """
        vectors = candidates.vectors
        if candidates.is_single_scalar:
            aggregate = sparse_strong_aggregation(A, self._theta)
            tentative, coarse_vectors = self._scalar_tentative(aggregate, vectors)
        else:
            strength = sparse_node_strength(A, candidates.dofs_per_node, self._theta)
            aggregate = sparse_standard_aggregation(strength)
            tentative, coarse_vectors = fit_candidates_csr(aggregate, vectors)
        omega = jacobi_omega(A, PROLONGATION_NOMINAL, self._omega)
        prolongation = sparse_smoothed_prolongation(A, tentative, omega)
        coarse_matrix = form_sparse_sparse(prolongation, A)
        return (
            coarse_matrix,
            SparseTransferOperator(prolongation),
            NearNullSpace(coarse_vectors, vectors.shape[1]),
        )

    def _scalar_tentative(
        self, aggregate: torch.Tensor, vectors: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tentative CSR ``T`` and coarse candidate of one scalar candidate ``(n, 1)``.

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
                return fit_candidates_csr(aggregate, vectors)
            case ScalarTentative.INDICATOR:
                indicator = sparse_piecewise_constant_prolongation(aggregate, dtype=vectors.dtype)
                tentative = torch.sparse_csr_tensor(
                    indicator.crow_indices(),
                    indicator.col_indices(),
                    vectors[aggregate >= 0, 0],
                    size=indicator.shape,
                    check_invariants=False,
                )
                coarse = torch.ones(
                    indicator.shape[1], 1, dtype=vectors.dtype, device=vectors.device
                )
                return tentative, coarse

    def build_hierarchy(self, matrix: torch.Tensor, n_levels: int) -> MultigridHierarchy:
        """Build ``n_levels`` levels, each aggregating against its finer level's ``R``.

        Cost: ``fine_candidates`` once, then ``build_level`` per coarse level.

        Args:
            matrix (torch.Tensor): Finest matrix, sparse CSR.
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


@weak_memo
def _cached_aggregation_build_transfer(
    A: torch.Tensor, theta: float, omega: float | None
) -> tuple[torch.Tensor, SparseTransferOperator]:
    """Build (and cache) one sparse `AggregationCoarsening` candidate for `(A, theta, omega)`.

    `A` hashes and compares by object identity (the default for
    `torch.Tensor`), so this only dedupes calls sharing the exact matrix
    object already resident from one search - never a false hit across two
    distinct, coincidentally-equal matrices. Backs
    `TargetDimensionCoarsening`'s `cache_candidates=True` option - the
    sparse-CSR sibling of the dense tree's own
    `_cached_aggregation_build_transfer`.
    """
    return AggregationCoarsening(theta=theta, omega=omega, improve_candidates=0).build_transfer(A)


class TargetDimensionCoarsening:
    """Reaches a target coarse dimension by searching sparse `AggregationCoarsening`'s theta.

    Sparse-CSR sibling of the dense
    ``preconditioners.implementations.amg.coarsening.TargetDimensionCoarsening``
    - same name, disambiguated by package, same adaptive-theta-search
    algorithm (shared via ``torchalg.utils.theta_search.adaptive_theta_scan``,
    a dependency-free leaf with no dense/sparse assumption of its own - see
    that module's docstring). The only differences from the dense class:

    - The cheap dimension-only probe in `_search` uses
      `sparse_strength_of_connection`/`sparse_standard_aggregation` instead
      of the dense `strength_of_connection`/`standard_aggregation`. The
      aggregate tensor's ``-1``-for-isolated / max-plus-one convention for
      the realized dimension is identical between dense and sparse (see
      `sparse_standard_aggregation`'s docstring), so `realized_dimension`
      is otherwise line-for-line the same as the dense version.
    - The winning-theta full build calls this module's own sparse
      `AggregationCoarsening`, returning `SparseTransferOperator` (not
      `DenseTransferOperator`).
    - `A` is a sparse CSR tensor throughout, never densified.

    See the dense class's docstring
    (``preconditioners.implementations.amg.coarsening.TargetDimensionCoarsening``)
    for the full rationale behind exhaustive adaptive grid search over
    bisection or a black-box optimizer - realized coarse dimension is a
    non-monotonic step function of `theta` on heterogeneous matrices under
    either `standard_aggregation` implementation, dense or sparse.

    Args:
        target_coarse_dim (int): Desired realized coarse dimension.
        theta_min (float): Lower bound of the `theta` search grid.
        theta_max (float): Upper bound of the `theta` search grid.
        step (float): Coarse-pass spacing budget for `adaptive_theta_scan`.
        omega (float | None): Prolongation Jacobi-smoothing damping,
            forwarded to each candidate `AggregationCoarsening`; ``None``
            for the spectral rule ``(4/3) / rho(D^-1 A)``.
        cache_candidates (bool): If ``True``, the winning candidate's full
            `AggregationCoarsening.build_transfer` is memoized by
            `(A, theta, omega)` (object identity on `A`) via a shared
            `weak_memo` (entries die with the matrix), so a sibling instance searching the same
            matrix and landing on the same `theta` reuses the build instead
            of repeating it. Off by default - see the dense class's
            docstring for the same off-by-default rationale.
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
            step (float): Coarse-pass spacing budget for the search.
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
        cached - a second call never repeats the search).

        Args:
            A (torch.Tensor): Fine-grid matrix, sparse CSR, forwarded to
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

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, SparseTransferOperator]:
        """Search `theta`, then build the coarse level at the closest-matching value.

        The winning `theta` and its realized coarse dimension are cached as
        ``self._theta``/``self._realized_coarse_dim`` afterward, mirroring
        the dense sibling's convention.

        Cost:
            ``T`` dimension probes (the samples of ``adaptive_theta_scan``: a
            log-spaced coarse pass plus bisection of its jumps, at most 5000) and one
            full ``AggregationCoarsening.build_transfer`` at the winning ``theta``
            (``bt``, that method's Cost; a cache hit with ``cache_candidates`` skips
            it). A probe is one strength filter and one host aggregation, ``z = nnz(A)``,
            ``z_S`` its strong entries: ``W = O(z)``, ``D = 3n + z_S + O(log z)``,
            ``L = 37`` and ``S = 7`` (four data-sized strength outputs, two host index
            copies and the realized-dimension read). Totals:
            ``W = T O(z) + W_bt``, ``D = T (3n + z_S) + D_bt`` (the probes run one
            after another, though they are independent), ``L = 37 T + L_bt`` and
            ``S = 7 T + S_bt``. The probes dominate when ``T`` is large: ``T`` host
            aggregations cost about ``T`` times the setup of a plain
            ``AggregationCoarsening`` level without its Galerkin product.

        Args:
            A (torch.Tensor): Fine-grid matrix ``A``, shape ``(n, n)``,
                sparse CSR. Named to match the ``CoarseningStrategy``
                protocol's parameter name exactly.

        Returns:
            tuple[torch.Tensor, SparseTransferOperator]: ``(A_coarse,
                transfer)`` from the sparse `AggregationCoarsening`
                candidate whose realized coarse dimension is closest to
                ``target_coarse_dim``.
        """
        theta, a_coarse, transfer = self._search(A)
        self._theta = theta
        self._realized_coarse_dim = int(a_coarse.shape[0])
        return a_coarse, transfer

    def _search(self, A: torch.Tensor) -> tuple[float, torch.Tensor, SparseTransferOperator]:
        """Adaptively scan the `theta` grid, keeping the closest match to `target_coarse_dim`.

        Sampling uses a cheap dimension-only probe (sparse strength +
        aggregation, skipping prolongation smoothing and the Galerkin
        product) for every candidate `theta`; the full sparse
        `AggregationCoarsening.build_transfer` is called exactly once, at
        the winning `theta` - mirrors the dense sibling's `_search` split.

        Args:
            A (torch.Tensor): Fine-grid matrix, shape ``(n, n)``, sparse CSR.

        Returns:
            tuple[float, torch.Tensor, SparseTransferOperator]: ``(theta,
                A_coarse, transfer)`` for the candidate whose realized
                coarse dimension is closest to ``target_coarse_dim``.
        """

        def realized_dimension(theta: float) -> int:
            aggregate = sparse_strong_aggregation(A, theta)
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
