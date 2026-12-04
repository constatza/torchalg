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

from typing import TYPE_CHECKING

import torch

from torchalg.multigrid.aggregation import (
    AggregationCoarseningCore,
    AggregationKernels,
    TargetDimensionBackend,
    TargetDimensionCoarseningCore,
)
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
from torchalg.utils.tentative import fit_candidates_csr
from torchalg.utils.weak_cache import weak_memo

if TYPE_CHECKING:
    from collections.abc import Callable


def _node_aggregate(A: torch.Tensor, dofs_per_node: int, theta: float) -> torch.Tensor:
    return sparse_standard_aggregation(sparse_node_strength(A, dofs_per_node, theta))


def _indicator_tentative(aggregate: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    indicator = sparse_piecewise_constant_prolongation(aggregate, dtype=vectors.dtype)
    return torch.sparse_csr_tensor(
        indicator.crow_indices(),
        indicator.col_indices(),
        vectors[aggregate >= 0, 0],
        size=indicator.shape,
        check_invariants=False,
    )


def _prolongation_omega(A: torch.Tensor, explicit: float | torch.Tensor | None) -> torch.Tensor:
    return jacobi_omega(A, PROLONGATION_NOMINAL, explicit)


_SPARSE_KERNELS = AggregationKernels(
    relaxation=GaussSeidelSmoother,
    scalar_aggregate=sparse_strong_aggregation,
    node_aggregate=_node_aggregate,
    fit_candidates=fit_candidates_csr,
    indicator_tentative=_indicator_tentative,
    prolongation_omega=_prolongation_omega,
    smoothed_prolongation=sparse_smoothed_prolongation,
    galerkin=form_sparse_sparse,
    make_transfer=SparseTransferOperator,
)


class AggregationCoarsening(AggregationCoarseningCore[SparseTransferOperator]):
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

    _KERNELS = _SPARSE_KERNELS

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, SparseTransferOperator]:
        """Build one coarse level from a sparse CSR fine-grid matrix A.

        Cost:
            One coarse level (setup only), ``z = nnz(A)``, ``z_S`` the strong entries, ``m = 15``
            Arnoldi steps, ``P`` Arnoldi passes (1 to 2 in practice), ``V = 8`` bytes, ``w`` the
            index width. ``W = 2z + P (2zm + 2nm(m + 1) + 25m^3 + 3n(m + 1)) + 2nm(P - 1) + W_gal +
            O(z)``, ``Q = O(z(V + w))`` per stage (every stage reads and writes its operands once;
            the Galerkin product about twice, per ``cost-model.md``), ``D = 3n + z_S + P (m (m + 1)
            / 2)(ceil(log2 n) + 1) + O(log z)``, dominated by the host-sequential aggregation and
            the Arnoldi recurrence (the other stages are maps, scans, sorts and sparse products of
            logarithmic depth), so setup does not speed up with workers; ``L = P (3m(m + 1) / 2 +
            9m) + 81`` (the CPU's modified Gram-Schmidt Arnoldi, about 530 launches per pass at ``m
            = 15``, plus 81 for the other stages); ``S = P + 11``: on a memo miss the Hessenberg
            copy of each Arnoldi pass and the row expansion of its scaled matrix, then four
            data-sized outputs in the strength filter (a row expansion, two mask gathers, a
            ``bincount``), the two host index copies of the aggregation (native call), three reads
            sizing the tentative prolongation (a count read and two mask gathers) and the row
            expansion of the ``AP0`` scaling (a GPU's sparse products and coalesces add their own
            sizing reads). A fixed ``omega`` or a memo hit drops the ``P + 1`` spectral reads and
            the Arnoldi launches (10 reads and 81 launches remain).

            Breakdown: strength (a graph step) ``W = 0``, ``I = O(z)`` (a constant number of passes
            over the ``z``-sized index and value arrays); aggregation ``W = 0``, ``I = O(n + z_S)``,
            ``D = 3n + z_S`` (``sparse_standard_aggregation``, host-sequential; on the CPU strength
            and aggregation are one native call with no data-sized strength-filter syncs); tentative
            ``P0`` ``I = O(n)``; spectral estimate ``P (2zm + 2nm(m + 1) + 25m^3 + 3n(m + 1)) +
            2nm(P - 1)`` (``jacobi_spectral_radius`` with the CPU's modified Gram-Schmidt and the
            host eigensolve, paid once per level matrix because the smoother of the same level
            shares the memoized value); smoothed prolongation ``AP0`` ``W = 2z`` (each stored entry
            of ``A`` meets one entry of ``P0``) plus an ``O(z)`` row scaling; Galerkin ``W_gal = 2
            sum nnz(P_k:) + 2 sum nnz((AP)_i:)`` (``form_sparse_sparse``).

            Complexity: O(z + P m (z + n m)) time, O(z + n m) memory; the
            coarse level is ``C_op``'s next term, ``z_{l+1} <= z``.

            Roofline: W/Q below 1 flop per byte at every stage (the index work
            has none: strength and aggregation are integer-bound with
            ``W = 0``, ``I = O(z + n)``, not a flop roofline), so setup is memory-
            and host-bound.

            Work-depth: W/D is large for strength, ``AP0`` and the Galerkin
            product (parallel); aggregation and Arnoldi are sequential.

        Args:
            A (torch.Tensor): Fine-grid matrix ``A``, shape ``(n, n)``,
                sparse CSR. Named to match the ``CoarseningStrategy``
                protocol's parameter name exactly.

        Returns:
            tuple[torch.Tensor, SparseTransferOperator]: ``(A_coarse, transfer)`` where
                ``A_coarse`` is a sparse CSR ``(n_c, n_c)``
                tensor (``form_sparse_sparse`` never densifies - see
                ``torchalg.sparse.kernels.galerkin``'s docstring). Only the
                coarsest level in a hierarchy is eventually densified, by
                the coarse solver, not here.
        """
        return super().build_transfer(A)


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


def _aggregate_at(A: torch.Tensor) -> Callable[[float], torch.Tensor]:
    return lambda theta: sparse_strong_aggregation(A, theta)


_SPARSE_TARGET_BACKEND = TargetDimensionBackend(
    coarsening_cls=AggregationCoarsening,
    cached_build=_cached_aggregation_build_transfer,
    aggregate_at=_aggregate_at,
)


class TargetDimensionCoarsening(TargetDimensionCoarseningCore[SparseTransferOperator]):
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

    _BACKEND = _SPARSE_TARGET_BACKEND

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, SparseTransferOperator]:
        """Search `theta`, then build the coarse level at the closest-matching value.

        The winning `theta` and its realized coarse dimension are cached as
        ``self._theta``/``self._realized_coarse_dim`` afterward, mirroring
        the dense sibling's convention.

        Cost:
            Totals, with ``z = nnz(A)``, ``z_S`` the strong entries of a probe, ``bt`` the full
            ``AggregationCoarsening.build_transfer`` at the winning ``theta`` (that method's Cost; a
            cache hit with ``cache_candidates`` skips it) and ``T`` the dimension probes (the
            samples of ``adaptive_theta_scan``: a log-spaced coarse pass plus bisection of its
            jumps, at most 5000): ``W = W_bt``, ``I = T O(z) + I_bt``, ``Q = T O(z w) + Q_bt``, ``D
            = T (3n + z_S) + D_bt`` (the probes run one after another, though they are independent),
            ``L = 37 T + L_bt`` and ``S = 7 T + S_bt``. The probes dominate when ``T`` is large:
            ``T`` host aggregations cost about ``T`` times the setup of a plain
            ``AggregationCoarsening`` level without its Galerkin product.

            Breakdown: A probe is one strength filter and one host aggregation (graph steps), ``z =
            nnz(A)``, ``z_S`` its strong entries: ``W = 0``, ``I = O(z)``, ``D = 3n + z_S + O(log
            z)``, ``L = 37`` and ``S = 7`` (four data-sized strength outputs, two host index copies
            and the realized-dimension read).

            Complexity: O(T z) + that of ``bt`` time, O(z) memory beyond ``bt``.

            Roofline: the probes are integer-bound (W = 0, I = O(T z)); not a flop
            roofline; the final build is ``bt``'s (memory-bound, W/Q below 1).

            Work-depth: W/D = W_bt / D, sequential: the probes and the aggregation
            host loops dominate ``D``.

        Args:
            A (torch.Tensor): Fine-grid matrix ``A``, shape ``(n, n)``,
                sparse CSR. Named to match the ``CoarseningStrategy``
                protocol's parameter name exactly.

        Returns:
            tuple[torch.Tensor, SparseTransferOperator]: ``(A_coarse, transfer)`` from the
                sparse `AggregationCoarsening`
                candidate whose realized coarse dimension is closest to
                ``target_coarse_dim``.
        """
        return super().build_transfer(A)
