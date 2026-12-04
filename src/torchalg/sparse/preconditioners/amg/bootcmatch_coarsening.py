"""BootCMatch coarsening strategy (one hierarchy level), sparse-CSR sibling.

Sparse-CSR counterpart of
``preconditioners.implementations.amg.bootcmatch_coarsening.BootCMatchCoarsening``
(dense; kept unmodified for comparison) - see that module's docstring for
the full per-level algorithm description (TOMS Algorithm 2: BootCMatch
edge weights, parallel pointer-based matching, pairwise-aggregation
prolongator construction). Every change from the dense class follows
directly from storage format, not a different algorithm:

- Edge weights/matching use this package's own sparse-CSR Components A/B
  (``kernels.bootcmatch_weights``/``kernels.bootcmatch_matching``).
- Component C (``torchalg.utils.bootcmatch_aggregation
  .bootcmatch_aggregates_from_matching``) is reused as-is, unchanged from
  the dense class's import - it is format-agnostic by construction (see
  its own module docstring).
- ``P`` is materialized sparse CSR directly from the Component C triples
  via ``kernels.prolongation.sparse_interpolation_prolongation`` (already
  existing, already used by this package's own ``BAMGCoarsening
  ._prolongation``) - never a dense intermediate.
- The Galerkin coarse operator reuses ``kernels.galerkin
  .form_sparse_sparse`` (``A_coarse = P.T @ A @ P`` via the
  CSR-transpose-via-COO workaround already documented there and already
  used by this package's own ``BAMGCoarsening.build_transfer``) - no new
  sparse-sparse product kernel.
- The smooth-vector restriction ``P.T @ w`` goes through COO for the
  transpose step, mirroring every other sparse-CSR transpose-needing
  product in this package (``BAMGCoarsening``'s own composite-prolongation
  chaining and restricted-vectors code).

References:
    - D'Ambra, P., Filippone, S., & Vassilevski, P. S. (2018). BootCMatch: A
      Software Package for Bootstrap AMG Based on Graph Weighted Matching.
      ACM Transactions on Mathematical Software, 44(4), 1-25.
"""

from __future__ import annotations

import torch

from torchalg.sparse.kernels.bootcmatch_matching import bootcmatch_parallel_matching
from torchalg.sparse.kernels.bootcmatch_weights import bootcmatch_edge_weights
from torchalg.sparse.kernels.galerkin import form_sparse_sparse
from torchalg.sparse.kernels.prolongation import sparse_interpolation_prolongation
from torchalg.utils.bootcmatch_aggregation import bootcmatch_aggregates_from_matching
from torchalg.utils.bootcmatch_options import (
    UNBOUNDED,
    CoarseBound,
    MatchingWeights,
    matching_weight_values,
)

from .transfer import SparseTransferOperator

__all__ = ["BootCMatchCoarsening"]


class BootCMatchCoarsening:
    """One coarse level of BootCMatch (TOMS Algorithm 2), sparse-CSR sibling.

    Args:
        w (torch.Tensor): Smooth vector for this level, shape ``(n,)``.
        matching_sweeps (int): Pairwise matchings composed into one level
            (TOMS Section 3): ``s`` sweeps multiply ``s`` consecutive pairwise
            prolongators, so aggregates hold up to ``2^s`` nodes.
        weights (MatchingWeights): Transform of the edge weights before matching.
        bound (CoarseBound): The hierarchy's coarse-size bound, told of every sweep and
            able to end a level's sweeps early; the default never ends one.
    """

    def __init__(
        self,
        w: torch.Tensor,
        matching_sweeps: int = 1,
        weights: MatchingWeights = MatchingWeights.RAW,
        bound: CoarseBound = UNBOUNDED,
    ) -> None:
        """Store the finest-level smooth vector, the sweeps per level and the options.

        Args:
            w (torch.Tensor): Smooth vector, shape ``(n,)``.
            matching_sweeps (int): Pairwise matchings composed into one level.
            weights (MatchingWeights): Transform of the edge weights before matching.
            bound (CoarseBound): The hierarchy's coarse-size bound.
        """
        self._vectors: dict[int, torch.Tensor] = {w.shape[0]: w}
        self._matching_sweeps = matching_sweeps
        self._weights = weights
        self._bound = bound
        self._last_prolongation: torch.Tensor | None = None

    @property
    def bound(self) -> CoarseBound:
        """The coarse-size bound after every sweep reported so far.

        Returns:
            CoarseBound: The current bound; it grows once a sweep coarsens slowly.
        """
        return self._bound

    def smooth_vector_for(self, matrix: torch.Tensor) -> torch.Tensor:
        """Currently stored smooth vector for ``matrix``'s dimension.

        Args:
            matrix (torch.Tensor): Level matrix, shape ``(n, n)``.

        Returns:
            torch.Tensor: Smooth vector, shape ``(n,)``.
        """
        return self._vectors[matrix.shape[0]]

    def set_smooth_vector(self, matrix: torch.Tensor, w: torch.Tensor) -> None:
        """Overwrite the stored smooth vector for ``matrix``'s dimension.

        Args:
            matrix (torch.Tensor): Level matrix, shape ``(n, n)``.
            w (torch.Tensor): New smooth vector, shape ``(n,)``.
        """
        self._vectors[matrix.shape[0]] = w

    @property
    def last_prolongation(self) -> torch.Tensor:
        """Sparse CSR prolongation ``P`` (all sweeps composed) from the last ``build_transfer``.

        Returns:
            torch.Tensor: Sparse CSR prolongation matrix, shape ``(n, n_c)``.

        Raises:
            RuntimeError: If ``build_transfer`` has not been called yet.
        """
        if self._last_prolongation is None:
            raise RuntimeError("build_transfer has not been called yet")
        return self._last_prolongation

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, SparseTransferOperator]:
        """Build one BootCMatch coarse level from sparse CSR ``A``.

        Cost:
            One coarse level (setup only), ``z = nnz(A)``, ``m`` the largest row count, ``V = 8``
            bytes, ``w`` the index width, ``R`` the matching rounds (data dependent; each round
            matches every locally dominant edge, so ``R`` is far below ``n`` on mesh-like graphs).
            Totals (one sweep): ``W = O(z) + R O(z) + W_gal``, ``Q = (R + O(1)) z (V + w)`` (each
            round reads the weights once; the Galerkin product about twice the one-pass bytes), ``D
            = R (ceil(log2 m) + O(1)) + O(log z)`` (the rounds are sequential; everything else is
            maps, scans and sparse products), ``L = 31.5R + 99`` (measured on 2-D Laplacian levels
            at ``R = 4`` and ``R = 8``) and ``S = R / 4 + 6`` (a GPU's sparse products and coalesces
            add their own sizing reads). Sweeps: with ``s = matching_sweeps`` the steps above repeat
            on each successive coarse matrix (each about half the previous size) and ``s - 1``
            products chain the prolongators (one entry per row, ``O(n)`` flops), so every total
            grows by less than a factor of 2.

            Breakdown: Stages, Edge weights: a constant number of passes over the stored entries,
            ``W = O(z)`` (about ``15z``), ``L = 35``, ``S = 4`` (the three masked selects of the
            kept edges and a ``bincount``). Matching (a graph step beyond its flops): per round ``W
            = O(z)`` (two scatter-reductions and the masking), ``D = ceil(log2 m) + O(1)``, ``L =
            31``, and one ``active.any()`` read every ``_SYNC_CHECK_STRIDE = 4`` rounds, so ``R``
            (the executed rounds) is a multiple of 4 and the loop reads ``R / 4 + 1`` times. That is
            the torch path (accelerators, float32); on the CPU the Rust extension runs the same
            rounds with ``R`` the exact round count, ``W = O(z)`` per round, ``L = O(1)`` and ``S =
            0`` for the whole matching. Aggregation and ``P``: ``W = 0``, ``I = O(n)``, ``S = 1``
            (the coarse count read). Galerkin ``P^T A P`` (``form_sparse_sparse``, ``W_gal``; ``P``
            has one entry per fine row, so ``A P`` costs ``2z``) and the restriction ``P^T w`` (``W
            = 2n``).

            Complexity: O((R + 1) z) time, O(z) memory.

            Roofline: W/Q = O(z) / ((R + 1) z (V + w)), below 0.2 flops per byte
            (memory-bound); the matching's bookkeeping is integer work.

            Work-depth: W/D = (R + 1) O(z) / (R (ceil(log2 m) + O(1))), parallel:
            each round is fully parallel over the stored entries; only the round
            count and the host reads bound the depth.

        Args:
            A (torch.Tensor): Sparse CSR fine-grid matrix, shape ``(n, n)``.

        Returns:
            tuple[torch.Tensor, SparseTransferOperator]: ``(A_coarse, transfer)``.
        """
        coarse_matrix, prolongation = self._pairwise(A)
        n_fine = A.shape[0]
        for _ in range(self._matching_sweeps - 1):
            if not 0 < coarse_matrix.shape[0] < n_fine or self._sweep_done(
                n_fine, coarse_matrix.shape[0]
            ):
                break
            next_matrix, next_prolongation = self._pairwise(coarse_matrix)
            if not 0 < next_matrix.shape[0] < coarse_matrix.shape[0]:
                break
            n_fine = coarse_matrix.shape[0]
            coarse_matrix, prolongation = next_matrix, prolongation @ next_prolongation
        else:
            # The last kept sweep has not been reported to the bound yet.
            if 0 < coarse_matrix.shape[0] < n_fine:
                self._sweep_done(n_fine, coarse_matrix.shape[0])
        self._last_prolongation = prolongation
        return coarse_matrix, SparseTransferOperator(prolongation)

    def _sweep_done(self, n_fine: int, n_coarse: int) -> bool:
        """Report one kept sweep to the bound; ``True`` ends the level's sweeps."""
        self._bound, stop = self._bound.sweep_done(n_fine, n_coarse)
        return stop

    def _pairwise(self, A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One pairwise matching of ``A``: ``(P^T A P, P)``, storing ``P^T w`` for the coarse grid.

        Args:
            A (torch.Tensor): Sparse CSR fine-grid matrix, shape ``(n, n)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Sparse CSR coarse matrix and prolongator.
        """
        w = self._vectors[A.shape[0]]
        weights, fine_only_mask = bootcmatch_edge_weights(w, A)
        if self._weights is not MatchingWeights.RAW:
            weights = torch.sparse_csr_tensor(
                weights.crow_indices(),
                weights.col_indices(),
                matching_weight_values(weights.values(), self._weights),
                size=weights.shape,
                check_invariants=False,
            )
        match_of = bootcmatch_parallel_matching(weights, fine_only_mask)
        row, col, value, n_coarse = bootcmatch_aggregates_from_matching(w, match_of)

        n = A.shape[0]
        prolongation = sparse_interpolation_prolongation(row, col, value.to(A.dtype), (n, n_coarse))

        coarse_matrix = form_sparse_sparse(prolongation, A)

        p_coo = prolongation.to_sparse_coo()
        restricted_w = torch.sparse.mm(p_coo.t(), w.unsqueeze(1)).squeeze(1)
        self._vectors[coarse_matrix.shape[0]] = restricted_w
        return coarse_matrix, prolongation
