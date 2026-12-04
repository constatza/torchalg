"""BootCMatch coarsening strategy (one hierarchy level), dense sibling.

Implements ``CoarseningStrategy`` (``torchalg.multigrid.protocols``) using
D'Ambra, Filippone, Vassilevski's compatible-weighted-matching coarsening
(ACM TOMS 44(4), 2018, Algorithm 2): per level, compute BootCMatch edge
weights (Component A - ``_bootcmatch_weights.bootcmatch_edge_weights``),
run the parallel pointer-based matching (Component B -
``_bootcmatch_matching.bootcmatch_parallel_matching``), then build the
tentative prolongator from the matching (Component C -
``torchalg.utils.bootcmatch_aggregation.bootcmatch_aggregates_from_matching``,
shared with the sparse sibling since it is format-agnostic).

Same per-level shape as ``bootstrap.BAMGCoarsening``/
``coarsening.AggregationCoarsening`` elsewhere in this package: holds the
current smooth vector ``w`` keyed by matrix dimension (restricted
level-to-level exactly like those classes restrict their test vectors),
and ``build_transfer`` does the per-level work.

``P`` is materialized dense via a plain scatter-assignment (the same
pattern ``BAMGCoarsening._prolongation`` already uses for its own
coarse-identity-row scatter step) - this class never writes a new
materialization kernel. The Galerkin coarse operator reuses a plain
``P.T @ A @ P`` matmul chain, exactly as the dense ``BAMGCoarsening``
already does for its own Galerkin product.

References:
    - D'Ambra, P., Filippone, S., & Vassilevski, P. S. (2018). BootCMatch: A
      Software Package for Bootstrap AMG Based on Graph Weighted Matching.
      ACM Transactions on Mathematical Software, 44(4), 1-25.
"""

from __future__ import annotations

import torch

from torchalg.utils.bootcmatch_aggregation import bootcmatch_aggregates_from_matching
from torchalg.utils.bootcmatch_options import (
    UNBOUNDED,
    CoarseBound,
    MatchingWeights,
    matching_weight_values,
)
from torchalg.utils.dense_transfer import DenseTransferOperator

from ._bootcmatch_matching import bootcmatch_parallel_matching
from ._bootcmatch_weights import bootcmatch_edge_weights

__all__ = ["BootCMatchCoarsening"]


class BootCMatchCoarsening:
    """One coarse level of BootCMatch (TOMS Algorithm 2), dense.

    Stateful ``CoarseningStrategy``: holds the current smooth vector ``w``
    keyed by matrix dimension, restricted to the coarse grid at the end of
    every ``build_transfer`` call, the same dimension-keyed-dict pattern
    ``BAMGCoarsening`` uses for its test vectors.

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
        """Dense prolongation tensor ``P`` (all sweeps composed) from the last ``build_transfer``.

        Returns:
            torch.Tensor: Prolongation matrix, shape ``(n, n_c)``.

        Raises:
            RuntimeError: If ``build_transfer`` has not been called yet.
        """
        if self._last_prolongation is None:
            raise RuntimeError("build_transfer has not been called yet")
        return self._last_prolongation

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, DenseTransferOperator]:
        """Build one BootCMatch coarse level from dense ``A``.

        Cost:
            Dense ``(n, n)`` matrix, ``c`` the coarse dimension (about ``n / 2``,
            one column per matched pair or singleton), ``R`` the matching rounds
            (data dependent; the loop runs ``R`` rounded up to a multiple of 4),
            ``V = 8`` bytes per ``float64``, once per level:
            ``W = 2 c n^2 + 2 c^2 n + 2 n c + 10 n^2 + O(n)`` and
            ``I = R n^2`` (the matching comparisons are not flops),
            ``Q = V (20 + 5R) n^2 + 2 V n c`` (about),
            ``D = R (ceil(log2 n) + O(1)) + O(log n)``, ``L = 22R + 70`` approximately and
            ``S = R / 4 + 2`` (the stop checks at rounds ``0, 4, ..., R`` and the coarse
            dimension).

            Breakdown: edge weights (eq. 10, every ``(i, j)`` position, then masked to the
            stored edges) cost about ``10 n^2`` flops and ``20 V n^2`` bytes in about 20
            kernels of constant depth. Matching: per round an ``n^2`` mask, ``where``, copy and
            row ``argmax`` (``n^2`` comparisons, about ``5 V n^2`` bytes, depth
            ``ceil(log2 n) + O(1)``, about 18 kernels), with one host read of the stop
            condition every fourth round. Aggregates: ``O(n)`` vectorized work and one host
            read of ``c``. Prolongator scatter into a dense ``n x c`` tensor, Galerkin
            ``(P^T A) P`` and the coarse smooth vector ``P^T w``.

            Complexity: ``O((c + R) n^2)`` time, ``O(n^2)`` memory (the weights, the
            masked copies and the dense ``n x c`` prolongator).

            Roofline: ``W/Q`` is about ``(2c + 10) / (8 (20 + 5R))`` flops per byte over
            the phase; the Galerkin GEMMs are compute-bound at large ``n``, the weight
            and matching passes are memory-bound ``n^2`` sweeps (the matching itself
            is integer-bound, ``W = 0``).

            Work-depth: every round is fully parallel over the ``n^2`` positions, so
            the depth is set by ``R``, not by ``n`` (unlike the host-sequential
            aggregation of ``AggregationCoarsening``).

            Sweeps: with ``s = matching_sweeps`` the steps above repeat on each
            successive coarse matrix (each about half the previous size) and ``s - 1``
            products chain the prolongators (one entry per row, ``W = O(n)``), so every
            total grows by less than a factor of 2.

        Args:
            A (torch.Tensor): Fine-grid matrix, shape ``(n, n)``.

        Returns:
            tuple[torch.Tensor, DenseTransferOperator]: ``(A_coarse, transfer)``.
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
        return coarse_matrix, DenseTransferOperator(prolongation)

    def _sweep_done(self, n_fine: int, n_coarse: int) -> bool:
        """Report one kept sweep to the bound; ``True`` ends the level's sweeps."""
        self._bound, stop = self._bound.sweep_done(n_fine, n_coarse)
        return stop

    def _pairwise(self, A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One pairwise matching of ``A``: ``(P^T A P, P)``, storing ``P^T w`` for the coarse grid.

        Args:
            A (torch.Tensor): Fine-grid matrix, shape ``(n, n)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Coarse matrix and prolongator.
        """
        w = self._vectors[A.shape[0]]
        weights, fine_only_mask = bootcmatch_edge_weights(w, A)
        weights = matching_weight_values(weights, self._weights)
        match_of = bootcmatch_parallel_matching(weights, fine_only_mask)
        row, col, value, n_coarse = bootcmatch_aggregates_from_matching(w, match_of)

        n = A.shape[0]
        prolongation = torch.zeros(n, n_coarse, dtype=A.dtype, device=A.device)
        prolongation[row, col] = value.to(A.dtype)

        coarse_matrix = prolongation.T @ A @ prolongation
        self._vectors[coarse_matrix.shape[0]] = prolongation.T @ w
        return coarse_matrix, prolongation
