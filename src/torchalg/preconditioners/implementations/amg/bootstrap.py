"""Bootstrap AMG (BAMG): coarsening strategy, bootstrap setup loop, preconditioner preset.

Wires together the pure kernels of ``_compatible_relaxation.py`` ([AD11] Algorithm 1),
``_algebraic_distance.py`` ([AD11] Sec. 4) and ``_least_squares.py`` ([STATUS14] Sec. 3) into
a working ``CoarseningStrategy``/preconditioner pair, following
the Bootstrap AMG setup of [BAMG11]/[STATUS14] and the "prebuilt
hierarchy" preset pattern ``adaptive.py`` already established for alpha-SA.

Every section number cited below refers to the paper it is tagged with. MGE
is implemented in ``_mge.py`` and opt-in via ``k_e`` - see below.

References:
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). Bootstrap
      AMG. SIAM J. Sci. Comput. 33(2), 612-632. Cited as [BAMG11].
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). An algebraic
      distances measure of AMG strength of connection. arXiv:1106.5990.
      Cited as [AD11].
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2015). Bootstrap
      algebraic multigrid: status report, open problems, and outlook. Numer.
      Math. Theor. Meth. Appl. 8(1). arXiv:1406.1819. Cited as [STATUS14].
    - Brannick, J. J., & Falgout, R. D. (2010). Compatible relaxation and
      coarsening in algebraic multigrid. SIAM J. Sci. Comput. 32(3),
      1393-1416. Cited as [BF10]: Algorithm 3.1 (the compatible-relaxation
      independent set).

Scope decisions (v1). Each is tagged against what [BAMG11]/[STATUS14] themselves say:
**mandatory** means the paper describes no sanctioned variant without it, so
skipping it is a correctness gap, not a style choice; **optional** means the
paper itself presents the omitted piece as an add-on enhancement over an
already-valid baseline, so the right fix is to expose it as a configurable
knob, not to silently hardcode one setting.

- **Multigrid eigensolver (MGE, [STATUS14] Sec. 4) - RESOLVED: implemented
  in ``_mge.py``, opt-in via ``k_e``.** Bootstrap cycles improve test
  vectors by running the current AMG cycle on ``A x = 0`` alone by default
  ([STATUS14] Sec. 4, confirmed: "the
  algorithm begins with relaxation applied to the homogeneous system,
  A_l x_l = 0, (4.1)... this overall process is then repeated with the
  current AMG method applied in addition to (or replacing) relaxation");
  [STATUS14] frames MGE as an enhancement layered on this already-functional
  relaxation-only baseline (its Tables 1-3 report working two-grid solvers
  before MGE is even introduced; MGE then "consistently improves the
  performance... when compared to" those results, confirmed verbatim
  against Table 4's surrounding text) - not as required infrastructure, so
  ``k_e=0`` (the default) keeps the historical MGE-free behavior exactly.
  ``k_e > 0`` runs ``_mge.multigrid_eigensolver`` each bootstrap cycle:
  solve the coarsest level's small generalized eigenproblem directly, then
  interpolate and relax the eigenvectors up through every finer level
  (``_mge.py``'s own module docstring has the index-convention translation
  from the papers' numbering). The resulting eigenvector columns are
  appended to the relaxation-improved test vectors at every level
  (``k = k_r + k_e`` total for the LS/LSR fit - [STATUS14] Tables 4-5,
  confirmed: "k_r = ``|V^r|`` = 8 and k_e = ``|V^e|`` = 8... combined to form the
  set of TVs V"). A prior read of this module attributed the same material
  to "[BAMG11] Sec. 4.2"/"Sec. 3, Sec. 5"/"Table 4.4-4.5"; [BAMG11] could
  not be fetched this session, so those specific numbers are unconfirmed
  (STATUS14's own numbering, used above, is flat - Sec. 4, Table 4/5, no
  subsections).
  ``test_vector_weights``'s ``T = I`` reduction (used in both
  ``_algebraic_distance.algebraic_distance`` and this module's
  ``_prolongation``) is only paper-valid "on the finest level, or before
  any MGE enrichment" - **partially resolved, TODO(bamg-fidelity,
  needs-check) remains.** ``BAMGCoarsening`` now tracks the composite
  prolongation ``P_l = P_0 P_1 ... P_{l-1}`` incrementally as
  ``build_transfer`` runs level by level (``_composite``, ``None`` -
  meaning ``T = I`` - only at the true finest level of each bootstrap
  cycle's coarsening pass), computes ``test_vector_weights`` with it once per
  level and hands the same weights to both call sites, where ``T_l = P_l^H P_l``
  enters only as ``<T v, v> = ||P_l v||^2`` (the Gram matrix is never formed;
  ``composite=None`` preserves every existing ``k_e=0`` caller's exact behavior). ``T_l =
  P_l^H P_l`` and the composite-prolongation chaining formula are confirmed
  directly against [STATUS14] Sec. 4 (arXiv:1406.1819) - that part is
  solid. **What is NOT confirmed:** that ``omega_kappa`` (the LS/LSR fit
  weight this ``T`` now feeds) is actually supposed to use this same
  ``T_l``. That specific link rests only on an earlier secondary
  transcription, attributed to [BAMG11] Sec. 2/eq. 4.1 - a paper that could
  not be fetched from any mirror tried this session. A direct [STATUS14]
  check of ``omega_kappa`` itself found it described only as ``||v||_A^2 =
  <Av,v>``, with no ``T`` mentioned and an explicit statement that "there is
  no statement linking this T operator to the omega_kappa weights" in that
  paper - not a contradiction (STATUS14's own tables are MGE-free, so it may
  simply not need the fuller formula), but not confirmation either, and
  that transcription has already been shown wrong once
  on an unverifiable [BAMG11]-attributed claim (the LSR single-vector
  schedule). TODO: get [BAMG11] itself (or other independent confirmation)
  before treating this wiring as more than plausible; until then it is
  live but unverified for the weight-formula application (MGE's own use of
  ``T_l`` for the Rayleigh quotient, in ``_mge.py``, is unaffected and
  independently confirmed).
  **Known limitation, not a deviation from [BAMG11]/[STATUS14]:** at small
  problem sizes with ``k_e`` comparable to ``k_r`` (e.g. ``k_r=k_e=8`` on
  ``N=31`` 1D Poisson), the enriched test-vector set can occasionally push
  compatible-relaxation coarsening ([AD11] Algorithm 1) to a degenerate single-level
  outcome (measured: 2 of 8 setup seeds at ``N=31``; seed-sensitive, not
  deterministic - CR's own coarsening ratio is inherently less predictable
  than the papers' geometric mesh-doubling coarsening, a pre-existing
  fragility this module's ``_build_levels`` already handles for the
  non-MGE case, not a new failure mode MGE introduces). Callers hitting
  ``BootstrapAMGPreconditioner``'s "produced a single level" ``ValueError``
  with ``k_e > 0`` should lower ``k_e`` relative to ``k_r`` or ``max_coarse``
  relative to ``matrix``'s size.
- **Guidance-graph simplification (CONFIRMED CORRECT against [AD11]
  Algorithm 1).** ``compatible_relaxation_coarsening``'s ``guidance_graph``
  (the Gap-1 fix below) is, by Task 1's own design, a single fixed argument
  for the *whole* CR outer loop - never recomputed as the coarse set ``C``
  grows, exactly like the plain-matrix-graph default it replaces. This
  module follows the same shape: the algebraic-distance strength graph
  ``M_d`` (eq. 4.4) is built once, before any point is marked coarse (every
  node is an "F" candidate for eq. 4.4's own ``i, j in F`` filter at that
  point), and held fixed through CR's loop. This does not admit any edge the
  true, iteration-refreshed ``M_d`` would have excluded:
  ``_independent_set_of``'s own ``eligible``/``candidates`` bookkeeping
  already restricts every lookup to genuinely still-eligible (not-yet-coarse)
  nodes regardless of what the guidance graph itself contains. Checked
  directly against [AD11] (arXiv:1106.5990) Algorithm 1: it computes its
  algebraic-distance matrix once, at initialization, and never recomputes it
  as the independent-set loop proceeds - this module already matches that.
- **Every-level test-vector improvement (RESOLVED: no longer finest-only).**
  [STATUS14] Sec. 4's own description of the base bootstrap loop
  (independent of MGE, confirmed directly),
  improves the test vectors on *every* level; the paper offers no
  finest-only variant as a sanctioned alternative, so this was a mandatory
  fix, not an optional knob. A prior read of this module attributed the
  same outer loop additionally to "[BAMG11] Sec. 5"; [BAMG11] could not be
  fetched this session, so that section number is unconfirmed.
  ``BootstrapSetup._improve_levels`` now runs the current partial
  hierarchy's cycle rooted at *each* level ``l`` (sub-hierarchy from ``l``
  down to the coarsest) on that level's own ``A_l x_l = 0`` - the same
  linearity identity ``_improve_test_vectors`` already used for the finest
  level alone, generalized to every level that has a coarser level below it.
  ``_build_levels`` accepts the resulting per-level vectors as an optional
  override of its restriction-derived defaults (``level_vectors``), used
  only during bootstrap-refinement passes, not the initial hierarchy build.
- **LSR practical schedule - RESOLVED against [STATUS14] Sec. 3 directly
  (Table 1 caption, verified against arXiv:1406.1819, not merely a secondary
  transcription).** Quoted exactly: "the update ... used in the LSR
  formulation is applied only to 20% of the entries of the TVs for which the
  associated values of the residual r_i^(kappa) are largest in absolute
  value." Every test vector is corrected - the paper never restricts this
  to a single vector anywhere, a claim checked by an explicit text search of
  the full document - each at the 20% of F-points with the largest absolute
  value of **that same vector's own** residual ``r^(kappa) = A v^(kappa)``
  (eq. 7), not a residual combined across vectors
  (``BAMGCoarsening._fit_vectors``). The paper's own wording is ambiguous
  between a combined-across-vectors and a per-vector reading of "20% of the
  entries of the TVs"; per-vector is used here, since it is the only
  reading that does not implicitly assume every test vector's residual sits
  on a comparable scale to every other's - the same fairness problem this
  fix closes for a single vector's row selection would otherwise resurface
  one level up, across vectors.

  An earlier version of this module instead read a secondary transcription's
  (itself claiming to transcribe [BAMG11] 2011, a PDF that could not be
  independently fetched or verified in this session - every mirror tried
  failed) description of a "single TV with the largest weight" schedule,
  and exposed it as an optional ``lsr_single_vector`` toggle alongside a
  combined-residual "every vector" default. Once [STATUS14] was read
  directly and found to contradict the single-vector claim, that toggle was
  removed rather than kept as an unverifiable option: the per-vector,
  every-vector schedule above is now the only behavior, with a regression
  test (``test_bamg_coarsening_fit_vectors_corrects_every_vector_at_its_own_top_residual_points``)
  constructed so a combined-residual selection and a per-vector one
  disagree and are distinguishable.
- **Near-null-space seed vectors (RESOLVED: exposed as ``seed_vectors``).**
  [STATUS14] Table 3 presents seeding a known near-null vector (e.g. the
  constant vector ``1``) as a "when known" enhancement over an
  already-valid random-only baseline, not a requirement. ``BootstrapSetup.run``
  and ``BootstrapAMGPreconditioner.__init__`` accept ``seed_vectors: torch.Tensor
  | None`` (default ``None``, preserving the historical random-only
  behavior), concatenated alongside the ``k_r`` random draws by
  ``_seeded_test_vectors`` - deliberately additive rather than replacing,
  unlike ``adaptive.py``'s ``initial_candidates`` (which replaces the
  initial random start): that asymmetry follows the two papers' own
  conventions, not an inconsistency between the two presets.
- **Test-vector distribution vs. CR's internal probe distribution - FIXED
  (real bug, not just a fidelity gap): exposed as ``test_vector_draw``.**
  [STATUS14] Sec. 3's Table 1 specifies the initial ``k_r`` test vectors as
  "generated randomly with a normal distribution ... N(0,1)"; this module's
  single injectable ``draw`` source was, before this fix, reused both for
  that and for compatible relaxation's own internal convergence-rate probe
  (``cr_rate`` in ``_compatible_relaxation.py``, documented to expect a
  uniform ``[0, 1)`` start - its finite, ``nu``-sweep power-iteration-style
  estimate is sensitive to how strongly the start vector is already biased
  toward the near-constant/smooth mode, which a uniform ``[0,1)`` draw is
  and a mean-zero N(0,1) draw is not). Reusing one ``draw`` for both meant
  switching the test-vector distribution to match [STATUS14] silently broke
  CR: reproduced directly, not merely inferred - a normal-distributed
  ``draw`` collapsed compatible-relaxation coarsening to a single level on
  every matrix tried, including a plain 256-node isotropic 2D Poisson
  fixture, while the identical setup with a uniform ``draw`` (or with CR's
  own probe kept uniform while only the test vectors go normal) coarsened
  normally. ``BootstrapSetup.run``/``BootstrapAMGPreconditioner.__init__``
  now accept ``test_vector_draw: Callable[[int], torch.Tensor] | None``
  (default ``None``, reusing ``draw`` - the historical, still-supported
  behavior for callers who never need the two distributions to differ),
  used only for the initial ``k_r`` test vectors; ``draw`` keeps seeding
  CR's probe regardless. See ``test_bootstrap.py``'s
  ``test_bootstrap_setup_run_normal_test_vectors_do_not_break_cr_coarsening``
  for the regression case, and
  ``tests/benchmarks/preconditioners/test_bootstrap_amg.py``'s
  ``test_bootstrap_amg_matches_status14_table1_exact_setup`` for the fix
  applied to reproduce Table 1's exact setup end-to-end.
- **Solve-time cycle sweep counts (RESOLVED: exposed as ``n_pre``/``n_post``).**
  [STATUS14] treats smoothing-sweep counts as experiment-specific, not
  mandated (its Table 1 sweeps eta = 2, 4, 6, 8; V(2,2) is "results from
  [7]," a reported configuration, not a required setting).
  ``BootstrapAMGPreconditioner.__init__`` accepts ``n_pre``/``n_post``
  (default ``1, 1``, preserving the historical hardcoded V(1,1)), threaded
  through ``_presets.prebuilt_cycle`` to the underlying ``VCycle``, which
  already supported both.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from torchalg.multigrid.bootstrap_setup import BootstrapAMGResult, BootstrapSetup
from torchalg.multigrid.candidates import require_coarsening
from torchalg.preconditioners.base import PreconditionerContext, PreconditionerNotReadyError
from torchalg.utils.numerics import ZERO_PIVOT_TOL

from ._algebraic_distance import (
    NeighborhoodMemo,
    NeighborhoodOf,
    algebraic_distance,
    depth_neighborhood,
    strength_graph,
    test_vector_weights,
)
from ._compatible_relaxation import compatible_relaxation_coarsening
from ._least_squares import (
    batched_ls_interpolation_rows,
    batched_select_interpolatory_set,
    ls_interpolation_row,
    padded_candidate_sets,
)
from ._mge import multigrid_eigensolver
from ._presets import GS_SETUP_CYCLE, PrebuiltCoarsening, prebuilt_cycle, seeded_draw
from .amg import AMGPreconditioner
from .hierarchy import MultigridHierarchy
from .smoothers import GaussSeidelSmoother
from .transfer import DenseTransferOperator

if TYPE_CHECKING:
    from typing import Self

    from .protocols import MultigridSmoother

_LSR_TARGET_FRACTION = 0.2
"""Fraction of F-points corrected by LSR - [STATUS14] Table 1's caption gives
this practical 20%/largest-residual schedule; [STATUS14] Sec. 3's own text
attributes the same result to "[7]" ([BAMG11]) but the exact section within
[BAMG11] (previously cited here as "Sec. 4") was never independently
confirmed, since [BAMG11] could not be fetched this session."""


class BAMGCoarsening:
    """One coarse level of Bootstrap AMG ([BAMG11]/[STATUS14] per-level setup block).

    This CR-based coarsening (and its sparse sibling,
    ``torchalg.sparse.preconditioners.amg.bootstrap.BAMGCoarsening``) is this
    codebase's dense-recommended Bootstrap AMG. Its coarse-point selection
    (compatible relaxation's greedy, strict-priority-order independent set)
    is sequential by the algorithm's own mathematical structure - each
    decision depends on every earlier one - not an implementation gap, so it
    does not batch the way ``torchalg...amg.bootcmatch``'s compatible
    *weighted matching* coarsening does. The sparse sibling stays correct
    and oracle-tested against this class, but for sparse/large-scale use,
    prefer ``BootCMatchPreconditioner`` instead.

    Stateful ``CoarseningStrategy``: holds the current test vectors keyed by
    matrix dimension (coarsening strictly shrinks ``n``, so the dimension
    identifies the level, so a dimension-keyed dict suffices). ``BootstrapSetup`` relaxes/improves
    the stored vectors between levels and bootstrap cycles via
    ``set_test_vectors``; ``build_transfer`` reads them, coarsens, and
    stores their canonical restriction ``V_C`` (the coarse-point rows) under
    the coarse dimension for the next level.

    One ``build_transfer(A)`` call implements CR-coarsening ([AD11]
    Algorithm 1, guided by the [AD11] Sec. 4 algebraic-distance strength graph - see the
    module docstring's guidance-graph note), per-F-point interpolatory-set
    selection ([AD11] Sec. 4.3), LS/LSR fitting ([STATUS14] eq. 3.1-3.2) and the Galerkin
    coarse operator - everything in the per-level setup block except the
    leading ``eta``-sweep relaxation, which is ``BootstrapSetup``'s
    responsibility (the same relaxed vectors also seed the CR loop itself).

    **Robustness addition, not part of the literal paper algorithm:** if
    ``select_interpolatory_set`` returns an empty ``C_i`` for an F-point,
    that row falls back to the single strongest candidate by algebraic
    distance (``argmax`` of ``r_ij`` over the candidate set, [AD11] eq.
    4.3) instead of being left all-zero. An all-zero row of ``P`` makes
    that F-point permanently invisible to the coarse grid - it receives no
    coarse-grid correction at all - which silently degrades the cycle far
    more than a merely suboptimal caliber-one row would. [AD11] Sec. 4.3's
    greedy rule has no such case because its penalization test is stated on
    a near-order-one relative residual; this is the defensive floor for the
    degenerate inputs that can still reach it. The one case that keeps an
    all-zero row is an empty coarse set (``C = {}``, a legitimate CR
    outcome - see ``BootstrapSetup._build_levels``), where there is simply
    nothing to interpolate from; that pass is discarded by the caller.

    Args:
        test_vectors (torch.Tensor): Test vectors for this level, shape
            ``(n, k)``.
        relaxation (MultigridSmoother): Smoother CR binds to the level matrix
            once per coarsening (e.g. ``GaussSeidelSmoother()``).
        nu (int): CR sweeps per stage (default ``5``).
        delta (float): CR stopping tolerance (default ``0.7``).
        theta_ad (float): Algebraic-distance strength threshold
            (default ``0.5``).
        caliber (int): Maximum interpolatory-set size ``c``.
        gamma (float): Interpolatory-set caliber-growth penalization
            exponent (default ``1.5``).
        use_lsr (bool): Apply the LSR residual correction ([STATUS14] eq. 3.2)
            before fitting; plain LS ([STATUS14] eq. 3.1) if ``False``.
        depth (int): Algebraic-distance search depth ``d``; the LS-ring
            candidate neighborhood uses ``d_LS = d + 2`` (eq. 4.5).
        draw (Callable[[int], torch.Tensor] | None): Uniform ``[0, 1)``
            random-vector source for CR; a seeded default if ``None``.
        seed (int): Seed of the default draw source.
    """

    def __init__(
        self,
        test_vectors: torch.Tensor,
        relaxation: MultigridSmoother,
        *,
        nu: int = 5,
        delta: float = 0.7,
        theta_ad: float = 0.5,
        caliber: int = 4,
        gamma: float = 1.5,
        use_lsr: bool = True,
        depth: int = 1,
        draw: Callable[[int], torch.Tensor] | None = None,
        seed: int = 0,
        neighborhood_of: NeighborhoodOf = depth_neighborhood,
    ) -> None:
        """Store hyperparameters and the finest-level test vectors.

        Args:
            test_vectors (torch.Tensor): Test vectors for this level.
            relaxation (MultigridSmoother): Smoother CR binds to the level matrix.
            nu (int): CR sweeps per stage.
            delta (float): CR stopping tolerance.
            theta_ad (float): Algebraic-distance strength threshold.
            caliber (int): Maximum interpolatory-set size.
            gamma (float): Caliber-growth penalization exponent.
            use_lsr (bool): Apply the LSR residual correction before fitting.
            depth (int): Algebraic-distance search depth.
            draw (Callable[[int], torch.Tensor] | None): Uniform ``[0, 1)``
                random-vector source for CR.
            seed (int): Seed of the default draw source.
            neighborhood_of (NeighborhoodOf): Evaluates a level matrix's
                neighborhoods; pass the setup run's ``NeighborhoodMemo`` so
                the finest level's are evaluated once per run, not per pass.
        """
        self._neighborhood_of = neighborhood_of
        self._relaxation = relaxation
        self._nu = nu
        self._delta = delta
        self._theta_ad = theta_ad
        self._caliber = caliber
        self._gamma = gamma
        self._use_lsr = use_lsr
        self._depth = depth
        self._draw = draw if draw is not None else seeded_draw(seed)
        self._vectors: dict[int, torch.Tensor] = {test_vectors.shape[0]: test_vectors}
        self._last_prolongation: torch.Tensor | None = None
        self._composite: torch.Tensor | None = None
        """Composite prolongation ``P_l = P_0 P_1 ... P_{l-1}`` from the
        *current* level ``l`` up to the finest level, built incrementally as
        ``build_transfer`` runs level by level; ``None`` at the finest level
        (no coarsening has happened yet within this pass, so ``T_0 = I``
        trivially). A fresh ``BAMGCoarsening`` per
        bootstrap cycle (``BootstrapSetup._coarsening_from``) means this
        always starts ``None`` at the true finest level, matching the
        natural reading of [STATUS14]'s composite-interpolation definition
        (``P_l = P_0 ... P_{l-1}`` for ``l = 1, ..., L``; the empty product
        at ``l = 0`` is the identity, so ``T_0 = I`` - the paper states the
        chain for ``l >= 1`` and does not spell out the ``l = 0`` case
        explicitly)."""

    def test_vectors_for(self, matrix: torch.Tensor) -> torch.Tensor:
        """Currently stored test vectors for ``matrix``'s dimension.

        Args:
            matrix (torch.Tensor): Level matrix, shape ``(n, n)``.

        Returns:
            torch.Tensor: Test vectors, shape ``(n, k)``.
        """
        return self._vectors[matrix.shape[0]]

    def set_test_vectors(self, matrix: torch.Tensor, vectors: torch.Tensor) -> None:
        """Overwrite the stored test vectors for ``matrix``'s dimension.

        Args:
            matrix (torch.Tensor): Level matrix, shape ``(n, n)``.
            vectors (torch.Tensor): New test vectors, shape ``(n, k)``.
        """
        self._vectors[matrix.shape[0]] = vectors

    @property
    def last_prolongation(self) -> torch.Tensor:
        """Raw prolongation tensor ``P`` from the most recent ``build_transfer`` call.

        Returns:
            torch.Tensor: Prolongation matrix, shape ``(n, n_c)``.

        Raises:
            RuntimeError: If ``build_transfer`` has not been called yet.
        """
        if self._last_prolongation is None:
            raise RuntimeError("build_transfer has not been called yet")
        return self._last_prolongation

    def build_transfer(self, A: torch.Tensor) -> tuple[torch.Tensor, DenseTransferOperator]:
        """Build one Bootstrap AMG coarse level from ``A``.

        Cost:
            Dense ``(n, n)`` matrix, ``k`` test vectors, ``c`` coarse points, ``m`` fine
            rows at padded candidate width ``w``, ``d`` the algebraic-distance depth,
            ``s`` compatible-relaxation stages, ``V = 8`` bytes per ``float64``, once per
            level: ``W = 2 (2d) n^3 + W_CR + 2 c n^2 + 2 c^2 n + O(n^2 k) + O(m w k caliber)``
            (the neighborhood GEMMs dominate when not memoized),
            ``Q = V (2d + 10) n^2`` (about) plus the CR bytes, ``D = D_CR + O(d log n)``
            (the host-sequential independent sets dominate), ``L = L_CR + O(caliber)``
            and ``S = S_CR + O(1)`` (the coarse and fine point ``nonzero`` reads, the
            candidate packing, the working-tensor copies to the host and the fallback
            test).

            Breakdown: the depth-``d`` and depth-``d + 2`` neighborhoods are ``d - 1`` and
            ``d + 1`` dense boolean-as-float GEMMs of ``2n^3`` each (memoized per matrix
            and setup run, so the finest level pays them once); the algebraic distance
            costs ``O(n^2 k)``; the compatible relaxation is as in
            ``compatible_relaxation_coarsening`` (``W_CR``, ``D_CR = O(s nu n + s n)``);
            the LSR correction is one ``2n^2 k`` product; the interpolatory-set selection
            costs about ``(8 caliber - 1) m w k`` and the row fits ``O(m caliber^2 k)``
            on the host (``batched_select_interpolatory_set``); then the Galerkin product
            ``2cn^2 + 2c^2 n``, the test-vector restriction ``V_C`` (a ``ck`` gather)
            and the composite prolongator product.

            Complexity: ``O(d n^3 + s nu n^2 + c n^2)`` time (``O(c n^2 + s nu n^2)``
            with memoized neighborhoods), ``O(n^2)`` memory (neighborhoods, distance,
            dense prolongator).

            Roofline: ``W/Q`` is about ``n / 6`` flops per byte in the neighborhood
            GEMMs (compute-bound at large ``n``) and about 0.25 elsewhere
            (memory-bound); the independent sets are integer-bound.

            Work-depth: the GEMMs and the selection are parallel; the CR coarsening is a
            host-sequential chain, so the step does not speed up with workers.

        Args:
            A (torch.Tensor): Fine-grid matrix, shape ``(n, n)``.

        Returns:
            tuple[torch.Tensor, DenseTransferOperator]: ``(A_coarse, transfer)``.
        """
        test_vectors = self._vectors[A.shape[0]]
        weights = test_vector_weights(test_vectors, A, composite=self._composite)
        distance = algebraic_distance(
            test_vectors,
            A,
            depth=self._depth,
            weights=weights,
            neighborhood_of=self._neighborhood_of,
        )
        coarse_mask = self._coarse_mask(A, distance)
        prolongation = self._prolongation(A, test_vectors, coarse_mask, distance, weights)
        coarse_matrix = prolongation.T @ A @ prolongation
        self._last_prolongation = prolongation
        # [STATUS14] Sec. 4 restricts the TVs to the coarse grid; Sec. 3's restriction
        # to a set is the canonical one, V_C (P is the identity on C).
        self._vectors[coarse_matrix.shape[0]] = test_vectors[coarse_mask]
        self._composite = (
            prolongation if self._composite is None else self._composite @ prolongation
        )
        return coarse_matrix, DenseTransferOperator(prolongation)

    def _coarse_mask(self, A: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
        """Compatible-relaxation coarse set, guided by the algebraic-distance graph.

        ``strength_graph`` is directional by design (``r_ij != r_ji``, see
        ``_algebraic_distance.py``'s module docstring), while
        ``_independent_set_of`` consults only row ``i`` of whatever graph it
        is handed - so a one-directional edge ``j -> i`` would let both ``i``
        and ``j`` be marked coarse in the same stage, which is not an
        independent set with respect to the strength relation. The graph is
        therefore symmetrized *here*, at the call site that owns the choice,
        by union (``M | M^T``: an edge exists if either direction is strong)
        rather than intersection: the union is the conservative option, since
        it blocks strictly more simultaneous coarse picks and so can only
        make the independent set safer, whereas the intersection would keep
        exactly the one-directional edges that cause the problem.

        Args:
            A (torch.Tensor): Fine-grid matrix, shape ``(n, n)``.
            distance (torch.Tensor): Algebraic-distance matrix ``r``, shape
                ``(n, n)`` ([AD11] eq. 4.3).

        Returns:
            torch.Tensor: Boolean coarse mask, shape ``(n,)``.
        """
        all_fine = torch.ones(A.shape[0], dtype=torch.bool, device=A.device)
        # `distance` (and therefore `directed`) is computed once per level
        # from the vectors at level entry and never refreshed as C grows
        # within this call - confirmed to match [AD11] Algorithm 1, which
        # does the same (see the module docstring's "Guidance-graph
        # simplification" entry).
        directed = strength_graph(distance, all_fine, theta_ad=self._theta_ad)
        return compatible_relaxation_coarsening(
            A,
            self._relaxation,
            nu=self._nu,
            delta=self._delta,
            draw=self._draw,
            guidance_graph=directed | directed.T,
        )

    def _fit_vectors(
        self,
        A: torch.Tensor,
        test_vectors: torch.Tensor,
        fine_points: torch.Tensor,
    ) -> torch.Tensor:
        """Test vectors the LS fit uses: LSR-corrected if enabled, else as-is.

        [STATUS14] Sec. 3 (Table 1 caption, verified directly against
        arXiv:1406.1819): "the update ... used in the LSR formulation is
        applied only to 20% of the entries of the TVs for which the
        associated values of the residual ``r_i^(kappa)`` are largest in
        absolute value." Every test vector is corrected - the paper never
        restricts this to a single vector anywhere - each at the 20% of
        F-points with the *largest absolute value of that same vector's own*
        residual ``r^(kappa) = A v^(kappa)`` (eq. 7); not a residual combined
        across vectors, which would make the selection for one vector
        depend on how large another, unrelated vector's residual happens to
        be at the same points - the paper's own text is ambiguous between a
        combined-across-vectors and a per-vector reading, so this reads it
        as per-vector, since that is the only interpretation that does not
        implicitly assume every test vector's residual sits on a comparable
        scale to every other's.

        Args:
            A (torch.Tensor): Fine-grid matrix, shape ``(n, n)``.
            test_vectors (torch.Tensor): Test vectors, shape ``(n, k)``.
            fine_points (torch.Tensor): Long tensor of fine-point indices.

        Returns:
            torch.Tensor: Test vectors to fit, shape ``(n, k)``.
        """
        if not self._use_lsr or fine_points.numel() == 0:
            return test_vectors
        top_count = max(
            min(math.ceil(_LSR_TARGET_FRACTION * fine_points.numel()), fine_points.numel()), 1
        )
        residual = A @ test_vectors
        residual_magnitude = residual[fine_points].abs()
        top_local = torch.topk(residual_magnitude, top_count, dim=0).indices
        target_rows = fine_points[top_local]
        diagonal = torch.diagonal(A)
        diagonal_at_targets = diagonal[target_rows]
        diagonal_safe = torch.where(
            diagonal_at_targets.abs() > ZERO_PIVOT_TOL,
            diagonal_at_targets,
            torch.ones_like(diagonal_at_targets),
        )
        residual_at_targets = torch.gather(residual, 0, target_rows)
        values_at_targets = (
            torch.gather(test_vectors, 0, target_rows) - residual_at_targets / diagonal_safe
        )
        corrected = test_vectors.clone()
        corrected.scatter_(0, target_rows, values_at_targets)
        return corrected

    @staticmethod
    def _strongest_candidate(candidates: torch.Tensor, strengths: torch.Tensor) -> torch.Tensor:
        """Fallback interpolatory set: the single algebraically closest candidate.

        Args:
            candidates (torch.Tensor): Long tensor of candidate ``C``-indices.
            strengths (torch.Tensor): Algebraic distances ``r_ij`` from the
                target row ``i`` to every node, shape ``(n,)``; larger is
                stronger ([AD11] eq. 4.3).

        Returns:
            torch.Tensor: Long tensor of shape ``(1,)``.
        """
        return candidates[torch.argmax(strengths[candidates])].reshape(1)

    def _prolongation(
        self,
        A: torch.Tensor,
        test_vectors: torch.Tensor,
        coarse_mask: torch.Tensor,
        distance: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """LS/LSR-fitted prolongation matrix ``P`` (identity on ``C``, fitted rows on ``F``).

        Args:
            A (torch.Tensor): Fine-grid matrix, shape ``(n, n)``.
            test_vectors (torch.Tensor): Test vectors, shape ``(n, k)``.
            coarse_mask (torch.Tensor): Boolean coarse mask, shape ``(n,)``.
            distance (torch.Tensor): Algebraic-distance matrix ``r``, shape
                ``(n, n)``, used by the empty-interpolatory-set fallback.
            weights (torch.Tensor): Per-test-vector LS/LSR fit weights
                ``omega_kappa``, shape ``(k,)``, from ``test_vector_weights`` with the
                composite interpolation ``C`` (``T = C^T C``; see ``_mge.py``'s module
                docstring for that generalization's unresolved TODO status).

        Returns:
            torch.Tensor: Prolongation matrix, shape ``(n, n_c)``.
        """
        n = A.shape[0]
        device = A.device
        coarse_points = torch.nonzero(coarse_mask).flatten()
        fine_points = torch.nonzero(~coarse_mask).flatten()
        n_coarse = coarse_points.numel()
        coarse_index = torch.full((n,), -1, dtype=torch.long, device=device)
        coarse_index[coarse_points] = torch.arange(n_coarse, device=device)

        fit_vectors = self._fit_vectors(A, test_vectors, fine_points)
        neighborhood = self._neighborhood_of(A, self._depth + 2)
        n_fine = fine_points.numel()

        # Each fine row's coarse-neighbor candidates as one padded `(n_fine, width)` block
        # (`padded_candidate_sets`): the growth loop runs a fixed `range(caliber)` steps, so
        # every row advances in lockstep. `torch.nonzero` returns the pairs row-major, as
        # the packing expects.
        coarse_neighborhood = neighborhood[fine_points] & coarse_mask
        local_row, cand_col = torch.nonzero(coarse_neighborhood, as_tuple=True)
        padded_candidates, candidate_mask = padded_candidate_sets(
            local_row, cand_col, n_fine, coarse_points
        )

        # Running the batched growth loop CPU-resident removes the
        # `.item()`-sync cost that originally motivated host residency here
        # (CPU `.item()` needs no device round trip), paying one one-time
        # transfer of the row-loop's working tensors up front. `A` itself is
        # NOT among those transfers: `select_interpolatory_set`'s `matrix`
        # argument (unused by the batched path at all) only ever existed for
        # call-signature parity with every other per-row AMG kernel and is
        # never read by the actual computation (see its docstring), so
        # shipping the whole dense `(n, n)` `A` to host would be a
        # pure-waste PCIe transfer, dwarfing everything this saves.
        fit_vectors_cpu = fit_vectors.cpu()
        weights_cpu = weights.cpu()
        distance_cpu = distance.cpu()
        coarse_index_cpu = coarse_index.cpu()
        coarse_points_cpu = coarse_points.cpu()
        fine_points_cpu = fine_points.cpu()
        padded_candidates_cpu = padded_candidates.cpu()
        candidate_mask_cpu = candidate_mask.cpu()

        prolongation = torch.zeros(n, n_coarse, dtype=A.dtype)
        prolongation[coarse_points_cpu, torch.arange(n_coarse)] = 1.0

        if n_fine == 0:
            return prolongation.to(device)

        chosen, chosen_mask = batched_select_interpolatory_set(
            padded_candidates_cpu,
            candidate_mask_cpu,
            fit_vectors_cpu,
            fine_points_cpu,
            weights_cpu,
            self._caliber,
            gamma=self._gamma,
        )
        rows = batched_ls_interpolation_rows(
            fit_vectors_cpu, fine_points_cpu, chosen, chosen_mask, weights_cpu
        )

        # Empty-interpolatory-set fallback (rows whose growth loop rejected
        # every candidate but still had candidates available): the single
        # strongest-connected candidate, matching `_strongest_candidate`'s
        # masked-argmax restriction. The argmax over each row's own padded
        # candidate strengths vectorizes cleanly (dense rows need no CSR
        # unpacking); re-solving that single-candidate LS row is left as a
        # small Python loop restricted to only the affected (expected rare)
        # rows, mirroring `ls_interpolation_row`'s own single-row call
        # pattern rather than reimplementing a one-candidate special case of
        # the batched solver.
        empty_mask = (chosen_mask.sum(dim=-1) == 0) & candidate_mask_cpu.any(dim=-1)
        if bool(empty_mask.any()):
            affected_local = torch.nonzero(empty_mask).flatten()
            affected_targets = fine_points_cpu[affected_local]
            strengths = distance_cpu[affected_targets]
            cand = padded_candidates_cpu[affected_local]
            mask = candidate_mask_cpu[affected_local]
            cand_strengths = torch.gather(strengths, 1, cand)
            cand_strengths = torch.where(
                mask, cand_strengths, torch.full_like(cand_strengths, float("-inf"))
            )
            best_slot = cand_strengths.argmax(dim=-1)
            best_candidate = cand.gather(1, best_slot.unsqueeze(-1)).squeeze(-1)
            chosen[affected_local, 0] = best_candidate
            chosen_mask[affected_local, 0] = True
            for local_idx, target_idx, candidate_idx in zip(
                affected_local.tolist(), affected_targets.tolist(), best_candidate.tolist()
            ):
                interp_set = torch.tensor([candidate_idx], dtype=torch.long)
                rows[local_idx, 0] = ls_interpolation_row(
                    fit_vectors_cpu, target_idx, interp_set, weights_cpu
                )[0]

        # Scatter the batched (chosen, rows) result into the final
        # prolongation with one flatten-through-mask index assignment,
        # replacing the old per-row `prolongation[i, ...] = row` loop.
        flat_local_rows, flat_slots = torch.nonzero(chosen_mask, as_tuple=True)
        fine_rows_flat = fine_points_cpu[flat_local_rows]
        coarse_cols_flat = coarse_index_cpu[chosen[flat_local_rows, flat_slots]]
        values_flat = rows[flat_local_rows, flat_slots]
        prolongation[fine_rows_flat, coarse_cols_flat] = values_flat
        return prolongation.to(device)


class BootstrapAMGPreconditioner(AMGPreconditioner):
    """Bootstrap AMG preconditioner (BAMG), [BAMG11]/[STATUS14].

    This codebase's dense-recommended Bootstrap AMG - see ``BAMGCoarsening``
    above for why its sparse sibling (``torchalg.sparse.preconditioners.amg
    .bootstrap.BootstrapAMGPreconditioner``) is kept for correctness/parity
    but ``BootCMatchPreconditioner`` (``torchalg...amg.bootcmatch``) is the
    one to prefer for sparse/large-scale use.

    Runs ``BootstrapSetup.run`` in ``setup()``, then applies one
    V(1,1)-cycle with symmetric Gauss-Seidel smoothing by default and a
    pseudo-inverse coarse solve - a fixed symmetric linear operator, so plain
    PCG is valid (same reasoning as ``AdaptiveSAPreconditioner``). Setup cost
    is several multiples of a classical-AMG setup, so it pays off
    when one matrix is reused across many solves (call ``setup()`` once,
    then ``apply()`` many times). Compatible-relaxation
    coarsening keeps symmetric Gauss-Seidel unconditionally: CR's relaxation
    *is* the coarsening criterion ([AD11] Sec. 3.2, eq. 3.3-3.4, confirmed -
    the F-relaxation convergence-rate test), not a smoothing style, so
    swapping it would change
    which nodes are marked coarse rather than merely change speed;
    ``smoother`` affects only the solve-time cycle, exactly like
    ``AdaptiveSAPreconditioner``.

    Cost:
        Setup, ``BootstrapSetup.run`` (see its cost):
            the run's totals ``W_run``, ``D_run``, ``L_run``, ``S_run``, ``Q_run`` plus the
            solve-time cycle's preparation over its ``N`` levels: ``W = W_run + 24 c^3`` at
            most, ``D = D_run + 3N + O(c)``, ``L = L_run + 8N + O(N)``, ``S = S_run + 2N + 1``
            and ``Q = Q_run + O(V c^2)`` (the coarse inverse). The host-sequential compatible
            relaxation makes it the largest term of the method's total cost.

            Breakdown: the run is ``n_bootstrap_cycles + 1`` hierarchy builds of
            ``BAMGCoarsening.build_transfer`` per level, ``eta`` dense Gauss-Seidel iterations
            of the ``k_r`` test vectors per level per build (work ``eta (6n_l^2 + 2n_l) k_r``,
            depth ``eta (2n_l + O(log n_l))``) and ``n_bootstrap_cycles`` improvement passes of
            GS V(1,1) cycles on the sub-hierarchies. The preparation is a Gauss-Seidel
            ``prepare`` per level (no flops, depth 3, 8 launches, 2 host syncs) and the coarse
            inverse (``~ c^3`` SPD or ``~ 24c^3`` ``pinv``).

            Complexity: ``O((n_bootstrap_cycles + 1) (d n^3 + s nu n^2 + c n^2))`` time,
            ``O(C_op n^2)`` memory with ``C_op = sum_l n_l^2 / n_0^2``.

            Roofline: ``sum W / sum Q``; the relaxation of the test vectors and the cycles
            are about 0.25 flops per byte (memory-bound), the neighborhood and Galerkin
            GEMMs are compute-bound at large ``n``, the independent sets integer-bound.

            Work-depth: the host-sequential compatible relaxation and the Gauss-Seidel
            recurrences make setup a sequential chain.
        Apply:
            one dense V(``n_pre``, ``n_post``) cycle with symmetric Gauss-Seidel, ``nu = n_pre +
            n_post``, the pseudo-inverse coarse product, ``V = 8`` bytes, ``1 WU = 2 n_0^2`` flops
            (one fine GEMV); each step is ``GaussSeidelSmoother``'s Apply (executed
            ``6 n_l^2 + 2 n_l`` flops, ``4 n_l^2 + 2 n_l`` on the stored triangle halves, depth
            ``2 (n_l + ceil(log2 n_l) + 2)``, 6 launches): ``W = sum_l [6 nu n_l^2 + 4
            n_l n_{l+1} + 2 nu n_l] + 2 c^2``, about ``3 nu C_op`` WU, ``Q = V (sum_l [3 nu n_l^2 +
            2 n_l n_{l+1} + O(nu n_l)] + c^2 + 2c)``, ``D = sum_l [2 nu (n_l + ceil(log2 n_l) + 2) +
            3 (ceil(log2 n_l) + 4)] + ceil(log2 c) + 1`` approximately, ``L = sum_l (6 nu + 2) + 1``
            and ``S = 0``. The sweeps' row recurrence makes the depth linear in ``n_l``, unlike a
            Jacobi cycle's logarithmic depth.

            Complexity: ``O(nu C_op n^2)`` time, ``O(C_g n)`` workspace.

            Roofline: ``W/Q`` is about 0.25 flops per byte (dense GEMV intensity;
            memory-bound).

            Work-depth: ``W/D`` is about ``3 n_0`` (sequential substitution).

    Args:
        matrix (torch.Tensor): SPD system matrix A (n x n).
        k_r (int): Number of relaxation-derived test vectors.
        eta (int): Relaxation sweeps per test vector per level.
        n_bootstrap_cycles (int): Number of bootstrap-cycle passes, the ``m``
            of [STATUS14] Sec. 4's ``V^m`` setup. Default 1 (see References).
        nu (int): CR sweeps per stage.
        delta (float): CR stopping tolerance.
        theta_ad (float): Algebraic-distance strength threshold.
        caliber (int): Maximum interpolatory-set size.
        gamma (float): Caliber-growth penalization exponent.
        use_lsr (bool): Apply the LSR residual correction before fitting.
        k_e (int): Number of MGE eigenvector approximations per bootstrap
            cycle (``_mge.py``, [STATUS14] Sec. 4); ``0`` disables MGE (the
            historical behavior - [STATUS14] frames MGE as an optional
            enhancement over an already-valid baseline, not a requirement).
        max_levels (int): Maximum number of levels.
        max_coarse (int): Stop coarsening at this many coarse nodes.
        seed (int): Seed of the random test-vector source.
        draw (Callable[[int], torch.Tensor] | None): Explicit uniform
            ``[0, 1)`` source overriding ``seed``.
        seed_vectors (torch.Tensor | None): Known near-null vectors, shape
            ``(n, k_seed)``, seeded alongside the ``k_r`` random draws
            ([STATUS14] Table 3); ``None`` for no seeding.
        smoother (MultigridSmoother | None): Explicit solve-time smoother.
            ``None`` selects symmetric Gauss-Seidel, the [STATUS14] Table 6
            V(1,1) solve cycle.
        n_pre (int): Solve-time pre-smoothing sweeps.
        n_post (int): Solve-time post-smoothing sweeps.

    Note (DIP):
        Preset/factory leaf class, same pattern as ``AdaptiveSAPreconditioner``.

    References:
        - [STATUS14] Brandt, Brannick, Kahl, Livshits (2015), Numer. Math. Theor.
          Meth. Appl. 8(1), 112-135, arXiv:1406.1819: Sec. 4 (the ``V^m`` bootstrap
          setup) and Table 6 (Gauss-Seidel V(1,1) solve cycle), the defaults here.
          Deviation: the tables run ``m = 2`` setup cycles; the default is
          ``m = 1``, which with the Gauss-Seidel solve cycle measured fewer PCG
          iterations and less setup time than ``m = 2`` on lap2d and box3d.
        - [AD11] Brandt, Brannick, Kahl, Livshits (2011), arXiv:1106.5990: the
          compatible-relaxation coarsening and least-squares interpolation.
        - [BAMG11] Brandt, Brannick, Kahl, Livshits (2011), SIAM J. Sci. Comput.
          33(2), 612-632: the bootstrap framework.
    """

    def __init__(
        self,
        k_r: int = 8,
        eta: int = 4,
        n_bootstrap_cycles: int = 1,
        nu: int = 5,
        delta: float = 0.7,
        theta_ad: float = 0.5,
        caliber: int = 4,
        gamma: float = 1.5,
        use_lsr: bool = True,
        k_e: int = 0,
        max_levels: int = 10,
        max_coarse: int = 10,
        seed: int = 0,
        draw: Callable[[int], torch.Tensor] | None = None,
        seed_vectors: torch.Tensor | None = None,
        test_vector_draw: Callable[[int], torch.Tensor] | None = None,
        smoother: MultigridSmoother | None = None,
        n_pre: int = 1,
        n_post: int = 1,
    ) -> None:
        """Store setup hyperparameters; ``setup()`` runs the Bootstrap AMG algorithm.

        Args:
            k_r (int): Number of relaxation-derived test vectors.
            eta (int): Relaxation sweeps per test vector per level.
            n_bootstrap_cycles (int): Number of bootstrap-cycle passes.
            nu (int): CR sweeps per stage.
            delta (float): CR stopping tolerance.
            theta_ad (float): Algebraic-distance strength threshold.
            caliber (int): Maximum interpolatory-set size.
            gamma (float): Caliber-growth penalization exponent.
            use_lsr (bool): Apply the LSR residual correction before fitting.
            k_e (int): Number of MGE eigenvector approximations per
                bootstrap cycle; ``0`` disables MGE.
            max_levels (int): Maximum number of levels.
            max_coarse (int): Stop coarsening at this many coarse nodes.
            seed (int): Seed of the random test-vector source.
            draw (Callable[[int], torch.Tensor] | None): Explicit uniform
                ``[0, 1)`` source overriding ``seed``.
            seed_vectors (torch.Tensor | None): Known near-null vectors,
                seeded alongside the ``k_r`` random draws; ``None`` for no
                seeding.
            test_vector_draw (Callable[[int], torch.Tensor] | None):
                Random-vector source for the initial ``k_r`` test vectors
                specifically, distinct from ``draw``/``seed`` (which also
                seed compatible relaxation's own internal probe - see
                ``BootstrapSetup.run``'s docstring for why the two must not
                be conflated); ``None`` reuses ``draw``/``seed`` for this
                too, the historical behavior.
            smoother (MultigridSmoother | None): Explicit solve-time
                smoother, or ``None`` for symmetric Gauss-Seidel.
            n_pre (int): Solve-time pre-smoothing sweeps.
            n_post (int): Solve-time post-smoothing sweeps.
        """

        def new_bootstrap_setup() -> BootstrapSetup:
            # Fresh per ``setup()``: the memo holds the run's matrices alive.
            neighborhoods = NeighborhoodMemo()
            return BootstrapSetup(
                coarsening_factory=lambda vectors, relaxation, draw: BAMGCoarsening(
                    vectors,
                    relaxation,
                    nu=nu,
                    delta=delta,
                    theta_ad=theta_ad,
                    caliber=caliber,
                    gamma=gamma,
                    use_lsr=use_lsr,
                    draw=draw,
                    neighborhood_of=neighborhoods,
                ),
                transfer_operator_factory=DenseTransferOperator,
                relaxation=GaussSeidelSmoother(),
                setup_cycle=GS_SETUP_CYCLE,
                eta=eta,
                k_r=k_r,
                k_e=k_e,
                eigensolver=multigrid_eigensolver if k_e > 0 else None,
                n_bootstrap_cycles=n_bootstrap_cycles,
                max_levels=max_levels,
                max_coarse=max_coarse,
            )

        self._new_bootstrap_setup = new_bootstrap_setup
        self._run_draw = draw if draw is not None else seeded_draw(seed)
        self._seed_vectors = seed_vectors
        self._test_vector_draw = test_vector_draw
        self._result: BootstrapAMGResult | None = None
        super().__init__(
            coarsening=PrebuiltCoarsening("bootstrap AMG"),
            cycle=prebuilt_cycle(
                smoother if smoother is not None else GaussSeidelSmoother(),
                n_pre=n_pre,
                n_post=n_post,
            ),
            linear=True,
        )

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Run the Bootstrap AMG setup algorithm and build the resulting hierarchy.

        Args:
            matrix (torch.Tensor): SPD system matrix A (n x n).
            context (PreconditionerContext | None): Ignored.

        Returns:
            Self: This preconditioner, now ready for ``apply()``.

        Raises:
            NothingToCoarsenError: If ``matrix`` is already within ``max_coarse`` rows.
            ValueError: If coarsening a larger matrix still produced a single level.
        """
        bootstrap = self._new_bootstrap_setup()
        require_coarsening(matrix.shape[0], bootstrap.max_coarse)
        result = bootstrap.run(
            matrix,
            self._run_draw,
            seed_vectors=self._seed_vectors,
            test_vector_draw=self._test_vector_draw,
        )
        if len(result.matrices) < 2:
            raise ValueError("bootstrap AMG setup produced a single level; lower max_coarse")
        self._commit(self._hierarchy_of(result, matrix))
        self._result = result
        return self

    @property
    def result(self) -> BootstrapAMGResult:
        """The realized Bootstrap AMG hierarchy.

        Returns:
            BootstrapAMGResult: Levels, prolongations, and relaxation-derived
                test vectors from the setup that last ran.
        """
        if self._result is None:
            raise PreconditionerNotReadyError(
                f"{type(self).__name__}.setup() must be called before the result is available."
            )
        return self._result

    def __str__(self) -> str:
        """Human-readable structural summary.

        Overrides ``AMGPreconditioner.__str__`` — see
        ``AdaptiveSAPreconditioner.__str__``'s docstring for why (same
        prebuilt-coarsening-placeholder reasoning applies here).

        Returns:
            str: e.g. ``"BAMG(n_levels=3, k_r=8, coarse_dim=5)"``.
        """
        if self._result is None:
            return "BAMG(not set up)"
        return (
            f"BAMG(n_levels={len(self._result.matrices)}, "
            f"k_r={self._result.candidates.shape[1]}, "
            f"coarse_dim={int(self._result.matrices[-1].shape[0])})"
        )

    @staticmethod
    def _hierarchy_of(result: BootstrapAMGResult, matrix: torch.Tensor) -> MultigridHierarchy:
        """Prebuilt levels of ``result`` moved to the device/dtype of ``matrix``.

        Args:
            result (BootstrapAMGResult): Realized setup hierarchy.
            matrix (torch.Tensor): System matrix being bound.

        Returns:
            MultigridHierarchy: The Bootstrap AMG hierarchy.
        """
        moved = BootstrapAMGResult(
            matrices=tuple(m.to(matrix) for m in result.matrices),
            prolongations=tuple(p.to(matrix) for p in result.prolongations),
            candidates=result.candidates,
            transfer_operator_factory=result.transfer_operator_factory,
            stop=result.stop,
        )
        return moved.hierarchy
