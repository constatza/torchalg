# Preconditioners

`torchalg.preconditioners` defines the preconditioner abstraction,
predictor ports, and concrete torch-native preconditioner implementations.

`base.py` and `ports.py` are interface layers. Solver orchestration should
depend on those abstractions; `factories.py` is the composition root that may
instantiate concrete implementations such as `JacobiPreconditioner`. `Identity` is
defined in `base.py` (the null object a solver defaults to) and re-exported by
`implementations`, so the solver needs no concrete import. `Identity` exports itself to the
native PCG loop (`native_pcg_preconditioner()`, exact type only).

Every public dense preconditioner, smoother and coarsening documents its cost, per phase,
in a `Cost:` docstring section; the convention and the analysis method are in
`docs/implementations/cost-model.md`, and the formulas are generated into
`docs/implementations/cost-preconditioners.md` and `cost-kernels.md`.

Where a preconditioner's apply runs is fixed by its place in the operation hierarchy
(`torchalg/README.md`, "Native and torch paths"), not chosen per preconditioner. On the native
contract (float64 CPU CSR) the IC(0), ILU(0) and incomplete-Cholesky substitutions, every AMG
cycle (hand-built `AMGPreconditioner` and POD-2G included) and BootCMatch's composite are
native, and so are identity and Jacobi inside the native PCG loops. The FCG loop is torch,
designated, and its preconditioner applies still call those native leaves. A callable or neural
preconditioner is a torch leaf: it runs in the FCG loop and a native PCG loop refuses it.
Off the contract (dense matrices, float32, another device) every apply is torch. Identity and
Jacobi are torch only as standalone leaves: they are embarrassingly parallel, so the
native/torch rule gives them no native path of their own.

Implementation modules keep validation local to their own scheduling or
factorization rules. `ScheduledPreconditioner` rejects negative `start_iter`
and negative bounded windows, and `NeuralPreconditioner` binds extra tensors
against the same public `extra_input_names` contract used by solver factories.

`NeuralPreconditioner` is constructed from an already-loaded
`ExtraInputPredictorPort` and knows nothing about checkpoints or frameworks;
loading (`PredictorAdapter`) is the caller's job. Ownership follows from that:
the caller releases the predictor, and the preconditioner never calls
`cleanup()`, so a predictor can be shared by several preconditioners.

`PODCoarseningStrategy(basis)` takes a `CoarseBasis` (`torchalg.utils.spans`, validated
once at construction), so an instance has no unfitted state: fitting is the pure function
`fit_pod`, and `rank` is the basis column count. The basis is a
registered buffer, so a checkpointed strategy is rebuilt with
`PODCoarseningStrategy(CoarseBasis(torch.zeros(n_dofs, rank)))` plus `load_state_dict`,
without recomputing the SVD. One class serves dense and sparse-CSR matrices:
the basis, the coarse matrix `Phi^T (A Phi)` and the transfer are dense
whatever the layout of `A`, so there is no sparse POD sibling.
`pod2g_preconditioner(basis, *, smoother, n_pre, n_post)` takes a fitted `CoarseBasis` and
is always two-level; it does not fit. Its default smoother, weighted Jacobi with damping
`1 / rho(D^-1 A)`, prepares the dense or the sparse-CSR `JacobiSmoother` by the layout of
`A`, so the preset sets up on either layout; a `smoother` passed in must itself prepare the
layout of `A`. `coarse_only_pod_preconditioner(basis)` is the same cycle
with `n_pre = n_post = 0`: `apply` is the Galerkin projection `Phi (Phi^T A Phi)^-1 Phi^T r`, the
coarse correction a multiplicative composite runs between two smoothing cycles. It takes no
smoother: the sweeps never run, so the cycle binds the level matrix with a zero damped diagonal
inverse (`PreparedJacobi`, the form the native compiler takes; dense and CSR alike, no
spectral estimate). A zero-step pre-smooth from the zero guess is the zero vector on the torch
`PreparedJacobi.smooth_from_zero` and on the native Jacobi smoother alike, so a float64 CPU CSR
matrix compiles to a `NativeCycle` and any other layout runs the torch cycle with the same result.
`smoothed_pod_preconditioner(relaxation, basis)` builds `B_TL`, the two-level method whose
smoother is a whole preconditioner `M`: the symmetrized `MultiplicativeComposite` of `M` and the
coarse-only correction `C`, visited `M, C, M` (error propagator
`(I - M A)(I - C A)(I - M A)`). A symmetric `M` gives a symmetric `B_TL`; it is positive
definite when `||I - M A||_A < 1`. `setup(A)` sets `M` up too. On float64 CPU CSR both
components compile and one extension call applies `B_TL`; an `M` with no native form refuses
(`NativeLoopUnavailable`) rather than run a torch loop.

`pod.local_prolongator` is the sparse CSR learned local prolongator: smoothed aggregation whose
per-aggregate tentative columns are the normalised constant plus the leading left singular vectors
of a *fitted* span restricted to the aggregate (projected off the constant, at most four, those above
a `Floor`), at every level, then one weighted-Jacobi smoothing and the Galerkin product; the next
level's candidates are `Q^T B`. That per-aggregate construction is Chow's aggregation multilevel
method on smooth error vectors (SIAM J. Sci. Comput. 27(5), 2006) and the localisation of adaptive
SA (Brezina et al. 2004, 2005), which compute their vectors on the matrix being solved; here the
vectors are fitted once on the construction members of a matrix family and reused on the others.
A fit is the closed union `LocalProlongatorFit = PerMatrixFit | FrozenFit`, and the variant decides
what a held-out matrix still pays. `PerMatrixFit` holds the span: every matrix is aggregated and
gets its own local SVDs. `FrozenFit` holds no span but, per level, the aggregates and the tentative
prolongator `P0` (`FrozenLevel`) of one reference matrix and why that coarsening stopped; the
stored levels are the depth (`FrozenFit.depth`, a `LevelCount` derived from them). A setup only
smooths each stored `P0` with its level matrix and forms the Galerkin product, so every member has
the reference's level sizes and stop reason. A matrix of another size is a
`MatrixSizeMismatchError`; another sparsity pattern is accepted, because smoothing and the Galerkin
product are taken on the matrix at hand and only the quality of the aggregates depends on the
reference pattern. Trilinos
MueLu calls that online stage tentative-prolongator reuse (`reuse: type = tP`).
`fit_frozen_prolongator(operators, source, ritz_per_member, floor, theta, depth, seed=...)` is three
named steps: the span, `mean_member_matrix` (the entrywise mean of the construction matrices, each
divided by its mean diagonal first, so that a member's overall scale cannot decide the aggregates:
strength of connection compares entries with the diagonal, and equal mean diagonals weigh the
members equally there; signed off-diagonals of different members can still cancel in the mean;
a member without a positive mean diagonal is a `NonPositiveDiagonalError`;
members of another size or sparsity pattern are a `MemberPatternMismatchError` carrying the member
and a `PatternMismatch`, since their mean would be a matrix of no member's graph) and
`freeze_local_prolongator(fit, reference, depth)`, which coarsens the reference and drops the span.
Both fits materialise the pooled dense `n x m` span while they run (1.0 GB at `n = 10^6`,
`m = 128`, float64; about three times that at the peak of the pooling SVD): the local SVDs are of
the span orthonormalised over all members, which needs every member's vectors at once. A frozen fit
then keeps one entry per dof and level.
`fit_local_prolongator(operators, source, ritz_per_member, floor, theta, seed=...)` fits the
immutable `PerMatrixFit` in two stages per construction member: `source` draws a trial span
(`trial_span`), then the `ritz_per_member` lowest Ritz vectors of `M A` on it are kept
(`select_ritz` with `Preconditioned`); the members' vectors are pooled and orthonormalised
(`pooled_ritz_candidates`). `SnapshotSource` is the closed set `PlainCGErrors(steps,
snapshots_per_member)` (errors of plain CG on `A x = A z`, equal to the CG iterates on `A y = 0`
from `y_0 = z`; `cg_error_snapshots`, the matrix alone), `PreconditionedCGErrors(steps,
snapshots_per_member)` (the same under the member's `M`; `pcg_error_snapshots`) and
`DampedSubspace(width, sweeps, qr_every)` (a Gaussian block damped by `E <- E - M A E`;
`damped_subspace_iteration`). The Ritz reduction is a stage of the fit, not of a source, and the
seed has no default. `Floor` is the closed set `RelativeFloor(eta)` (keep a direction above
`eta` times the largest singular value of the level) or `NoFloor()` (drop only rounding noise).
`LocalProlongatorCoarsening(fit)` is a pure `CoarseningStrategy` and `BuildsHierarchy`: it keeps
no state between levels or matrices, so one instance serves any number of held-out CSR matrices of
the fit's size, matching the fit's variant exhaustively. `local_prolongator_amg(fit, depth)` wires a
`PerMatrixFit` into a V-cycle as `vcycle_amg` does; `frozen_prolongator_amg(fit)` does the same for a
`FrozenFit` and takes no depth, because the fit's levels were decided on its reference matrix
(`build_hierarchy` refuses any other depth than the count of the stored levels with a
`FrozenDepthMismatchError`).
The per-aggregate SVD is a batched problem of `m = 1 + (candidate columns)` columns, so no
randomized SVD is built while `m` stays in the tens. The coarse level is wider than SA's (more than
one column per aggregate), so operator complexity exceeds SA's at equal aggregation.

`pod.generators` holds the torch snapshot generators, each over a non-empty sequence of
`SmoothedOperator(matrix, preconditioner)` problems of one size and dtype (the preconditioner must
be set up; that it was set up on this matrix is the caller's contract). `damped_subspace_iteration`
runs `E <- E - M A E` on a seeded Gaussian `(n, width)` block per problem, a thin QR every
`qr_every` sweeps and at the end, pools the blocks and returns the SVD-route `TrialSpan` for a Ritz
selection. On the native contract (float64 CPU CSR) the damping runs in one extension call,
`native.damped_block` (`native/src/pcg/damped.rs`): the block CSR product and native apply of
`pcg_block` plus faer's thin QR on the same schedule; a preconditioner with no native form
refuses (`NativeLoopUnavailable`), and only operators off the contract (dense, non-CPU, float32)
run the torch loop, which is also the test oracle. The native path needs `width <= n`.
`pcg_error_snapshots` returns the rows `z - x_steps` of batched PCG solves of `A x = A z`
(default `LoopPolicy.AUTO`, no torch fallback) as `Snapshots`. Problem `i` is seeded `seed + i`.

The snapshots are the caller's: the benchmark recipes (CG errors, Jacobi probes,
converged solutions) live in `benchmarks/algorithms/snapshots.py`. Row scaling of a
given block stays with `Snapshots.scaled(row_scales)` and `pod.weighting`.

`span_selection.select_ritz(span_of(snapshots, route, cutoff), A, FixedRank(r), Euclidean())` is
the Ritz alternative to the POD fit. Its trial space is the leading directions of
span(S) with `sigma_i / sigma_1 > cutoff`, computed by one `TrialRoute`, never a mix.
`TrialRoute.SVD` takes them from the thin SVD with floor `max(N, n) eps`; the columns are
orthonormal. `TrialRoute.GRAM` takes them from the Gram eigenvectors, back-projected, with no
Cholesky-QR pass (`select_ritz` absorbs the Gram matrix of the trial basis, so one would be
redundant), with floor `gram_min_sigma_ratio(snapshots) = sqrt(45 sqrt(K) eps)`, `K = max(N, n)`
(the same floor guards the POD Gram routes); below it the Gram eigenvalues are rounding
noise. The columns have full column rank but are not orthonormal (Gram deviation `eps / q`,
measured `1.8e-3` at the floor on the graded set). A cutoff below a route's floor, or at or
above 1, is refused. `RouteFloor()` takes the floor.
It solves `H y = mu G y` with the pencil of the metric, `G = R^T R`: `eigh(R^-T H R^-1)` gives
`V`, and the `rank` eigenvectors of smallest Ritz value map back, `Z = Q R^-1 V_c`
(`Z^T G Z = I`, `Z^T H Z` diagonal); `rank` above the trial dimension, or a `G` that is not
positive definite on the span, is refused. For `Euclidean`, `H = Q^T A Q` and `G = Q^T Q`, so
`Z` is orthonormal. POD keeps the directions of largest snapshot energy; Ritz keeps the
snapshot-space approximations of the lowest modes of `A` (of `D^-1 A` or `M A` under the other
metrics). When the snapshots resolve the whole space it returns the exact smallest
eigenvectors. Either basis
feeds `PODCoarseningStrategy` or `deflation.Deflation`.

The metric is a closed sum `RitzMetric = Euclidean | Diagonal(d) | Preconditioned(M)`; only the
pencil changes. `Diagonal(d)` (`d` finite and positive, checked at construction) poses
`Q^T A Q y = mu Q^T D Q y`, the low modes of `D^-1 A`: with `D = diag(A) / omega` these are
the modes the damped-Jacobi smoother leaves to the coarse space, which Euclidean Ritz ignores.
The two-grid identity of Falgout and Vassilevski makes them optimal when
`omega lambda_max(diag(A)^-1 A) <= 1` (`omega = 2/3` on a Laplacian; at `omega = 1` the
checkerboard mode belongs in the optimal space too). `Preconditioned(M)` (`M` set up and
fixed linear, checked at construction) poses `(AQ)^T M (AQ) y = mu Q^T A Q y`, the low modes of
`M A`, with one block apply of `M` on `A Q`. That is an approximation: the identity makes the
low modes of `M_bar A`, `M_bar = 2M - M A M` for a symmetric `M`, optimal; both share
eigenvectors with `mu_bar = 1 - (1 - mu)^2`, so the `r` lowest agree when
`mu_r <= 2 - mu_max` (every `mu <= 1` suffices); convergence `||I - M A||_A < 1` alone gives
only `0 < mu < 2` and does not. `M.apply` must return the span's dtype and device.
`select_ritz` checks the symmetry of `M` on `W = A Q` entry by entry, against
`16 eps (||w_i|| ||M w_j|| + ||w_j|| ||M w_i||)`, and refuses an asymmetric `M`.

`fit_pod(snapshots, rank, method)` takes `method` explicitly, either `BasisRoute` (the unweighted
fit: `SVD`, `GRAM` or `GRAM_UNORTHOGONALIZED`) or a `WeightedInnerProduct`, never a mix. The Gram
routes eigendecompose the smaller Gram matrix (`S S^T` when `n_samples <= n_dofs`, else `S^T S`)
and project back through `S`: about 2 times fewer flops and 3 times shallower than the thin SVD,
which computes all `min(n_samples, n_dofs)` triplets. `GRAM` then applies one Cholesky-QR pass
(orthonormal to about `eps`); `GRAM_UNORTHOGONALIZED` skips it and is the cheapest. Squared
conditioning limits both: they raise `ValueError` unless `gram_min_sigma_ratio(snapshots)**2`
(`45 sqrt(K) eps`) clears the smallest selected `sigma_r^2 / sigma_1^2`, and they are always
refused where `eps < 1e-10` (float32). All routes span the same subspace and select the same mode
count. The weighted fit already works in the snapshot subspace and has no route.
`PODCoarseningStrategy.build_transfer` forms `Phi^T (A Phi)` as a full
GEMM (`2 nnz r + 2 n r^2` flops); the symmetric half saves 23% of the flops
but measured slower (15 launches against 2), so it needs a triangular-output
GEMM kernel first.

`Snapshots.scaled(row_scales)` (shape `(n_samples,)`) multiplies each snapshot row by its scale
before `fit_pod`; the result is validated again (zero or NaN scales raise).
Because row scaling only touches the sample axis, `snapshots'^T snapshots' =
sum_k row_scales_k^2 e_k e_k^T` - a weighted covariance - without ever
changing the SVD's (Euclidean) inner product or requiring a
back-transform of the returned basis. `pod.weighting` computes that vector
for three schemes: `power_norm_scales` (row scale `||e_k||^(-beta)`, `beta=0`
raw / `beta=1` fully normalized / in between interpolates; `norm=L2Norm()` or
`EnergyNorm(WeightedInnerProduct(matrix))`), `smoother_persistence_scales` (row scale by how much of a snapshot's
norm survives `steps` weighted-Jacobi sweeps - directions the smoother
already handles well contribute little), and the `apply_jacobi_damping`
helper both build on top of (also usable directly by snapshot-generation
code that wants "algebraically smooth" probe vectors, reusing
`JacobiSmoother` rather than a second Jacobi-map implementation). Unscaled `Snapshots`
are the unweighted fit.

`amg.hierarchy.build_hierarchy(matrix, coarsening, depth)` is the pure
function `AMGPreconditioner` uses to build its levels, so setup code can build
trial hierarchies without instantiating a preconditioner.
A strategy implementing `multigrid.BuildsHierarchy` builds the whole hierarchy itself:
`AggregationCoarsening` (both trees) does, because each level aggregates against
near-null-space candidates `B` (`utils.tentative.NearNullSpace`) that the finer level
produced. The fine level starts from `candidates` (default PyAMG's `kron(1, I_d)`, the
constant for a scalar matrix) with `dofs_per_node` node-major rows, and relaxes them with
`improve_candidates` (default 4) symmetric Gauss-Seidel sweeps on `A x = 0`, PyAMG's
`improve_candidates` default; on a diagonally scaled Laplacian `D A D` this cuts PCG from
90 to 14 iterations at n = 5 041 and leaves Poisson-type counts unchanged. One scalar
candidate keeps the fused native strength-and-aggregation path on every level; its
tentative columns follow `tentative` (`utils.tentative.ScalarTentative`). The default
`NORMALIZED` is PyAMG's `fit_candidates`, unit-norm columns `b_agg / |b_agg|` with the
column norms as the coarse candidate, so every level's `A_l` and `P_l` agree with
`pyamg.smoothed_aggregation_solver` within the rounding bound when both start the
spectral-radius Arnoldi alike. `INDICATOR` keeps `b` restricted to each aggregate (0/1
for the constant) with the constant as the coarse candidate: a diagonal rescaling of the
same hierarchy, equal in exact arithmetic except through the Arnoldi estimate of
`rho(D^-1 A)`. Measured on the sparse tree (theta 0, Gauss-Seidel V(1,1) PCG to 1e-8,
4 threads, coarsest level at most 500 rows) the two take the same iterations and the
same time within noise:

| case | levels | its | setup normalized / indicator (s) | solve (s) |
|---|---|---|---|---|
| lap2d n = 10 000 | 3 | 7 | 0.0095 / 0.0103 | 0.0044 / 0.0043 |
| lap2d n = 40 000 | 4 | 7 | 0.0297 / 0.0275 | 0.0152 / 0.0150 |
| lap2d n = 99 856 | 4 | 8 | 0.0640 / 0.0614 | 0.0418 / 0.0423 |
| box3d n = 27 000 | 3 | 5 | 0.0349 / 0.0329 | 0.0116 / 0.0116 |
| box3d n = 64 000 | 3 | 5 | 0.0849 / 0.0870 | 0.0303 / 0.0303 |
| box3d n = 97 336 | 3 | 5 | 0.1379 / 0.1383 | 0.0535 / 0.0523 |

Several candidates (rigid-body modes for elasticity) or dofs per node go through node strength
and `fit_candidates`, and the coarse level inherits `R` with `k` dofs per node.
`vcycle_amg`/`wcycle_amg` pass `candidates`, `dofs_per_node` and `improve_candidates`
through. `build_transfer` builds one level as a fine level; `TargetDimensionCoarsening`
keeps the constant without improvement.
The generic AMG engine has no POD dependency or concrete coarsening type
checks. POD imports the exact AMG engine/cycle modules it composes, and owns
its preset-specific display string. Shared device-resident graph traversal
lives in `amg/_graph.py`; compatible relaxation and algebraic distance depend
on that neutral kernel rather than on each other.
`apply_jacobi_damping[_trajectory]` live in `amg/_test_vectors.py` (`pod`
depends on `amg`, never the reverse) and are re-exported by `pod.weighting`.

`AdaptiveSAPreconditioner` (`amg/adaptive.py`) is a step-by-step dense-torch
port of PyAMG 5.3.0's `adaptive_sa_solver` (`initial_setup_stage` =
Algorithm 3 and `general_setup_stage` = Algorithm 4 of Brezina et al. 2005).
Every kernel is a port of the PyAMG routine it calls and is tested against
it on identical inputs (`tests/.../test_adaptive_sa_port.py`): `utils/tentative.py`
(`fit_candidates`: modified Gram-Schmidt per aggregate with PyAMG's
`tol=1e-10` drop rule, always `m` columns per aggregate; its output sizes come from
one packed host read per call, no `bincount` or `nonzero`), `_node_strength.py`
(symmetric strength on the node graph; coarse levels carry `k` dofs per node,
strength uses block Frobenius norms), `_prolongation.py` (Jacobi prolongator
smoothing with `omega / rho(D^-1 A)` and the bridging prolongator),
`utils.spectral` (restarted-Arnoldi estimate of `rho`, random start, ~1 %
tolerance), and `_relaxation.py` (symmetric Gauss-Seidel as triangular solves;
PyAMG's aSA `gauss_seidel` relaxes point by point on its BSR levels too, hence
identical). Candidate construction
applies the hierarchy with PyAMG's symmetric-GS V(1,1)-cycle and a
pseudo-inverse coarse solve (`multigrid.pseudo_inverse_coarse_solver`), so setup remains
faithful to PyAMG. The public preconditioner's solve-time V(1,1)-cycle also
defaults to symmetric Gauss-Seidel (`GaussSeidelSmoother`, PyAMG's
`prepostsmoother`): against weighted Jacobi at `1 / rho` and `(4/3) / rho` and
multicolour Gauss-Seidel it had the lowest setup plus solve time on lap2d n = 5k/20k/40k
and box3d n = 5k/27k (4 threads) and the fewest PCG iterations on the hard problems
(n = 5 041: Poisson 7, D·A·D 9, rotated anisotropy 38, jump 330 against Jacobi's
14/19/85/500). Its `smoother` argument injects another strategy without changing
setup; there is no `smoother_omega`. Other setup defaults follow
PyAMG (`theta=0`, `omega=4/3`, `candidate_iters=5`, `max_levels=10`); `max_coarse=10`
counts the rows of the finished coarsest matrix (aggregates times `num_candidates`), where
PyAMG's counts the aggregates, so PyAMG's stop is `CoarseSizeLimit(10 * num_candidates)`.
On a coarse level with no strong connection the setup ends the hierarchy
(`CoarseningStop.NO_STRONG_CONNECTION`), where PyAMG adds a zero prolongation onto a zero
one-row matrix: that level corrects nothing and would read as a hierarchy within `max_coarse`.
`trial_sweeps=TrialSweeps(pre, post)` (`torchalg.multigrid.sweeps`, positive counts, V(1, 1)
by default) sets the Gauss-Seidel sweeps of the trial cycles that develop every candidate
after the first, apart from the solve cycle's `n_pre`/`n_post`; PyAMG's `prepostsmoother`
sets both at once, so a comparison passes it the trial counts and swaps the solve smoothers
in afterwards. V(2, 2) trial cycles cost about twice the trial work and cut PCG iterations
on 64k plane-strain elasticity with four candidates from about 80 to about 50.
All random vectors (including the spectral-radius starts) come from one
injectable `draw` source, so a run can replay NumPy's stream and be compared
with PyAMG number for number. Not ported: `improvement_iters`,
`eliminate_local`, `epsilon`/`pdef` (only used by a branch PyAMG disables),
non-default setup smoothers/strength/aggregation/coarse solvers, complex and
nonsymmetric matrices, and the `work` counter. One documented difference:
`standard_aggregation`'s second pass depends on the stored column order of
the sparse coarse matrices in PyAMG (unsorted after sparse products); this
port uses ascending order, PyAMG's result on a sorted-index copy of the same
graph.

Every `Preconditioner` follows an explicit two-phase contract: `setup()`
builds whatever internal state `apply()` needs, and only then may `apply()`
be called (any number of times - e.g. once per solver iteration, or across
several right-hand sides against the same matrix). `apply()` raises
`PreconditionerNotReadyError` if called before `setup()`; the base class
wraps every concrete subclass's `apply` with this guard automatically
(`Preconditioner.__init_subclass__`), so no subclass implements the check
itself. `pcg()`/`flexible_cg()` (`factories.py`) only ever call `.apply()` -
the caller is responsible for calling `.setup()` first.

Readiness is derived from state, never stored: the abstract read-only property
`Preconditioner.is_ready` is what the guard reads, and each concrete class defines it
from the state its `setup()` builds. The dense `_operator` buffer family (IC0, ILU, ICholesky
derive from `LinearPreconditioner`, whose `setup` calls the `_compute_operator` hook) is
ready once `_operator` is not `None` (`register_buffer("_operator", None)` until `setup`);
sparse IC0, ILU and ICholesky share `PreparedTriangularMixin` (`sparse/preconditioners/_triangular.py`)
and are ready once `_prepared` holds a `Prepared` (the factor buffer, state-dict key
`_prepared.operator`, beside its substitution pair),
Jacobi once `inv_diag` is,
`AMGPreconditioner` once it holds a `PreparedHierarchy`, BootCMatch once its matrix buffer
is bound, and `ScheduledPreconditioner` once both wrapped preconditioners are ready.
`StaticSetupPreconditioner` is `True` from construction, so a `ScheduledPreconditioner`
whose components are all static (`Identity`, neural, callable) is ready before `setup` and
applies without it. Because `setup` assigns that state only after every step succeeded, a
failed `setup` leaves the previous state and readiness. The exception is
`ScheduledPreconditioner`: it sets its components up one after the other, and they mutate in
place, so a failure after the first leaves the first on the new matrix and the second on the
old one.

`setup()`'s signature is split by role rather than declared once on
`Preconditioner` (an Interface Segregation fix - several implementations
used to carry an unused `matrix` parameter for no reason but uniformity):
`MatrixSetupPreconditioner.setup(matrix, context=None)` for anything that
factorizes or builds a hierarchy from the matrix's actual values (Jacobi,
IC0, ILU, ICholesky, every AMG/BootCMatch variant - so `.setup(A)` is still
correct for those), and `StaticSetupPreconditioner.setup(context=None)` -
no matrix at all - for anything whose setup is matrix-independent by
construction (`NeuralPreconditioner`'s injected predictor, `CallablePreconditioner`/
`LinearOperatorPreconditioner`'s wrapped callables, `Identity`). This is a
property of what a given concrete class's `setup()` body actually does,
not of "neural vs classical" - a future neural preconditioner whose setup
does depend on the matrix (e.g. a GNN building edges from connectivity)
is a `MatrixSetupPreconditioner`.

Lifecycle roles (config / analyze / prepare / setup), as `sparse` IC(0) and ILU(0) apply them:

1. **Config** is the constructor: parameters only, never a matrix.
2. **`analyze(matrix) -> <X>Pattern`** is a pure function returning a frozen,
   values-free plan (beyond the non-zero mask) that holds everything depending on the
   sparsity pattern alone. `pattern.matches(matrix)` is an O(nnz) content check
   (`crow`, `col` - held as copies, so in-place edits of the matrix's indices are seen - plus IC(0)'s non-zero mask). Plain tensor ops, no device registry.
3. **`prepare(...) -> Prepared<X>`** is a pure function returning a frozen object that
   captures values and is used at solve time (the existing smoother and cycle meaning).
4. **`setup(matrix)`**, on preconditioner instances only, is the one mutating verb: reuse
   the instance's pattern when it `matches`, else `analyze`; then factorize and prepare;
   assign state only after every step succeeded (a failed `setup` keeps the previous
   complete state); return `self`. The `setup(matrix, context=None)` signature is
   unchanged.

Caching rule: patterns are never memoized by `id()` or in a module-level cache (a new
matrix object with the same pattern would miss, and an in-place mutation would hit
stale). The instance holds its last pattern and compares content. Patterns and prepared
objects are `@dataclass(frozen=True, slots=True)`.

Names follow the roles. Module-level `prepare_*` functions return a `Prepared*`
object (`prepare_symmetric_gauss_seidel`; in `sparse`, `prepare_csr_gauss_seidel`). An
identity memo scoped to one setup run is a `*Memo` (`TransferOperatorMemo`,
`GaussSeidelMemo`, `NeighborhoodMemo`) and never shares a name with prepared state;
`build_hierarchy` and `build_transfer` mean "coarsen", not "prepare". Use before
preparation or setup raises `PreconditionerNotReadyError`, including its
`HierarchyNotPreparedError` subclass for a cycle applied to an unprepared hierarchy.

Preparation of a multigrid hierarchy is a type change. A hierarchy holds its levels
structurally: a tuple `fine` of fine levels plus exactly one `coarsest` level, so one
without a coarsest level, or with one in the middle, cannot be represented (the
constructors also reject a mis-typed level at runtime with `TypeError`). `levels` is the
read-only `(*fine, coarsest)` view; a single-level hierarchy has an empty `fine`.
`build_hierarchy` returns a `MultigridHierarchy` of `MultigridFineLevel`s (matrix,
transfer and `block_size`, the dofs per node: the fine candidates' `dofs_per_node`, then
the candidate count on each aggregation-coarsened level, as in PyAMG's BSR levels) plus a `MultigridCoarsestLevel` (matrix only; no smoother, no coarse solve);
`MultigridLevel` is their union. `prepare_hierarchy` returns `PreparedLevels`:
`PreparedFineLevel`s (matrix, transfer, bound smoother) plus a `PreparedCoarsestLevel`
(matrix, factorized solve); `PreparedLevel` is their union. `cycle.prepare` then decides
the cycle's `CycleForm` (`Compiled | TorchCycle | Refused`) through its `export`, by
default `multigrid.cycle.export_registered`: off the native contract
(`utils.native.native_contract` on the finest matrix) `TorchCycle` (`TorchCycleCause.OFF_CONTRACT`; `keep_torch_cycle` gives `KEPT`), on it the compiler of
the read-only device registry `CYCLE_EXPORT_BY_DEVICE` (filled by `register_cycle_export`), `Refused` for a device with none (see
`sparse/README.md` for the CPU compiler). `VCycle`, `WCycle` and `KCycle` share one private `_RecursiveCycle` (prepare, form, apply, level recursion) and each defines only its coarse correction; `VGamma.corrections` and `WGamma.corrections` name the V and W counts, and a `KCycle`'s threshold lives only in its `KCycleGamma`. `multigrid.cycle.cycle_export(form)` is the form's `utils.native.PcgExport` (a `Compiled` cycle's export, else the `RefusalReason` of its `TorchCycle` cause or `Refused`); `AMGPreconditioner.native_pcg_preconditioner()` returns it. `PreparedLevels.exported(form)` gives the
`PreparedHierarchy` it applies, which holds the `PreparedLevels` and the form and cannot
be built any other way. A cycle's `apply` takes a `PreparedHierarchy`, runs a `Compiled`
form for the operands it takes, raises `NativeLoopUnavailable(NO_EXPORT)` for a `Refused`
form on a float64 CPU right-hand side, rejects an `Undecided` form (left by a move or a
load until the next `prepare`) with `HierarchyNotPreparedError`, and otherwise recurses
over `fine` down to `coarsest` without matching on level kinds; the runtime
`HierarchyNotPreparedError` checks sit at `apply`'s entry, where a caller can still hand
in an unprepared hierarchy. `KCycle` decides its form the same way, its `CycleShape`
gamma a `KCycleGamma(threshold)`. Autograd: unsupported (raises `AutogradUnsupported`): every
`MatrixSetupPreconditioner.setup` checks its matrix at the boundary and stores it detached; every `Preconditioner.apply` and cycle `apply` rejects a tracked residual outside inference mode (solves skip the per-apply check). `prepare` of a `PreparedHierarchy` returns it unchanged when
its form is unchanged or `Refused`, and exports its levels again otherwise, so
`AMGPreconditioner` re-derives the form after every move and pickle load without a new
setup. `assemble_hierarchy(matrices, transfers,
block_sizes=None, *, stop)` builds a `MultigridHierarchy` from level matrices, the transfers
between them, each fine level's block size (one by default) and the required reason the
coarsening that built them ended (`CoarseningStop`). `prepare_hierarchy`
prepares a `MultigridBlockSmoother` (`BlockGaussSeidelSmoother`) with
`prepare_blocks(matrix, block_size)` and every other smoother with `prepare(matrix)`.

`AMGPreconditioner(coarsening, cycle, depth, linear)` is configuration only: the
constructor takes no matrix and builds nothing, and the presets (`vcycle_amg`,
`wcycle_amg`, `pod2g_preconditioner`, `AdaptiveSAPreconditioner`,
`BootstrapAMGPreconditioner`) follow, so the typical call is
`vcycle_amg(depth=CoarseSizeLimit(max_coarse=500)).setup(A)`. Its only prepared state is the `PreparedHierarchy`,
whose finest level carries the system matrix (`AMGPreconditioner.matrix` reads it, and
raises `PreconditionerNotReadyError` before `setup`), so matrix and hierarchy cannot
disagree. `setup(matrix)` calls `_make_hierarchy(matrix)` unconditionally, prepares the
result with the cycle, and only then replaces the stored hierarchy, so a failure keeps the
previous matrix and hierarchy. `_make_hierarchy` is the base hook that builds the levels with the
coarsening strategy; no subclass overrides it. `AdaptiveSAPreconditioner` and
`BootstrapAMGPreconditioner` instead override `setup`: they run their setup algorithm first
and `_commit` its realized hierarchy together with `result` (`result` raises `PreconditionerNotReadyError` before `setup`).
Calling `setup()` again - e.g. after `bind_inputs()` changes an extra input, or to rebind
to a new/changed matrix - simply rebuilds the hierarchy from scratch. `.to()`/`.double()`
move the hierarchy (`AMGPreconditioner._apply`) instead of registering one buffer per
level, and do nothing before `setup`.

Dense `IC0Preconditioner` and `ILUPreconditioner` factorize in
`implementations/_masked_factorization.py` with a right-looking elimination:
one masked rank-1 update per pivot over the stored rows and columns only
(per-row index lists from a single `nonzero`), so setup costs the pattern's
fill-free work rather than `O(n^3)` Python steps, and neither elimination
synchronizes with the device per entry or per pivot (IC(0) reports a
non-positive pivot once, after the loop). `ILUPreconditioner.apply` solves
directly against the packed `L`/`U` factor (`solve_triangular` reads only its
own triangle), so it builds no `tril`/`triu`/identity matrices.
Both factorizations dispatch through `DENSE_IC0_BY_DEVICE` / `DENSE_ILU0_BY_DEVICE`: CPU
float64 matrices run the Rust kernels (`torchalg.utils.native`), which
apply the same right-looking pivot order, one multiply-subtract per masked entry per
pivot, over the numpy view of the dense matrix; float32 and accelerator
matrices keep the torch elimination, which is also the oracle the native results match.

Weighted-Jacobi damping has two roles with separate parameters, both
defaulting to a spectral rule `omega = nominal / rho` with `rho = rho(D^-1 A)`
(`amg/_jacobi_omega.py`): **relaxation** (`JacobiSmoother`, presets'
`smoother_omega`, applied to the error every cycle) and **prolongation
smoothing** (`AggregationCoarsening`, presets' `prolongation_omega`, one Jacobi
step on the tentative prolongator at setup, `omega = (4/3) / rho`, Vanek, Mandel &
Brezina 1996). `JacobiSmoother(nominal=...)` picks the relaxation numerator:
`RELAXATION_NOMINAL` (`1 / rho`, PyAMG's relaxation default and the class default)
or `SMOOTHING_NOMINAL` (`(4/3) / rho`, the minimax damping over the upper half
`[rho/2, rho]` of the spectrum: Briggs, Henson & McCormick 2000, §2, `omega = 2/3`
at `rho = 2`). `vcycle_amg` and `wcycle_amg` default to `SMOOTHING_NOMINAL`: on
lap2d n = 5k/20k/40k and box3d n = 5k/27k (4 threads) it had a lower setup plus
solve time than `1 / rho` on every case and 20 % fewer PCG iterations, and on the
hard problems (n = 5 041) 8/13/52/11 iterations against 10/14/60/13. Symmetric
Gauss-Seidel (PyAMG's SA default) cut iterations further but lost 20-35 % in time
from n = 20k on. `None` selects the rule, a float fixes the value. `rho` is a seeded, hence deterministic, Arnoldi estimate
(`utils.spectral.approximate_spectral_radius`), a pure function of `A`. It is
memoized per matrix object (`utils.weak_cache.tensor_memo`: entries die with the
matrix, an in-place edit invalidates, inference tensors are never cached), so
prolongation smoothing inside `build_transfer` and `JacobiSmoother.prepare(A)`
of the same level share one estimate; both only receive `A`, so object identity
is the sharing channel. The memo outlives a setup, so repeated setups of one
matrix object skip the estimate after the first; a benchmark that times
repeated setups runs each inside `utils.weak_cache.fresh_memos()`, which clears
every live `weak_memo`/`tensor_memo` on entry and exit (sharing within the
block is kept; each memo also has its own `cache_clear()`). `apply()` never
estimates anything. Bootstrap and
BootCMatch estimate each distinct level matrix once. Adaptive SA also estimates
inside its prolongator smoothing from the shared `draw` stream, so repeated
estimates of one matrix start from different vectors and differ at the 1e-5
level; they are not merged (merging changes the hierarchy). The Krylov loop
of each Arnoldi pass is chosen per device (`utils.spectral.KRYLOV_BY_DEVICE`; a device type it lacks runs the torch loop).
On the CPU a float64 CSR matrix whose indices fit 32 bits
(`utils.native.csr_operand`, which narrows int64) runs the
whole loop in the Rust extension, one call per pass instead of about 530 ATen
dispatches. It keeps PyAMG's modified Gram-Schmidt order (one dot, then one
update, per basis vector) and differs from the torch loop only in summation
order. Hierarchy sizes and iteration counts are identical on every benchmark
case up to lap2d n = 40 000. Other CPU matrices run the torch modified
Gram-Schmidt loop, bit-identical to PyAMG's. A restart whose Ritz pair is exactly real (imaginary parts all zero, as for SPD
matrices) continues from a start vector in the matrix's real dtype, so every pass takes this
kernel; `eig`'s complex dtype otherwise promoted the operator to complex and sent later passes
to the torch loop. The estimates differ from the complex restart at rounding level (up to
2e-9 relative on adaptive SA, lap2d n = 10 000), with identical hierarchy sizes and
iteration counts. `"cuda"` runs the torch loop with
classical Gram-Schmidt and one reorthogonalization (`ORTHOGONALIZER_BY_DEVICE`, whose `"cpu"` entry is modified Gram-Schmidt:
four block products per step, O(m) launches per pass).
For `rho ~= 2` the rules give about 0.5 (`1 / rho`) and 0.67 (`(4/3) / rho`); unlike a fixed 0.67 they keep
the smoother convergent when `rho > 3` (`omega` must stay below `2 / rho`).
The POD helpers `apply_jacobi_damping[_trajectory]` and
`smoother_persistence_scales` default to the relaxation rule as well.
Gauss-Seidel has no damping parameter.

Device placement follows the smoother. `MultigridSmoother.placement` and
`MultigridCycle.placement` are `Placement` members: `JacobiSmoother` and
`MulticolorGaussSeidelSmoother` are `SPMV_BOUND`, `GaussSeidelSmoother` and
`BlockGaussSeidelSmoother` (and the sparse `GaussSeidelMemo`) are `SEQUENTIAL_SWEEP`, a cycle
exposes its smoother's, and `AMGPreconditioner` and `BootCMatchPreconditioner` (dense and
sparse) set `placement` on the instance from their solve cycle. So `vcycle_amg`,
`wcycle_amg`, `pod2g_preconditioner` and BootCMatch are `SPMV_BOUND` by default and
`SEQUENTIAL_SWEEP` when given a Gauss-Seidel solve smoother, and
`AdaptiveSAPreconditioner` and `BootstrapAMGPreconditioner` the reverse; the Gauss-Seidel used inside adaptive/bootstrap setup does not
count, since setup runs once on the matrix's own device and only `apply` is placed.

Smoothers follow a prepare/apply split. A `MultigridSmoother` holds only
configuration and exposes `prepare(A) -> PreparedSmoother`; `cycle.prepare(hierarchy)`
(called by `AMGPreconditioner.setup()` and by the BootCMatch/bootstrap setup loops) binds
one prepared smoother to every non-coarsest level, once and idempotently. A
`PreparedSmoother` offers `smooth(rhs, x, steps)` and `smooth_from_zero(rhs, steps)`
for a vector `(n,)` or a block of columns `(n, k)`. `PreparedJacobi` (`multigrid/jacobi.py`, shared with the sparse tree, which
builds `diag_inv` in CSR) holds
`diag_inv = omega / diag` (zero where `|diag|` is near zero) with `omega` resolved
eagerly in `prepare`; sweeps are `x + diag_inv * (rhs - A @ x)` with no clone, and
`smooth_from_zero` starts from `diag_inv * rhs`. The multicolour sweep (`ColorClass`,
`multicolor_sweeps`) is `multigrid/multicolor.py`'s, shared likewise; `amg/_multicolor.py` keeps
only the dense colour split. One `ZERO_PIVOT_TOL` (`utils/numerics.py`, `1e-14`) is the
zero-diagonal threshold of every smoother, strength and least-squares guard in both trees, and
`resolve_jacobi_default` (`multigrid/jacobi.py`) takes a Jacobi factory, each tree wrapping it
with its own `JacobiSmoother`. `PreparedSymmetricGaussSeidel`
(`amg/_relaxation.py`) holds the forward and backward triangular systems:
`solve_triangular` reads the triangle of `A` in place and a triangle is copied
only when rows are frozen (zero diagonal, or outside `rows`); the freezing mask
is `None` and skipped when nothing is frozen. Setup stages that relax one level
matrix many times prepare once per matrix and reuse it: compatible relaxation
(`compatible_relaxation_coarsening` prepares its smoother once and passes the
prepared object to `cr_rate`/`hcr_operator`), adaptive candidate relaxation
(one preparation per level, reused going down and up; a `rows` subset gets its
own preparation), adaptive trial cycles (the general stage prepares its trial
hierarchy once per candidate; each nested sub-hierarchy solve re-prepares only the
level just refitted and shares the other levels and the coarsest inverse), and
`BootstrapSetup._improve_levels` (the full hierarchy is prepared once and each level's sub-hierarchy is a slice of it). The injected
`relaxation` of `BootstrapSetup`/`BAMGCoarsening`/`multigrid_eigensolver` is a
`MultigridSmoother`, not a callable.

All preset solve cycles accept a `smoother` strategy. `vcycle_amg`,
`wcycle_amg` and `pod2g_preconditioner` default to weighted Jacobi
(`(4/3) / rho` for the SA presets, `1 / rho` for POD); for `vcycle_amg` and
`wcycle_amg`, supplying both a custom smoother and `smoother_omega` is rejected because
the damping belongs only to the Jacobi default. `pod2g_preconditioner` has no
`smoother_omega`: pass `JacobiSmoother(omega)` as `smoother`. `AdaptiveSAPreconditioner` (PyAMG's `prepostsmoother`) and
`BootstrapAMGPreconditioner` (the solve cycle of [STATUS14] Table 6) default to
symmetric Gauss-Seidel and have no `smoother_omega`. In both
adaptive SA and BAMG, this solve-time choice is deliberately isolated from
the setup relaxation used to construct or improve test vectors: BAMG's
compatible-relaxation coarsening keeps symmetric Gauss-Seidel
unconditionally, since CR's relaxation *is* the coarsening criterion
([AD11] Sec. 3.2, eq. 3.3-3.4) rather than a smoothing style - passing `smoother`
changes only the applied V-cycle, never which nodes CR marks coarse.
Preset instances still declare themselves linear; a custom smoother therefore
must be a fixed linear map. Plain PCG additionally requires a symmetric
positive-definite cycle: post-smoothing must be the transpose of pre-smoothing,
so unequal `n_pre`/`n_post` or a nonsymmetric smoother breaks it (weighted
Jacobi and symmetric Gauss-Seidel are safe). Nonsymmetric or stateful custom
relaxation belongs in a manually wired `AMGPreconditioner(linear=False)` used
with flexible CG.

AMG hierarchy depth is a `HierarchyDepth` (`torchalg.multigrid.depth`), one of two rules.
`CoarseSizeLimit(max_coarse, max_levels)` coarsens until the coarsest matrix has at most
`max_coarse` rows; smoothed aggregation (`vcycle_amg`, `wcycle_amg`), the learned local
prolongator and adaptive SA take only this rule, because a fixed level count makes the
dense coarsest solve grow as `c^3` with the fine dimension. `max_coarse` always counts rows
of the level matrix, never nodes; `max_levels` is a safety cap, and a level whose node count
is not below its fine level's is dropped and ends the hierarchy, as does a coarse level
with no strong connection (`NoCoarseNodeError` on the finest level or under a `LevelCount`),
in smoothed aggregation, the learned local prolongator and adaptive SA alike,
so the coarsest matrix can stay above `max_coarse`. Every hierarchy records which of these
ended it as a `CoarseningStop`: `SIZE_LIMIT` (the coarsest matrix is within `max_coarse`),
`LEVEL_CAP` (`max_levels` reached above it), `STALLED` (the next level was empty or no
smaller and was dropped), `NO_STRONG_CONNECTION`, or `LEVEL_COUNT` under a `LevelCount`.
`stop` is a required field of `MultigridHierarchy` and `PreparedLevels`, so no hierarchy
exists without one. Under a `CoarseSizeLimit` only `SIZE_LIMIT` bounds the dense coarsest
solve by `max_coarse`; after any other stop its `O(c^3)` cost is that of the realized
coarsest rows. Adaptive SA has one coarse row per candidate per aggregate, so it refuses a
`max_coarse` below its candidate count (`UnreachableCoarseLimitError`), and it never
relaxes a candidate on the coarsest level, where `A x = 0` may be solved exactly: a zero or
non-finite candidate, given (`initial_candidates`, refused at construction, and at setup if only
the matrix's dtype makes it so) or developed, is a `DegenerateCandidateError`, not a hierarchy;
given candidates that are not `(n, k)` with `k >= 1` are a `CandidateShapeError` at construction,
and of another row count than the matrix a `CandidateRowsMismatchError` at setup. On a disconnected matrix a small component can end
in no aggregate while the others still coarsen; relaxation would solve it to zero and leave every
candidate zero on that component, as in PyAMG 5.3.0. Such a coarse component keeps its values
instead, and after every relaxation all components of a level are scaled to the norm of the
largest, so that none underflows (`LevelComponents`): uncoupled 1D Poisson blocks of 150 and 3000
rows take 8 PCG iterations with one candidate and 6 with two at `theta` 0 and 0.08, against 48
with the zeros, and in float32 5 and 4 at a relative tolerance of 1e-4, against 40. One
relaxation is not rescaled inside, so many sweeps can still underflow in float32: `candidate_iters`
of 10 keeps the small block's candidate there, 15 does not. Its aggregations
always shrink the node count, so it never reports `STALLED`. A matrix already within
`max_coarse` gives a single level, a direct solve, in smoothed aggregation and the fitted local
prolongator (`vcycle_amg`, `wcycle_amg`, `local_prolongator_amg`). A method that learns on the
matrix refuses it, for it has no coarse level to learn on: adaptive SA and bootstrap AMG raise
`NothingToCoarsenError` at setup, `freeze_local_prolongator` `NoFrozenLevelError`. `LevelCount(levels)` is an exact count,
the finest matrix included, for a transfer whose coarse dimension is fixed by construction
(`TWO_GRID`, POD-2G); `AMGPreconditioner` rejects `LevelCount(1)` because it would bypass
coarsening. `AMGPreconditioner.n_levels` is the realized count, available after `setup`.

`AMGPreconditioner.hierarchy_facts` is the typed record of the hierarchy `setup` built
(`torchalg.multigrid.facts.HierarchyFacts`): `levels`, one `LevelFacts(rows, nnz)` per level
matrix, finest first, with `operator_complexity` (`sum nnz_l / nnz_0`) and `grid_complexity`
(`sum rows_l / rows_0`) derived on every read, and `stop`, the `CoarseningStop` of the
hierarchy, to be read together with `levels[-1].rows` before a coarsest solve is assumed
small. `nnz` counts the entries a level product
touches: the stored entries of a sparse CSR level, `rows * cols` of a dense one. Like
`n_levels` it raises `PreconditionerNotReadyError` before `setup`, and after `setup` it cannot
fail: a level matrix with no row or no stored entry is a `DegenerateLevelError`
when its level is built, so `setup` refuses the hierarchy that would have no facts. A level may
store fewer entries than it has rows: adaptive SA candidates beyond an aggregate's local rank
leave empty coarse rows, which the pseudo-inverse coarse solve handles. Every preset built on the
engine has it (SA with a V- or W-cycle, adaptive SA, bootstrap AMG, the learned local
prolongator, POD-2G); single-level preconditioners have no such accessor, and
`BootCMatchPreconditioner` composes several hierarchies outside the engine and has none.

Both trees' `AggregationCoarsening` and `TargetDimensionCoarsening` subclass
`multigrid.aggregation.AggregationCoarseningCore` and `TargetDimensionCoarseningCore`
(level build, near-null-space handling, theta search); a tree supplies one frozen
`AggregationKernels` record (its aggregation, tentative, prolongation, Galerkin and
transfer kernels) and one `TargetDimensionBackend` (its probe, candidate class and
memoized build), and keeps the public name and the Cost-documented `build_transfer`.

`TargetDimensionCoarsening` wraps `AggregationCoarsening` from the outside to
give it the same "set the coarse dimension directly" ergonomics
`PODCoarseningStrategy`'s `rank` already has: realized coarse dimension vs.
`theta` is an emergent, empirically step-function (not smooth, not
monotonic) response, so `_search` uses `adaptive_theta_scan`
(`torchalg.utils.theta_search` - a dependency-free leaf shared with the
sparse `TargetDimensionCoarsening` sibling) - a cheap dimension-only probe (strength +
aggregation, skipping prolongation smoothing and the Galerkin product) over
a log-spaced coarse pass plus bisection of every disagreeing interval - and
pays for a full `AggregationCoarsening.build_transfer` exactly once, at the
winning `theta`, caching it as `_theta`/`_realized_coarse_dim` afterward.
The probe thresholds one `(n, n)` ratio matrix (`strength_ratios`, built once per
search) with `strong_at(ratios, theta)`, instead of rebuilding the ratios for every
`theta`. A level whose aggregation assigns no node (every connection weak at the
given `theta`) raises `ValueError` instead of producing an empty coarse level.
Deliberately adaptive sampling, not a plain fixed grid (a plateau narrower
than the grid spacing can sit between two agreeing samples and get missed
entirely), bisection alone (assumes monotonicity, which doesn't hold), or a
black-box optimizer like Optuna (built for expensive, smooth,
higher-dimensional objectives — none of which describes a single cheap
bounded scalar with a step-function response). `cache_candidates=True`
additionally shares that one full build across sibling instances searching
the same matrix object (e.g. several `target_coarse_dim` values in one
comparison sweep) via `torchalg.utils.weak_cache.weak_memo` (entries live only as long as the matrix object;
`fresh_memos()` empties it, so a timed setup inside that block pays the full build); off by default
since it's only a win when multiple instances against the same matrix are
expected.

`BootstrapAMGPreconditioner` (`amg/bootstrap.py`) is Bootstrap AMG (BAMG,
Brandt/Brannick/Kahl/Livshits, SIAM J. Sci. Comput. 33(2), 2011): unlike
`AggregationCoarsening`/`AdaptiveSAPreconditioner`, the C/F split, the
strength-of-connection measure and the interpolation weights are all
derived from test vectors instead of `A`'s raw entries or an M-matrix sign
assumption. `_compatible_relaxation.py` (compatible relaxation, choosing
`C`; `hcr_operator`, `cr_rate` and the outer loop `cr_loop` live in
`torchalg.multigrid.compatible_relaxation`, shared with the sparse tree, and this module
supplies the dense `_independent_set_of` they are bound to: each stage restarts from one fixed random vector and adds an independent set of the
slow-to-converge candidates, weighted by fine neighbours plus measure as in Brannick and
Falgout's Algorithm 3.1, [AD11] Sec. 4.2), `_algebraic_distance.py` (the algebraic-distance strength graph
`M_d`) and `_least_squares.py` (LS/LSR interpolation, greedy
caliber-bounded interpolatory-set selection) are pure per-kernel modules;
`bootstrap.py`'s `BAMGCoarsening` wires them into one `build_transfer(A)` =
one level of the paper's setup algorithm, `BootstrapSetup.run` is the outer
Sec. 4.1/5 loop: build the initial hierarchy from relaxed random test
vectors (optionally concatenated with known near-null `seed_vectors`, e.g.
the constant vector `1` — [STATUS14] Table 3; each coarser level starts from the
canonical restriction `V_C` of the finer level's vectors to its coarse points, [STATUS14]
Sec. 3-4, not `P^T V`), then for `n_bootstrap_cycles`
improve *every* level's test vectors via that level's own sub-hierarchy
cycle on `A_l x_l = 0` (`BootstrapSetup._improve_levels`) — no longer
finest-only, since neither paper sanctions a finest-only variant — and
optionally enrich them with `k_e` multigrid-eigensolver (MGE, [STATUS14]
Sec. 4, `_mge.py`) eigenvector approximations before rebuilding the
whole hierarchy from the combined set. `BootstrapAMGPreconditioner` is the
`AdaptiveSAPreconditioner`-shaped preset around it — both presets share
`amg/_presets.py`'s GS-only `GS_SETUP_CYCLE`, solve-cycle factory
(`prebuilt_cycle`, sweep counts `n_pre`/`n_post` configurable on both
presets, V(1,1) by default), `seeded_draw`, and `PrebuiltCoarsening` (a
placeholder `CoarseningStrategy` that always raises, since the hierarchy comes
from the setup algorithm, never from the strategy). BAMG's solve-time cycle defaults to symmetric
Gauss-Seidel V(1,1) ([STATUS14] Table 6) after a `V^1` setup (`n_bootstrap_cycles=1`, the
`m = 1` case of [STATUS14] Sec. 4's `V^m`; the tables run `m = 2`, but `m = 1` with the
Gauss-Seidel cycle measured fewer PCG iterations at lower setup cost on lap2d and box3d,
see `docs/implementations/amg-bamg.md`). CR's own relaxation (`BootstrapSetup.run`'s
`relaxation`) stays symmetric GS unconditionally, since it defines the
coarsening rather than merely smoothing it. Every deviation from
[BAMG11]/[STATUS14] was classified mandatory-vs-optional against what the
papers themselves say and resolved accordingly: MGE, near-null seeding, and
solve-time sweep counts were confirmed optional and are now opt-in
parameters (all default to the historical MGE-free, unseeded, V(1,1)
behavior); every-level test-vector improvement was confirmed **not**
paper-sanctioned as a finest-only variant and is now the only behavior, not
a flag. The LSR practical schedule was checked against [STATUS14] Sec. 3
directly (arXiv:1406.1819, not a secondary transcription) and corrected
twice: it corrects every test vector (never just one, contrary to an
earlier reading of an unverifiable secondary source), each at the 20% of
F-points with the largest absolute value of **that same vector's own**
residual, not one combined across vectors - see `BAMGCoarsening._fit_vectors`.
`test_vector_weights`'s `T = I` reduction is only paper-valid before any MGE
enrichment - `BAMGCoarsening` now tracks the composite prolongation
incrementally across levels (`_composite`) and computes `test_vector_weights` from it
once per level, handing the same weights to `algebraic_distance` and the LS fit;
`T_l = P_l^H P_l` enters only as `<T v, v> = ||P_l v||^2` (the Gram matrix is never
formed). `lsr_correction` takes `(A V)[rows]`, not `A[rows] V`: its one caller
corrects every row, where the row gather copies the whole dense matrix. `T_l = P_l^H P_l`
itself is confirmed directly against [STATUS14]; whether `omega_kappa` is
actually meant to use this `T_l` is **not** confirmed (rests only on an
unverifiable [BAMG11] attribution) - see `bootstrap.py`'s
`TODO(bamg-fidelity, needs-check)` marker.

Each `BootstrapAMGPreconditioner.setup()` builds a fresh `BootstrapSetup` around its
own `NeighborhoodMemo`, so `depth_neighborhood` of the finest matrix (identical in
every bootstrap pass) is evaluated once per setup run per depth, not once per pass.
`batched_select_interpolatory_set` groups the fine rows by candidate count and runs the
growth loop on each group at its own padded width (`_width_chunks`), so the rows with
the full coarse set as fallback candidates do not widen every row; the selection is
bit-identical to the single full-width run, with 44% to 48% fewer padded slots on
lap2d n = 10 000 and box3d n = 2 744.
Both trees pack the candidate block with `utils.ls_interpolation.padded_candidate_sets`,
which applies the all-coarse-points fallback as a masked select, so the block width is
its one host read.
`compatible_relaxation_coarsening`
takes an optional keyword-only `guidance_graph` overriding its default
plain-matrix-graph independent-set guide; `BAMGCoarsening` passes the
algebraic-distance strength graph there, computed once per level (before any
point is marked coarse) and held fixed through CR's outer loop, matching
that parameter's own fixed-for-the-whole-call shape. That graph is
**symmetrized by union** (`M | Mᵀ`) before being passed: `r_ij` is
directional by design, while `_independent_set_of` consults only row `i`,
so an unsymmetrized graph would let two nodes joined by a one-directional
edge both be marked coarse; the union is the conservative choice (it blocks
strictly more simultaneous picks than the intersection would).
`_independent_set_of`'s greedy loop runs on native Python lists (the adjacency's
neighbor lists and the eligibility flags, each converted once), not scalar tensor
reads; the sparse sibling does the same from the CSR `crow`/`col` arrays.

Two deviations from a literal reading of the papers, both deliberate and
both load-bearing: `select_interpolatory_set` applies [AD11] §4.3's
caliber-growth penalization to the LS functional *normalized by its
empty-set value* rather than to the raw value (the rule is only meaningful
on a dimensionless order-one residual, and `BootstrapSetup.run` drives the
test vectors toward zero, so the raw comparison stalls growth at the empty
set); and `BAMGCoarsening` falls back to the single strongest candidate by
algebraic distance if a row's interpolatory set still comes back empty,
rather than emitting an all-zero row of `P` that would make that F-point
invisible to the coarse grid. `test_bootstrap.py` asserts the resulting
invariant (`P` has no all-zero rows) and `test_least_squares.py` asserts
that set selection is scale-invariant.

Verified by property tests (`tests/solver/preconditioners/implementations/amg/test_algebraic_distance.py`,
`test_compatible_relaxation.py`, `test_least_squares.py`, `test_bootstrap.py`):
`algebraic_distance` is directional (`r_ij != r_ji` in general, by
design - a one-sided LS fit at node `i`, not a functional symmetric in
`i, j`), zero outside the depth neighborhood, and matches a direct
weighted-LS fit; `hcr_operator` leaves the coarse entries exactly zero
(it is *not* claimed to be an idempotent projector — it never materializes
the general habituated-CR projector `π`, using the simpler
F-relaxation/masking form instead, which is a deliberate approximation of
`E_ff`, documented in its own docstring and in `test_compatible_relaxation.py`), `cr_rate`
(the last-two-iterate ratio of [BF10] eq. 3.3, which keeps a symmetrically scaled
`D A D` from turning every point coarse) stays in `[0, 1)`; `ls_interpolation_row` reproduces the test vectors
exactly when the interpolatory set has full local rank, `lsr_correction`
never increases fit error; `BAMGCoarsening` always returns a PSD Galerkin
operator (with and without LSR) and, after a real bug was caught and fixed,
never appends a degenerate zero-size coarsest level (CR can legitimately
converge to an empty coarse set on an already-coarsened level -
`BootstrapSetup._build_levels` now discards that pass and keeps the
previous level as the final one); `BootstrapAMGPreconditioner` measurably
reduces PCG iterations vs. unpreconditioned PCG and is linear (plain `pcg`,
no `flexible_cg` required).

Unlike `AdaptiveSAPreconditioner`, **no PyAMG oracle exists for this
algorithm**. PyAMG does have a `pyamg.classical.cr.CR` compatible-relaxation
splitter and a `pyamg.strength.algebraic_distance` strength measure, but
neither matches this module's algorithm - `CR` is a different (non
AD11-guided) compatible-relaxation formulation, `algebraic_distance` is a
different, unrelated measure (Safro/Sanders/Schulz), and PyAMG's
`classical/interpolate.py` has no least-squares interpolation scheme at all
(only `classical_interpolation`/`direct_interpolation`/
`injection_interpolation`/`one_point_interpolation`/`local_air`) to wire
either of them into. PyAMG therefore has no complete, assembled
Bootstrap-AMG pipeline to validate the whole algorithm against. Correctness
instead rests on the property tests above plus a `benchmark`-marked paper-table reproduction
(`tests/benchmarks/preconditioners/test_bootstrap_amg.py`) checked against
the two-grid convergence-factor trends of [STATUS14] Tables 1-2 (results it
reproduces from [BAMG11]) on this codebase's own
Poisson fixtures. That benchmark deliberately exercises the *defaults*
(no `seed_vectors`, `k_e=0`), so it still records the same real, known
accuracy gap versus the paper's own seeded/MGE-enriched numbers, stated
plainly rather than swept under the rug: with no near-null vector seeded and
no MGE enrichment, the measured `ρ ≈ 0.40–0.73` on 1D Poisson at N=31…511
(averaged over 8 setup seeds; see that file's own docstring for the current
per-size table) sits well short of the near-optimal seeded
range `ρ ≈ 0.04–0.15` of [STATUS14] Table 3. Both `seed_vectors` and `k_e` are now implemented and
available to close this gap for callers who opt in (`_mge.py`'s module
docstring measures MGE's effect directly: e.g. `k_e=8` roughly halves `ρ` at
N=127…511 on the same benchmark's fixtures) - the benchmark's own numbers
just don't exercise them, since [STATUS14] Tables 1-2 (what it targets)
are themselves the unseeded, MGE-free baseline.

It does **not** explain the LS-vs-LSR comparison. Averaged over 8 setup
seeds, LSR's advantage over LS is size-dependent, as [STATUS14] Table 2 reports:
indistinguishable at the small sizes (1D N=31: 0.470 LS vs 0.480 LSR, LSR
winning 3/8 seeds; 16×16 2D: 0.460 vs 0.472, 3/8), emerging at N=63 (0.692
vs 0.640) and N=127 (0.656 vs 0.577), and unambiguous at N=511 (0.716 vs
0.663, LSR winning **8/8** seeds with a mean gap larger than either
variant's standard deviation). An earlier version of this section reported
LS and LSR as statistically indistinguishable at *every* size and blamed
the seeding gap; that flat result was an artifact of a since-fixed bug in
`select_interpolatory_set` (it compared raw, un-normalized LS functional
values, so the bootstrap cycles' own shrinking of the test vectors stalled
interpolatory-set growth and left most F-rows of `P` entirely zero — 14 of
15 at N=31, `ρ ≈ 0.88`). The full per-size table lives in the benchmark
module's docstring.

The test vectors are drawn uniform on `[0, 1)` (the `draw` source), whereas
[STATUS14] draws them from `N(0, 1)` (Sec. 3, before Table 1). This is a
known deviation, kept as it is.

`BootCMatchPreconditioner` (`amg/bootcmatch.py`, CSR sibling in `torchalg.sparse`) is a thin
subclass of `multigrid.bootcmatch_composite.BootCMatchComposite` (setup, apply, device moves,
`hierarchies`), which each tree parameterizes with one frozen `BootCMatchBackend` record
(coarsening class, Jacobi default, V-cycle builder, random source, and a `setup_export` for
the bootstrap's own cycle); the dense tree has no native export, the sparse subclass adds the
composite's `cycle_form` and `native_pcg_preconditioner`. It runs
`multigrid.bootcmatch_setup.BootCMatchSetup`: hierarchies built by compatible weighted
matching, composed multiplicatively until the measured rate meets `rho_desired`, and
applied in symmetrized order (`B_0 .. B_{r-1} .. B_0`). The order (`CompositeOrder`), the torch
sweep (`multiplicative_sweep`) and the decision of the composite's native form from its
hierarchies' forms (`composite_form`) live in `multigrid.multiplicative`; the same sweep over
preconditioners the caller built (`multigrid.multiplicative.MultiplicativeComposite`, compiled through the device registry
`COMPOSITE_EXPORT_BY_DEVICE`, for instance an AMG followed by `coarse_only_pod_preconditioner`;
on the native contract every component must compile to a single-hierarchy cycle, so a
`BootCMatchPreconditioner` is no component) is described in `torchalg/sparse/README.md`. Its
defaults follow D'Ambra, Filippone and Vassilevski (ACM TOMS 44(4), 2018, Section 7) and
their reference drivers: the first hierarchy is seeded with the constant vector (a random
seed left lap2d at 76-211 PCG iterations), each level composes `matching_sweeps = 2`
pairwise matchings (double pairwise aggregates) and coarsening stops at
`toms_max_coarse(n) = floor(40 n^(1/3))` rows.

Where this implementation and the paper differ, both variants are selectable through
`utils.bootcmatch_options` and the measured winner is the default; on a tie (same
iterations, time within noise) the paper's variant is. `toms2018_preconditioner()` sets
every paper choice at once (one hierarchy, K-cycle, forward/backward Gauss-Seidel, solved
with FCG(1) under `TOMS2018_KRYLOV`). Measured setup + solve ms, PCG to `rtol = 1e-8`, 4
threads, CPU, min of 3, on lap2d n = 10 000 / 40 000 / 99 856, box3d n = 10 648 / 27 000
/ 97 336 and the n = 10 000 scaled `D A D`, rotated-anisotropic and coefficient-jump
problems:

| choice | variants (paper last) | default | evidence |
|---|---|---|---|
| matching weights | raw `a_hat` / log-product | log-product | the same matching on SPD matrices (proof in `MatchingWeights`); 9/9 cases equal iterations and time |
| `max_levels` | 10 / 40 | 40 | no case reaches 10 levels; tie |
| coarsest solve | pseudo-inverse / LU | LU | setup faster on 9/9 (lap2d 99 856: 153 against 196 ms), solve 1-20 % slower; total 4 % lower in geometric mean (lap2d 10 000 and 99 856: -16 % and -11 %; `D A D` and jump: +4 %). The pseudo-inverse stays the choice for a singular coarsest level, where LU raises, and for many solves per setup (break-even about 90 iterations at lap2d 99 856) |
| coarse bound | fixed / slow coarsening | fixed | slow coarsening roughly doubles the coarsest level where it triggers and costs more there: lap2d 40 000 112.6 against 69.2 ms, `D A D` 91.0 against 84.3, jump 32.1 against 29.3 (36 against 39 iterations); elsewhere within noise |
| composite order | one pass / symmetrized | symmetrized | identical with one hierarchy, which every default run above builds. Forced to 2 or 3 hierarchies (`rho_desired = 0.05`) the symmetrized order takes 22-37 % fewer iterations, solve time within noise at 2 hierarchies and 0-21 % slower at 3; only it is symmetric, which PCG requires |
| solve cycle | V(1,1) / K-cycle | V(1,1) | the K-cycle (Jacobi, Gauss-Seidel or forward/backward Gauss-Seidel) and the Gauss-Seidel V-cycles mostly take fewer iterations (K-cycle Jacobi takes more on `D A D` and jump) but are slower in total on 8/9 (lap2d 99 856: 264 against 317-493 ms) and within noise on box3d 27 000 |
| solve smoother | weighted Jacobi / forward-backward Gauss-Seidel | Jacobi | as the solve-cycle row |

The slow-coarsening factor is the paper's 10 (Section 7: 40 to 400 `n^(1/3)`); the
reference code multiplies by 100 (`ftcoarse`). Both build the same hierarchies on the `D A
D`, jump, anisotropic, lap2d 40 000 and box3d 27 000 problems. The preset's setup is 5-45 %
below the default's on all nine, yet its total wins only on lap2d 10 000 and 99 856 and
box3d; it loses on lap2d 40 000 and on the three hard problems (`D A D` 124 against 84 ms).
Open items are in `docs/future-algorithmic-changes.md` section 18.

## References

- [AD11] Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). An
  algebraic distances measure of AMG strength of connection. arXiv:1106.5990.
  Compatible-relaxation coarsening (Algorithm 1, Sec. 3.2), algebraic
  distance (eq. 4.3-4.4) and LS interpolation (Sec. 4.3).
- [BF10] Brannick, J. J., & Falgout, R. D. (2010). Compatible relaxation and
  coarsening in algebraic multigrid. SIAM J. Sci. Comput. 32(3), 1393-1416.
  Eq. 3.3, the CR rate `||e^nu|| / ||e^(nu-1)||`; Algorithm 3.1, the
  compatible-relaxation independent set.
- [STATUS14] Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2015).
  Bootstrap algebraic multigrid: status report, open problems, and outlook.
  Numer. Math. Theor. Meth. Appl. 8(1), 112-135. arXiv:1406.1819. The
  bootstrap setup (Sec. 4), LSR (Sec. 3) and Tables 1-6.
  `BootstrapAMGPreconditioner` implements its [AD11]-based variant.
- [BAMG11] Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011).
  Bootstrap AMG. SIAM J. Sci. Comput. 33(2), 612-632. The bootstrap
  framework. Its text was not available here, so this module cites its
  results only through [STATUS14], whose Tables 1-2 reproduce them: full
  geometric coarsening and Gauss-Seidel V(2,2) two-grid cycles.
