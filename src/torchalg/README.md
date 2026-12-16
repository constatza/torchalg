# Solver Package

`torchalg` contains the CG-family solver stack on torch tensors, with a Rust
extension for the CPU hot paths.

The solver layer is split into explicit dependency boundaries:

- `_rust` is the compiled extension (crate `native/`, built by maturin), a leaf
  that imports nothing from `torchalg`. Its kernels: the PCG loop (`pcg`), the
  batched PCG loop on row-major `(n, k)` blocks (`pcg_block`,
  `pcg_block_trace`), damped block subspace iteration (`damped_block`), IC(0) and ILU(0) factorizations (CSR and dense),
  triangular solves, symmetric Gauss-Seidel, Arnoldi, the AMG setup kernels
  (strength of connection, standard and strength aggregation, BootCMatch
  matching, independent sets, level schedules, smoothed prolongation,
  Galerkin products) and the multigrid cycle, one column or `k` wide. Its handles are
  validated, immutable native copies built once and applied many times:
  `TriangularSolver`, `GaussSeidel` and `Multigrid`. Solve kernels run on a
  pool of `torch.get_num_threads()` threads; setup kernels run on one.
- `utils.native` is the only package that imports `_rust`: tensor in, tensor
  out. CPU tensors cross as zero-copy numpy views and come back through
  `torch.from_numpy`. `__init__` re-exports the whole public surface, so callers
  use `native.X`; the code lives in `predicates` (operand gates: `eligible`,
  `host_operand`, `native_contract`, `csr_operand` narrowing CSR indices to
  int32), `kernels` (factorization, strength, aggregation, smoothing and Krylov
  wrappers, the `unless_eligible` decorator), `multigrid` (hierarchy and cycle
  bindings, Galerkin and prolongation kernels), `pcg` (the PCG loop bindings,
  `PcgPreconditioner` plans, `PcgRun`, `PcgStatus`) and `_arrays` (the shared
  tensor-to-array crossing). Native paths run from the `"cpu"` entry of a
  per-operation device registry, so every other device keeps the torch path.
- `utils`, `analysis`, `models`, `monitoring`, and `strategies` provide
  low-level tensor primitives, optional numerical diagnostics, immutable
  records, telemetry, and algorithm policies.
- `preconditioners.base` defines the preconditioner abstraction.
- `base.py` and `conjugate_gradient.py` implement solver orchestration while
  depending only on preconditioner abstractions.
- `factories.py` is the composition root. It is the only solver module that
  imports concrete preconditioner implementations.
- `comparison/` separates result records, FCG execution, text presentation,
  and ranking policy. Its runner uses the factory default for the baseline,
  so it does not import concrete preconditioners directly.

## Native and torch paths

The split follows the operation hierarchy, not the preconditioner: a component shared by
every preconditioner has one path, so a solve never mixes a native loop for some
preconditioners with a torch loop for the rest. The native contract is a float64 CPU CSR
operator with float64 CPU vectors. Off it (dense, float32, another device, a callable `A`)
torch is the designated path of every node and the solve reports `TorchLoop`; on it, a native
node that cannot take an operand raises `NativeLoopUnavailable`, never a silent torch rerun.
Autograd is unsupported on both.

| Level | Node | Path |
|---|---|---|
| L0 loop | PCG (with deflation), batched PCG, Arnoldi | native, for every preconditioner |
| L0 loop | FCG, reorthogonalized PCG | torch (`DIRECTION_STRATEGY`); its applies call native L1 leaves |
| L1 apply | Identity, Jacobi | fused into the native loop; torch inside the FCG loop |
| L1 apply | IC(0), ILU(0), incomplete Cholesky, AMG cycle (every hierarchy kind), BootCMatch composite | native, also from the FCG loop |
| L2 cycle | Gauss-Seidel sweeps (symmetric, forward/backward; one column or `k` wide), weighted Jacobi, block Gauss-Seidel, transfers, coarse apply | native inside the cycle |
| L2 smoother | `smooth` outside the cycle | native for one column of symmetric Gauss-Seidel; torch for a `k > 1` block and for forward/backward (reached only by the torch cycle) |
| L3 setup | sequential kernels (factorizations, aggregation, matching, Arnoldi), large-n parallel kernels with a fused form (strength, smoothed P, Galerkin) | native |
| L3 setup | Jacobi prepare, coarse factorization, POD basis, `m x m` eig, LS greedy | torch |

A sequential or depth-bound leaf is native; an embarrassingly parallel leaf is torch unless
a specialized kernel wins at large n. Weighted Jacobi is therefore a torch leaf on its own and
native inside the cycle and the loop, which are native as units.

Public solver entry points are `pcg()`, `flexible_cg()`, `deflated_pcg()`,
`BatchedPCGSolver`, and `run_cg_comparison()`.

`pcg()`, `PCGSolver` and `BatchedPCGSolver` raise `ValueError` for a preconditioner whose
`requires_flexible_cg` is true (a K-cycle AMG, a neural preconditioner, a
`CallablePreconditioner` of `Linearity.NONLINEAR`): the two-term recurrence needs a fixed
linear `M`, so `flexible_cg()` is the solver. A raw callable is wrapped as `LINEAR` by
`pcg()` and as `NONLINEAR` by `flexible_cg()`.

`deflated_pcg()` is DEF1 of Tang, Nabben, Vuik & Erlangga (2009): PCG on
`P A x_hat = P b` with `P = I - A Z E^-1 Z^T`, `E = Z^T A Z`, then
`x = Q b + P^T x_hat` with `Q = Z E^-1 Z^T`. `deflation.Deflation.build(A, Z)` forms
`A Z` and the Cholesky factor of `E` once per matrix and basis; the matrix enters only
through `A @ Z`, so it is strided or CSR alike. `build` rejects a nonsymmetric `E` with
`ValueError` (the test is relative to `E`'s own scale, so it does not depend on units) and a
rank-deficient or non-SPD `E` with `LinAlgError`, because Cholesky reads only the lower
triangle. The `LinAlgError` also covers a column whose pivot ratio `L_ii^2 / E_ii` is at most
`sqrt(eps)`: that is an angle test (strongly correlated columns are refused), not a conditioning
test, so an orthonormal `Z` with a widely spread diagonal `E` is always accepted. Since `b - A x = P (b - A x_hat)`, the
residual the loop tracks is the true residual, and the stopping test is
`||b - A x|| <= max(rtol ||b||, atol)` as in `pcg()` (passed to the inner `pcg` as an
absolute bound, since its own right-hand side is `P b`); the returned `SolverResult`
reports the caller's `rtol`/`atol` and residuals relative to `||b||`. The one-level operator
`M` is any preconditioner; `multigrid.relaxation.RelaxationPreconditioner(smoother,
sweeps)` is `s` smoother sweeps from zero. With weighted Jacobi, `s = 1` is DPCG-1 and
`s = 2 nu` is DPCG-2nu: `M_{2 nu}` is the symmetrised smoother of a pod2g `V(nu, nu)`
cycle with the same sweep, so pod2g has the spectrum of BNN with `M_{2 nu}` and
`kappa_DEF(M_{2 nu}) <= kappa(pod2g)` (Tang, MacLachlan, Nabben & Vuik 2010, Thm 6.1,
Cor 6.2). `tests/pod/test_deflation.py` reproduces their check on `n = 60` (1-D
Laplacian plus a random diagonal, random `Z`, `k = 5`, damping `1 / rho` exactly):

| `nu` | `kappa(pod2g V(nu,nu))` | `kappa_DEF(M_{2 nu})` |
|------|-------------------------|-----------------------|
| 1    | 9.562                   | 9.560                 |
| 2    | 5.069                   | 5.069                 |

torchalg holds no snapshot generator: every POD entry point (`fit_pod`, `span_of`,
`select_ritz`) takes a `Snapshots` block `S` (`select_ritz` a `TrialSpan` and the
matrix `A`), and
`Deflation`, `PODCoarseningStrategy` and `pod2g_preconditioner` take a basis `Z`
(`CoarseBasis` for the last two). Which matrix, right-hand
sides or probes the data come from is the caller's choice; the benchmark recipes (CG
errors, Jacobi probes, converged solutions, sparse CSR only) live in
`benchmarks/algorithms/snapshots.py`.

`utils/pod_basis.py` converts its public arguments once into closed types: `rank` into
`FixedRank | EnergyFraction`, and `inner_product` plus `route` into
`BasisRoute | WeightedInnerProduct` (the weight validates its layout and squareness at
construction; `fit_pod` checks its shape against the snapshots' dofs). The internals match both
exhaustively.

`utils/spans.py` holds the validated tensor types of the typed API, each checked once at
construction: `Snapshots` (finite, non-zero strided `(N, n)` rows, autograd refused),
`TrialSpan` (a full-column-rank, not necessarily orthonormal basis; dependent columns raise,
and the span holds nothing else because the Gram factor depends on the Ritz metric) and
`CoarseBasis` (`(n, r)`, `1 <= r <= n`, finite, autograd refused; the only coarse-space type POD
coarsening will accept). `Snapshots.scaled(row_scales)` returns a new validated ensemble.
Callers pass a `RankSpec` (`FixedRank | EnergyFraction`) and a `BasisMethod`
(`BasisRoute | WeightedInnerProduct`) directly; nothing converts them.
`pod_basis.fit_pod(snapshots, rank, method)` returns a `CoarseBasis`;
`pod_basis.span_of(snapshots, route, cutoff)` takes a `TrialRoute` (`SVD | GRAM`) and returns a
`TrialSpan`, where `cutoff` is `RouteFloor() | SigmaRatio(ratio)`. `utils/span_selection.py`
`select_ritz(span, A, rank, metric)` (`rank` a `FixedRank`, `metric` a
`RitzMetric = Euclidean | Diagonal(d) | Preconditioned(M)`) solves the generalised
Rayleigh-Ritz problem `H y = mu G y` with the pencil `(H, G)` of the metric, so a
non-orthonormal trial basis gives an exact `Z^T H Z` diagonal. `utils.span_selection` depends
on `preconditioners.base` only, for the `Preconditioner` type of `Preconditioned(M)`. One floor,
`gram_min_sigma_ratio(snapshots) = sqrt(45 sqrt(K) eps)`, `K = max(N, n)`, guards the Gram
routes of both the POD fit and the Ritz trial span: the two-grid correction depends only on `span(Phi)`, whose error scales with
`eps * lambda_1 / gap(lambda_r, lambda_{r+1})`, a property of the cut rather than the route.

`BatchedPCGSolver` (`batched_cg.py`) runs PCG on the `k` columns of a
right-hand-side block `B` of shape `(n, k)` against one matrix: one
sparse-dense product `A @ D` per iteration, a step length per column, and
column `j` equal to single-RHS PCG on `B[:, j]` up to rounding. It is batched
CG (independent recurrences), not block CG, whose columns share one block
Krylov space. It runs a fixed number of iterations from `x_0 = 0` with no
tolerance and no stopping test, so its loop has no host synchronization;
`solve` returns the last iterates and `trace` every residual and iterate,
shape `(iterations + 1, n, k)`. It is a separate class rather than a mode of
`IterativeSolverBase`, whose scalar stopping test, overflow recompute,
telemetry and `SolverResult` assume one vector. Its preconditioner must accept
an `(n, k)` block (`Identity`, Jacobi, the IC(0)/ILU triangular solves and the
compiled AMG cycle do); it does not place its operands on a device. A CPU
float64 CSR matrix (indices fitting 32 bits) with the identity, sparse Jacobi, an
IC(0)/ILU(0)/incomplete-Cholesky triangular pair, a compiled multigrid cycle or a BootCMatch composite
(`_native_pcg.batched_pcg_plan`) runs the whole solve or trace in one extension
call, `native.pcg_block`: each product and apply reads its matrices once per
block, and column `j` is bitwise the native single-column loop on `B[:, j]`
without a stopping test. The extension checks `B` is finite while copying it, so
no torch reduction runs right before the call (one would leave torch's OpenMP
workers spinning on the cores the extension's pool uses); the torch loop checks
it with `is_finite`. Each `BatchedPCGSolver` owns the scratch blocks `pcg_block` reuses across its solves (created on
the first native solve, freed with the solver), since refaulting fresh `n x k` blocks cost more
than the iterations; one solver solving from two threads at once raises `RuntimeError`.
A refusal on the native contract (for example a
preconditioner without an export) raises `NativeLoopUnavailable`; every operator
off the contract, and `loop=LoopPolicy.TORCH`, run the torch column loop.

A float32 preconditioner inside a float64 solve exports at its float64 widening: Jacobi
widens `inv_diag`, and the triangular pair (`LibraryTriangularSolve.export_copy`) widens
each float32 triangle once, cached until the next move. The widened values equal the float32
ones exactly, so the native loop differs from a float64 twin of that preconditioner by
nothing, and from the float32 torch apply (which cannot take a float64 residual) by
rounding only. A float32 AMG cycle has no export.

Both solvers share the step arithmetic in `utils/cg_kernels.py`: `inner`
(per-column dot; `torch.dot` for a vector, so single-RHS results are
unchanged), `two_term_direction` and `cg_update`. Each takes a vector or an
`(n, k)` block, with 0-d or `(k,)` scalars that `addcmul` broadcasts per
column.

Autograd: unsupported (raises `AutogradUnsupported`, `utils/grad_mode.py`). Every solve
entry point (`solve()`, `pcg()`, `flexible_cg()`, `deflated_pcg()`, the batched solver's
`solve()`/`trace()`), every `MatrixSetupPreconditioner.setup`, the POD/Ritz basis fits,
`PODCoarseningStrategy` and `approximate_spectral_radius` raise it when grad mode is on
and an operand requires grad (`deflated_pcg` also checks `A` and its deflation operands); the solves have no
`differentiable` parameter. Direct `preconditioner.apply` and cycle `apply` raise it for a tracked
residual outside inference mode (solves run under it, so their per-apply loop skips the check), and `MatrixSetupPreconditioner.setup` stores a detached matrix, so a `no_grad` setup
over a `Parameter` keeps no tracked reference. Solves run under inference mode; `SolverResult` norms and histories are detached telemetry.

A solve that passes no `device=` keeps a system matrix already on an accelerator
there, with `b`, `x0` and a module preconditioner moved to it; moving it to the CPU
would copy it back on every solve, so a caller solving many times on the GPU moves
`A` once. For a CPU-resident matrix, `placement.py` chooses the device: from the
preconditioner's `Placement` (sequential sweeps, SpMV-bound, dense-bound) and the matrix size,
CUDA only where a GPU is expected to beat the CPU. Sweep-bound preconditioners (IC(0), ILU,
ICholesky, and AMG or BootCMatch with a Gauss-Seidel smoother) stay on the CPU; Jacobi-smoothed
AMG, BootCMatch and POD-2G are SpMV-bound; the thresholds (`SPMV_GPU_MIN_NNZ`,
`DENSE_GPU_MIN_N`) come from an RTX 4090 against 4 CPU threads: a PCG iteration moves to CUDA
from 2.5 million stored entries (`SPMV_GPU_MIN_NNZ`), below which the GPU's per-iteration
launch floor loses. Below that bound every CSR solve stays on the CPU, POD-2G included: its
dense coarse step ties the GPU at `n = 10 648`, `c = 100`, and the whole CPU iteration stays
under the CUDA floor. A matvec callable for `A` keeps the operands on `b`'s device. The cost of each building block is documented in its docstring's
`Cost:` section placed before `Args:`: flops `W`, bytes moved `Q`, depth `D`, kernel
launches `L` and host synchronisations `S`, as formulas, never measured times.

Execution report: `SolverResult.execution` is an `ExecutionReport`
(`models/execution.py`): a `PlacementDecision` (the solve's `device`; `PlacementSource.CALLER`
for `device=`, `RESIDENT` for an accelerator-resident matrix or a matvec callable, `POLICY`
for `choose_device`) and the loop as `NativeLoop(apply)` (`NativeApply` NONE, JACOBI,
TRIANGULAR, CYCLE) or `TorchLoop(reason)` with a `DesignatedReason`: off the contract
(`CALLABLE_OPERATOR`, `DEVICE`, `OPERANDS`, `CSR_OPERAND`, `DEFLATION`), `FORCED` for
`LoopPolicy.TORCH`, `NO_NATIVE_LOOP` for a solver without a native loop, or
`DIRECTION_STRATEGY`. A `RefusalReason` (`CRITERION_NOT_COMBINED`, `CRITERION_NORM`,
`INDEX_WIDTH`, `NO_DEVICE_LOOP`, `NO_EXPORT`, `PRECONDITIONER_OFF_CONTRACT`, `TORCH_CYCLE_KEPT`,
`NATIVE_NON_FINITE`) only ever raises; the two are separate types, so neither can stand in
for the other.

`loop=` of `solve()`, `pcg()`, `flexible_cg()`, `deflated_pcg()` and the batched solver's
`solve()`/`trace()` takes a `LoopPolicy`:
- `AUTO` (default): native on the native contract (`_native_pcg.parse_contract`, once per
  solve: float64 CPU CSR operator with float64 CPU vectors; the preconditioner's dtype is
  not part of it). A refusal there raises `NativeLoopUnavailable(reason)`; FCG and
  reorthogonalized PCG (any non-Fletcher-Reeves direction strategy) are designated to
  torch before the stopping test and the preconditioner are asked,
  `TorchLoop(DIRECTION_STRATEGY)`: a native preconditioner runs its native leaves, a
  callable or neural one runs as a torch leaf, a `Refused` cycle raises in its own apply;
  every other operator (dense, float32, another device) runs torch as its designated
  path, reported as `TorchLoop(reason)`.
- `NATIVE`: native for any operator, or raises `NativeLoopUnavailable(reason)`; FCG raises
  `DIRECTION_STRATEGY`, since no native FCG loop exists.
- `TORCH`: torch for any operator. The explicit choice for a solve the native loop does not
  serve, such as a non-combined stopping test.

No refusal on the native contract reruns in torch: it is an error the caller sees.
`utils.native.unless_eligible` is prepare-time dispatch by operand dtype: float32 has only
the torch kernel, so a float32 matrix is prepared as a torch object and a float64 CPU matrix
as a native one. `loop=LoopPolicy.NATIVE` raises for a float32 solve; `loop=LoopPolicy.TORCH`
selects the loop only and does not force torch kernels inside preconditioners. A prepared
native component given an operand off what it was prepared for (a float32 right-hand side
into a float64 smoother, compiled cycle or triangular solve) raises
`NativeLoopUnavailable(OPERAND_OFF_PREPARED)`: move the component or the operand first.
System validation accepts dense and PyTorch sparse tensors. For sparse
matrices it validates stored values, since implicit entries are finite zeros
and PyTorch does not implement `torch.isfinite` directly for CSR tensors.
Finiteness is one fused infinity-norm reduction (no `n^2` boolean mask), so a
`nan`/`inf` anywhere in `A` is still rejected at a fraction of the cost.

Work per solve: a `k`-iteration CG solve applies the preconditioner `k` times
and multiplies by `A` `k` times (`k + 1` with a nonzero `x0`, whose residual
needs `A x0`). The first iteration reuses the preconditioned residual,
direction and `A d` computed for the initial state, `(r, w)` is computed once
per iteration and shared with the direction strategy, and `(d, q)` once.
`stable_dot_product` is a plain `torch.dot` plus one finiteness test; only a
non-finite (overflowed) result falls back to the rescaled evaluation.

Host synchronizations per CG iteration: one, for PCG and FCG alike. The solver
step takes both plain dots and any orthogonalization projections unchecked,
computes the next residual and its stopping test speculatively, and reads the
finiteness flag of the dot pair (`pair_is_finite`), ANDed with the projection
flag `OrthogonalizationReport.projections_finite`, together with the stopping flag
(`IConvergenceCriterion.converged_flag_from_norm`) in one transfer
(`read_flags`); the result lands in `state.converged`, so `_check_stopping`
only evaluates the criterion for the initial state. A criterion with a
non-Euclidean norm needs the residual vector and keeps its own read in
`_check_stopping` (two syncs per PCG iteration). A non-finite pair sends the
iteration through `_recompute_overflow_safe`, which redoes it with
`stable_dot_product` and reads the stopping flag again (a non-finite `(r, w)`
recomputes the direction, so a stateful orthogonalization window counter
advances twice on such an iteration; non-finite projections retry the
direction with per-pair `stable_dot_product` projections and the same window).
`u`, `r` and the two-term
direction `w + beta d` update with fused `addcmul`, which may contract a
multiply-add, so results agree with the unfused formulation to a few ulp
rather than bit for bit.

Native PCG loop (`_native_pcg.py`): after placement, `IterativeSolverBase.solve`
asks `_native_final_state` for a `NativeFinal` (final state and `NativeApply`) before
running the torch loop; the other answer is a `TorchLoop(reason)`.
`ConjugateGradientSolver` answers with a native run when the pure capability check
`pcg_plan` returns a plan (else a `DesignatedReason` or a `RefusalReason` for the first condition that fails): Fletcher-Reeves PCG without reorthogonalization (`DirectionStrategy.native_loop()`:
`NativeDirectionSpec`, else `DIRECTION_STRATEGY`), `CombinedToleranceCriterion`
on the Euclidean norm (`IConvergenceCriterion.native_loop()`: `NativeStoppingSpec`, else
`CRITERION_NOT_COMBINED` or `CRITERION_NORM`), an `x_exact` (if any) shaped
as `b` in float64 on its device, a float64 CSR matrix whose indices
fit 32 bits on a device in `NATIVE_PCG_BY_DEVICE` (`"cpu"`), and a preconditioner that
exports a `utils.native.PcgPreconditioner` through the one protocol
`utils.native.ExportsPcgPreconditioner` (`native_pcg_preconditioner()`, read by
`utils.native.pcg_export`): `Identity` (exact type only); sparse Jacobi, IC(0), ILU(0)
and incomplete Cholesky; an `AMGPreconditioner`
or a `BootCMatchPreconditioner`, whose `cycle_form()` is passed to
`multigrid.cycle.cycle_export`, matched
exhaustively: `Compiled(NativeCycle)` (a hierarchy's
handle or BootCMatch's composite handle) exports itself, a `Refused` form is `NO_EXPORT`, a `TorchCycle` one, by its `TorchCycleCause`: `OFF_CONTRACT` (set up off the
contract) is `PRECONDITIONER_OFF_CONTRACT`, `KEPT` (`keep_torch_cycle`) is `TORCH_CYCLE_KEPT`). The extension runs
the whole loop in one call with the same recurrence, stopping threshold and
preconditioner cores, and returns `x, r, w, d, q`, every residual norm and energy
decrement, given `x_exact` every `||u_k - x_exact||_A` (formed as the torch history
forms it, `sqrt(max((x_exact - u_k, r_k), 0))`, without changing any other output
bit), the iteration count and a status. The histories are logged as the torch loop
logs them (the errors through `log_iteration(error=GivenNorm(...))`) and the final
`CGState` goes through the same `_build_result`. The plan holds int32 indices:
`pcg_plan` narrows an int64 matrix once with `compact_csr_indices` (a no-op after
placement narrowed it) and a matrix whose indices do not fit is refused like any other refusal on the native
contract. `deflated_pcg()` passes a `deflation.DeflatedOperator(A, deflation)` (a callable `P A v`
for the torch loop) instead of a bare closure, so `pcg_plan` can read the CSR matrix and
the `Deflation` off it: a float64 CSR `A` and float64 `A Z`, `Z` and factor on
the matrix's device plan natively, and the plan carries the deflation. The
loop then forms `q = P (A d)` in the order of `Deflation.project` (SpMV, `c = Z^T q` as
one partial vector per chunk added in chunk order, the forward and backward solves with
the Cholesky factor, `q -= (A Z) c`, and only then `(d, q)`) and `r = b - P (A x0)` for a
given `x0`; without a deflation the fused product is bitwise unchanged, and with one the
result is bitwise the same on any pool size. A callable matrix, a dense `A` or a float32 deflation runs the torch loop, reported as
`TorchLoop(CALLABLE_OPERATOR | CSR_OPERAND | DEFLATION)`: a deflation that is not float64
on the CPU is off the contract, torch designated, never a refusal. `deflated_pcg(loop=...)` takes the same `LoopPolicy` as `pcg` (`tests/native/test_execution_report.py` covers both paths). `tests/native/test_deflated_pcg_parity.py` takes
the torch loop as oracle (equal iteration counts, solution rel 1e-10, histories 1e-12
normwise) for the Identity, Jacobi, IC(0) and Gauss-Seidel AMG preconditioners, an exact
eigenvector basis and a POD basis, with and without `x0`.
Iteration counts equal the torch loop's on every benchmark case (box3d n = 2 744 and
27 000, lap2d n = 10 000 and 40 000); solutions agree to about `1e-15`, and every
history to `1e-15` of its largest entry (the late `x_exact` errors, many orders
smaller, differ entrywise by up to `7e-10` relative, as the torch loop's own do by
`4e-11` between one and six threads). A loop that meets a non-finite `(r, w)`,
`(d, q)` or error raises `NativeLoopUnavailable(NATIVE_NON_FINITE)` on the native contract;
there is no torch rerun. The extension runs its products, dots and vector updates on a pool of
`torch.get_num_threads()` threads: rows split freely, dots sum fixed 4096-entry chunks
in order, so results are bitwise the same on any thread count. It takes every size:
against torch at the same thread count it wins 1.3-3.7x up to lap2d n = 10 000,
1.4-1.6x at lap2d n = 40 000 on four to six threads, and is at parity at box3d
n = 27 000 (0.92-1.24x across one to six threads).

Narrowing is memoized per matrix object (`tensor_memo`, cleared by
`fresh_memos()`), so `native.csr_operand` and every other `compact_csr_indices` caller
share one int32 view of an int64 matrix; callers holding a matrix long should still narrow
once at their load boundary.

System-matrix index width: `_place_on_device` narrows a CSR system matrix to
int32 indices (`utils.csr_index.compact_csr_indices`, a shared leaf so
`torchalg.base` need not import `torchalg.sparse`) before moving it, so a
host-to-device copy carries half the index bytes, and `_prepare_operator` (module function
`matvec_operator`, shared with `BatchedPCGSolver`) applies it through those indices (its own narrowing is then a no-op): the CPU
sparse BLAS works on 32-bit indices and otherwise narrows them on every
product. The narrowed
tensor shares the values and is local to the solve; the caller's matrix is
unchanged. A matrix that requires grad, a dense or COO matrix, and a matvec
callable are not touched.

Sparse AMG keeps its existing greedy and compatible-relaxation coarsening
algorithms as correctness baselines. Any tensor-parallel coarsening path is
a separate algorithm and strategy, not an alternate implementation expected
to reproduce the baseline's aggregate assignments.
