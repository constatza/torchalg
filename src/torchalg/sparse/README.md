# Sparse implementation

`torchalg.sparse` contains the CSR-specific implementation tree. Dense
`torchalg` modules must not import from it; callers select a dense or sparse
algorithm based on the matrix representation they already own.

- `kernels/` provides reusable sparse primitives such as diagonal extraction,
  Galerkin formation, graph operations, and triangular solves.
- `preconditioners/` contains complete sparse algorithms, including AMG,
  IC(0), ICholesky, ILU, and Jacobi implementations. POD has no sparse
  sibling: `torchalg.preconditioners.implementations.pod.PODCoarseningStrategy`
  takes a CSR matrix directly, since its basis and coarse matrix are dense.
  Every sparse AMG preset (`vcycle_amg`, `wcycle_amg`, `AdaptiveSAPreconditioner`,
  `BootstrapAMGPreconditioner`, `BootCMatchPreconditioner`) is constructed from
  configuration alone and bound to a CSR matrix by `.setup(A)`. BootCMatch's
  literature options and measured defaults are described once, for both trees, in
  `torchalg/preconditioners/README.md`.
- Device-specific implementations are chosen by per-operation registries keyed
  by device type (`kernels.triangular.TRIANGULAR_SOLVER_BY_DEVICE`,
  `LEVEL_SCHEDULER_BY_DEVICE`), never by device checks at call sites.
- Each node's native or torch path is fixed by its place in the operation hierarchy
  (`torchalg/README.md`, "Native and torch paths"), not by the preconditioner. The sparse
  tree's leaves: the triangular substitutions, the Gauss-Seidel sweeps inside a cycle (symmetric
  and forward/backward, one column or a block), the weighted-Jacobi levels inside a cycle, the
  transfers and the coarse apply are native on the contract (float64 CPU CSR); the Jacobi prepare,
  the coarse factorization and the LS greedy are torch. The smoother's own `smooth` outside a
  cycle is native for any host float64 shape of symmetric and block Gauss-Seidel (a `k > 1`
  block is one block sweep) and raises `NativeLoopUnavailable(OPERAND_OFF_PREPARED)` on an
  operand off the prepared host float64 matrix; the forward/backward smoother called directly
  runs the torch triangular solves, its native sweeps exist only inside a compiled cycle.
- Every public sparse preconditioner, smoother and coarsening documents its cost, per
  phase, in a `Cost:` docstring section; the convention and the analysis method are in
  `docs/implementations/cost-model.md`, and the formulas are generated into
  `docs/implementations/cost-preconditioners.md` and `cost-kernels.md`.

Re-run the opt-in experiments in `benchmarks/sparse_dense/` when a device,
PyTorch version, or matrix family changes materially.

## Triangular solve preparation

`kernels.triangular.prepare_triangular_solve(matrix, direction)` returns the exact
substitution registered for the matrix's device type in
`TRIANGULAR_SOLVER_BY_DEVICE`, the single place that maps devices to
implementations; callers never branch on the device, and `solve` never consults
it. Both implementations expose `solve(target)` with results equal to rounding:

- `LibraryTriangularSolve`: one `torch.triangular_solve` call on the CSR triangle
  (MKL on CPU, cuSPARSE `SpSV` on CUDA). Registered for `"cuda"`, and for `"cpu"`
  when the operand is float32; used when no pivot is within
  `diagonal_tol` of zero (checked once at setup). At n = 10000 (5-point Laplacian, 199 dependency
  levels) an IC(0) apply takes 0.28 ms against 14.7 ms level-scheduled. The library call
  does not take a tracked operand, so a target or triangle that requires grad (off the
  supported contract: autograd is unsupported) is solved by the level-scheduled torch
  solve (`_level_scheduled`). It is built on the first such call and kept as a
  submodule (its schedule is an `O(n + nnz)` host recurrence), except when the triangle
  itself requires grad: that solve captures the triangle's values at construction, so it
  is then rebuilt per call. The triangle's `crow_indices` take the operand's
  `col_indices` dtype, so an int32 operand stays int32 end to end (MKL then does not
  narrow int64 indices on every call).
- `NativeTriangularSolve(LibraryTriangularSolve)`: the `"cpu"` entry for a float64
  operand. It overrides only the library call: `_hold` stores a
  validated copy of the triangle in the Rust extension (`utils.native.triangular_solver`,
  `u32` indices when they fit), and `solve` runs one sequential faer substitution over
  all `k` columns (CSR read as CSC, so the transpose solves apply with no copy; the
  diagonal is last per row of a lower triangle and first per row of an upper one, which
  the extension checks). A `solve` target off the host or float64 raises
  `NativeLoopUnavailable(OPERAND_OFF_PREPARED)`. Equal to MKL to rounding (rel <= 1e-12). Inside the native PCG
  loop at more than one thread, a triangle whose dependency levels average at least 4096
  rows substitutes level by level, rows of a level in parallel, bitwise equal to faer.
  `with_identity_rows` (which rebuilds the copy) is inherited. `.to()` rebuilds the
  copy for the moved triangle or drops it; `copy`/`deepcopy` of the handle share it.
  The copy does not pickle: pickling drops it and a load rebuilds it, as `.to()` does.
  `native_copy` exposes that handle; `export_copy()` is what the native PCG loop reads: the
  handle, or for a host triangle without one (float32) a float64 widening built once and
  cached until the next move. `PreparedTriangularPair.native_pcg_preconditioner()` hands
  both halves' `export_copy()` to the native PCG loop (`torchalg._native_pcg`), and IC(0),
  ILU(0) and incomplete Cholesky export through it; sparse Jacobi exports its `inv_diag`,
  widened to float64 when it is float32.
- `PreparedTriangularSolve`: level-scheduled substitution, the default for every
  unregistered device type. It handles zero pivots (row frozen to the target)
  and `active` masks. It is launch-bound (about 13 eager ops per dependency
  level). ROCm reports as `"cuda"` and is unsupported: its library solve faults
  on the second call (gfx1030, rocm7.2).

Both also expose `with_identity_rows(frozen)`: the same substitution with the `frozen`
rows replaced by identity rows (each solves to its target). The library triangle keeps
its pattern, with explicit zeros on the frozen rows' off-diagonals and a unit diagonal,
and shares its index arrays; the level-scheduled solve only widens its zero-pivot
freeze, which is the same row. Neither sorts, rebuilds or analyses anything, so a
caller whose mask changes every call pays one `O(nnz)` value pass.

`PreparedTriangularPair` keeps the factor pair as its canonical state and
re-resolves both halves through the registry when `.to()` moves it to another
device type, so a preconditioner set up on the CPU and moved to a GPU uses the
GPU's implementation.

The sparse IC(0), ILU(0) and ICholesky preconditioners hold one `Prepared | None` field,
`_prepared`: the factor (`operator`, the only persistent buffer, state-dict key
`_prepared.operator`) and the `PreparedTriangularPair` applying it, assigned together after
a successful `setup`. `PreparedTriangularMixin` gives all three `is_ready`, the narrowed
`_state()` that `apply` reads and `native_pcg_preconditioner()`.

Level scheduling is structural preprocessing, dispatched the same way through
`LEVEL_SCHEDULER_BY_DEVICE`: CPU uses a linear native-integer recurrence; every
other device the default wavefront traversal with reverse adjacency, so each
dependency edge is processed once without per-row device scalar reads.

Sparse IC(0) setup is dispatched through `IC0_FACTORS_BY_DEVICE` (`preconditioners/ic0.py`).
On the CPU, float64 values (`utils.native.eligible`, applied by the
`utils.native.unless_eligible` decorator every registry `"cpu"` kernel carries: prepare-time
dispatch by operand dtype, because float32 has only the torch kernel; `loop=LoopPolicy.NATIVE`
raises for such solves and `loop=LoopPolicy.TORCH` selects the loop only, not the kernels
inside preconditioners) run the Rust extension, which analyzes and factors in one sequential pass over the rows (ascending-`k`
dot products, sequential diagonal accumulator) and returns `L` and the structure and
permutation of `L.T` at the torch path's index width; the result equals the torch path's
to rounding (about 1e-16 relative). Float32 and accelerators keep
the level-scheduled torch loop below, which stays the oracle. Both paths raise the same
`ValueError` for a non-positive pivot, naming the first row in forward dependency-level
order (the native `IC0Breakdown(row, pivot)` is re-raised through one shared message
builder). The native path builds no `IC0Pattern`; the preconditioner keeps whatever
pattern it holds for a later torch setup, which checks `matches` before reusing it.

Sparse ILU(0) setup is dispatched the same way through `ILU0_FACTORS_BY_DEVICE`
(`preconditioners/ilu.py`). On the CPU, float64 values run the Rust
extension, which factors the matrix's full stored pattern (explicit zeros included) in one
sequential pass (row-wise elimination through a column-to-position scratch array) and returns
the combined factor's values with the unit-lower and upper triangles, all at the torch path's
index width; values equal the torch path's to rounding (about 1e-16 relative). A row without a
stored diagonal raises `ValueError` on both paths. Float32 and accelerators keep the
torch loop as the oracle; the native path builds no `ILU0Pattern` and passes the held one through.

Sparse IC(0), ICholesky, and ILU preconditioners materialize their lower/upper
factors and prepare both substitutions during `setup()`. Their repeated
`apply()` path performs only the two numerical triangular solves and accepts
vector or matrix right-hand sides directly. The cached transpose or split
factors add `O(nnz)` storage in exchange for removing structural work from
every solver iteration.

### Pattern analysis and reuse (IC(0), ILU(0))

Everything IC(0) derives from the sparsity pattern alone - the forward level schedule,
the storage position of every `L[i,k]`/`L[j,k]` product, the diagonal positions and the
transpose permutation of `L` - is computed once by `analyze_ic0(A)` into a frozen
`IC0Pattern` (`preconditioners/_ic0_pattern.py`). `sparse_ic0(A, pattern)` then only
gathers by those positions, so its numeric loop makes no `searchsorted` and no host
read except one breakdown check after the last level (per-level pivots are collected and
tested together; the error still names the first failing row in level order, because
pivots after a breakdown turn `-inf` or `nan` but are concatenated after it); the
factor's input values are gathered by the integer `pattern.lower_positions`, not the
boolean mask, so the gather needs no `nonzero` host sync on an accelerator; each step
writes its positions in place; `pattern=None` analyzes internally for
one-off use. The pattern is the stored lower-triangle entries whose value is not zero
(`|value| > 0`, so zero and NaN drop out; any other value is pattern and there is no drop
tolerance), and `pattern.matches(A)` compares
`crow`, `col` and that non-zero mask in one O(nnz) pass, so an entry turning zero or
non-zero is never silently reused. The numeric loop masks the gathered `L[j,k]`/`U[k,j]`
with `torch.where(found, values[pos], 0)` for positions outside the pattern (they index
storage 0), so an `inf`/`nan` stored there never leaks in as `inf * 0`.

The structural index arrays that only locate storage (`row`, `lower_crow`, `lower_col`,
`upper_crow`, `upper_col`, `transpose_perm`) are held as int32 when `max(n, nnz)` fits
(`INT32_INDEX_LIMIT`), int64 otherwise, halving them: 1.32 -> 0.69 MB (lap2d n = 10 000),
5.30 -> 2.75 MB (n = 40 000), 1.42 -> 0.74 MB (box3d n = 2 744), against 0.4 MB of matrix
values at n = 10 000. The factor `L` and `L.T` share them, so the solves run on int32 CSR.
The per-step gather positions stay int64 (int32 advanced-index gathers measured 10-40%
slower) and dominate the rest of the pattern's memory, so they bound further savings. The
reuse key `crow`/`col` are copies owned by the pattern (4 bytes per stored entry and per
row with int32 indices, 8 with int64, on top of the arrays above), so a later in-place edit
of the matrix's own indices cannot alias the key; `matches` also rejects a matrix whose
index dtypes differ from the analyzed one.

Reuse is instance-held and content-keyed, never memoized by `id()` or in a module-level
cache: a new matrix object with the same pattern would miss such a cache, and an in-place
mutation would hit it stale. Because the key holds copies of `crow`/`col`, an in-place edit
of the matrix's indices (or values mask) after `setup` makes `matches` false and the next
`setup` re-analyzes. `IC0Preconditioner` keeps the pattern of its last
`setup`; the next `setup` reuses it when `matches` is true and re-analyzes otherwise,
then factorizes, builds the `PreparedTriangularPair` (its transpose is a gather by
`transpose_perm`, not a COO round trip) and assigns all state only after every step
succeeded.

ILU(0) follows the same lifecycle with its own pattern: `analyze_ilu0(A)` returns a
frozen `ILU0Pattern` (`preconditioners/_ilu0_pattern.py`) holding the forward schedule's
elimination steps (storage positions of every `L[i,k]`/`U[k,j]` product, found masks, L-side
flags, positions of `U[j,j]`) and the structure-only split of the combined factor into the
unit-lower and upper triangles (`lower_source`, `upper_source` gather positions). ILU(0)'s
pattern is `A`'s own stored structure, with no zero mask, so `pattern.matches(A)` compares
`crow`, `col` and the index dtypes only (a stored zero stays in the pattern).
`sparse_ilu0(A, pattern)` keeps the exact numeric loop (padded gather; in-place writes into a private copy of the
values), so factor values are bit-identical; its numeric phase
makes no `lookup` call and no host read. `build_sparse_lu_solve_cache(factor, pattern)`
builds both triangles by gathers, with no argsort or boolean-mask indexing. The structural
arrays follow the IC(0) width rule (int32 when `max(n, nnz)` fits, via the shared
`structural_index` of `preconditioners/_pattern_index.py`, which also holds the `lookup` search both analyses use), and the factor's `crow`/`col` use that width too; the per-step
gather positions stay int64. `ILUPreconditioner` holds its pattern and applies the same
reuse and assign-after-success rules as `IC0Preconditioner`. The pattern's level schedule is
consumed only to order the steps: the library triangular solve builds none, so nothing is
passed to `PreparedTriangularSolve` on CPU/CUDA.

## Prepared smoothers

Each smoother declares a `placement` (`Placement`): `JacobiSmoother` and
`MulticolorGaussSeidelSmoother` are `SPMV_BOUND`, `GaussSeidelSmoother`,
`BlockGaussSeidelSmoother` and `GaussSeidelMemo` are `SEQUENTIAL_SWEEP`. Cycles expose the
smoother's, and the AMG/BootCMatch preconditioners take their device placement from it, so a
Jacobi-smoothed sparse AMG is placed like an SpMV and a Gauss-Seidel-smoothed one stays on the
CPU.

A sparse smoother object holds only configuration; `prepare(A)` does every
matrix-dependent one-off computation and returns the object that sweeps, so
`apply()` never estimates, schedules or factors anything.

- `JacobiSmoother.prepare(A)` extracts the diagonal once and resolves the
  damping eagerly (`nominal / rho(D^-1 A)` from a fixed-seed Arnoldi estimate,
  `nominal` 1 by default and 4/3 (`SMOOTHING_NOMINAL`) in `vcycle_amg`/`wcycle_amg`,
  or the explicit override); the prepared object holds `omega / diag` with a zero
  step for near-zero diagonals. `smooth` is `x + diag_inv * (rhs - A @ x)`
  with no clone; `smooth_from_zero` skips the first `A @ 0`. Both accept a
  vector `(n,)` or a block `(n, k)`.
- `GaussSeidelSmoother.prepare(A)` returns a prepared symmetric Gauss-Seidel
  (`_gauss_seidel.prepare_csr_gauss_seidel`, resolved per device by
  `GAUSS_SEIDEL_BY_DEVICE`) at every size; there is no dense-backed format. On the CPU a
  float64 matrix gets `NativeSymmetricGaussSeidel`: the extension holds a
  validated copy of `A` (a pickle stores `A` and its products; a load prepares again
  through the registry) and runs every sweep of a single-column `smooth` call in one
  call, row by row over `A` itself. A block of `k > 1` columns is one native block sweep
  that reads each row's entries once for all columns (column `j` bitwise the one-column
  sweep); under a `rows=` mask the columns sweep one at a time. An operand off
  the host or not float64 raises `NativeLoopUnavailable(OPERAND_OFF_PREPARED)`. Each row reads one half-row product off the previous sweep (the
  backward sweep's `U` row product is the next forward sweep's, the forward sweep's `L`
  row product the backward sweep's), so an iteration streams every stored entry once,
  like the two torch solves. Inside a native cycle or PCG loop at more than one thread,
  a matrix whose forward and backward dependency levels both average at least 2048 rows
  sweeps level by level, rows of a level in parallel, bitwise equal to the row sweep;
  standalone `smooth` calls stay row by row. It matches the torch sweeps to rounding (about 1e-16) for
  both `SweepProducts`, masks and zero pivots, and its setups build the same hierarchies
  and PCG iteration counts (`tests/native/test_gauss_seidel_hierarchy.py`), though not
  bit-identical values. Measured against the torch sweeps on faer solves: prepare 8 to 35
  times faster (2.6 against 20.5 ms at box3d n = 27 000), one iteration 2.9 times faster
  at lap2d n = 484 and 1.2 times at box3d n = 2 744, at parity from n = 10 000, where both
  are bound by streaming `A` once per iteration on one thread. `residual` stays the torch
  SpMV on the int32-compacted `A`, which is multithreaded. Either kind moves (`.to()`, through
  `moved_to`) by preparing its matrix again through `GAUSS_SEIDEL_BY_DEVICE` on the
  target: a CPU float64 hierarchy moved to CUDA or to float32 gets the torch sweeps, and a
  torch-sweep level moved back to the CPU in float64 gets the native ones. Everything below describes those
  torch sweeps (`PreparedSymmetricGaussSeidel`), which every other device uses.
  Preparation compacts `A` to int32 indices once,
  splits it into strict-upper and strict-lower CSR triangles and prepares `D + L` and
  `D + U` with `kernels.triangular.prepare_triangular_solve` from the compacted matrix,
  so the substitution is the vendor solve registered for the device
  (`TRIANGULAR_SOLVER_BY_DEVICE`: faer on CPU, cuSPARSE on CUDA) with launches independent
  of the dependency depth, and MKL never narrows int64 triangle indices per call (161 to
  137 us per solve at lap2d n = 10 000). The caller chooses how a sweep gets its
  strict-triangle products (`SweepProducts`). The solve-time smoother takes
  `FROM_SOLVES`: when every pivot is nonzero the solves satisfy their systems, so the
  strict products come from them: the backward target is `U x_old + D x_f` and the next
  forward sweep's `U x_b` is `t_b - D x_b`. `smooth` therefore applies `U` once per call
  and `smooth_from_zero` (backward target `D x_f`) no strict product at all; results
  equal the explicit sweep to rounding (1e-16). Setup stages (`GaussSeidelMemo`:
  compatible relaxation, adaptive and bootstrap test-vector relaxation and setup cycles)
  take `EXPLICIT` and apply `L` and `U` every sweep, because coarsening and fitting
  amplify that rounding to 1e-10 in the hierarchy; explicit products keep every setup
  bit-identical to the textbook sweep. A matrix with a zero pivot gets the
  level-scheduled `PreparedTriangularSolve`, which freezes that row to the sweep's
  target; the freeze breaks both identities, so its sweeps apply `L` and `U` explicitly
  whatever the caller chose. `smooth(..., rows=)` (PyAMG's indexed sweep, used
  only by adaptive SA's general setup stage; compatible relaxation sweeps unmasked) also
  sweeps triangles with every inactive or zero-pivot row replaced by an identity row, and
  solves for the target `current` on the inactive rows, as the dense
  `_relaxation._prepare_sweep` does. The mask comes from the iterate (the nonzero rows of
  a prolongated candidate), so it changes every call and a per-mask cache would never
  hit; each call derives both solves from the prepared ones with `with_identity_rows`
  instead of building new triangles (a masked call on box3d n = 27 000 at 2 steps:
  6.6 ms against 65 ms rebuilding the triangles and 35 ms level-scheduled). Both `smooth` and `smooth_from_zero` accept a
  vector `(n,)` or a block `(n, k)`. Adaptive SA, bootstrap AMG and BootCMatch build
  identical hierarchies with identical PCG iteration counts on the `benchmarks/cases.py`
  cases.
- Every prepared smoother also implements `residual(rhs, x) = rhs - A x`, and the
  V- and W-cycles form level residuals through it, so the operator each level
  multiplies by is the one `prepare` stored (every prepared smoother of both trees
  implements it through `multigrid.residual.level_residual`). Sparse prepared smoothers and
  `SparseTransferOperator` store their CSR operators with int32 indices
  (`utils.csr_index.compact_csr_indices`): PyTorch's CPU sparse BLAS narrows
  int64 indices on every product, so narrowing once at setup makes SpMV
  1.5-2.5x faster and the AMG V-cycles 1.2-1.8x faster, bit-identical.
- `MulticolorGaussSeidelSmoother.prepare(A)` colours the pattern of `A + A^T` greedily
  (`native.greedy_coloring`: rows in ascending order, each the smallest colour its
  neighbours leave free; Saad 2003 §3.3.3 Alg. 3.6, §12.4) and returns symmetric
  Gauss-Seidel in colour order (Adams 2001): a forward sweep visits the colour classes in
  ascending colour, the backward sweep in descending colour, and the rows of one class,
  which never read each other, update at once. A different linear operator from
  `GaussSeidelSmoother` (red-black on a 5-point grid), so cycles and iteration counts
  differ. On the CPU a float64 matrix gets `NativeSymmetricGaussSeidel` with
  `order=native.SweepOrder.MULTICOLOR` (a `StrEnum` whose values are the strings the
  extension takes; `prepare_csr_gauss_seidel` accepts either the member or its string and
  converts once, and `_prepare_torch` matches the order to its torch sweeps; the torch fallback sweeps with `multigrid.multicolor`'s `ColorClass` and
  `multicolor_sweeps`, shared with the dense tree): the extension stores each row's entries by colour (a counting
  sort per row) and runs each class as one parallel level over `torch.get_num_threads()`
  threads when some class exceeds 512 rows (`levels::splits`), else row by row in the
  same order (classes that narrow were measured 8x slower with the atomic copies, on
  30-70 colour coarse levels); either way bitwise equal across pool sizes. Other
  operands get the torch sweeps `PreparedMulticolorGaussSeidel` (two row slices per
  class), equal to rounding. A native cycle exports multicolour levels (each
  `MultigridLevel` carries its order). Measured at 4 threads it is no preset's default:
  its sweeps beat serial Gauss-Seidel's (box3d n = 27 000 SA solve 10.2 against 15.7 ms),
  but colouring and the sorted copy cost about 12 ms per prepare at that size against
  1.3 ms, paid twice per level (the smoother and the native cycle each prepare), so
  setup plus solve lost to serial Gauss-Seidel and to weighted Jacobi on lap2d
  n = 20k/40k and box3d n = 5k/27k, and bootstrap AMG took more PCG iterations with it.
- `BlockGaussSeidelSmoother.prepare_blocks(A, b)` relaxes one node block of `b` dofs at
  a time, PyAMG's SA default (`block_gauss_seidel`): `x_I = D_I^+ (rhs_I - sum_{J != I}
  A_IJ x_J)`, `D_I^+` the block's pseudo-inverse at PyAMG's cutoff (`BLOCK_PINV_RTOL`,
  `1e6 eps` in float64), so a singular block (an aggregate leaving a candidate column
  zero) relaxes in its range. That is pointwise Gauss-Seidel on `M = D^+ A` with identity
  diagonal blocks and right-hand side `D^+ rhs` (`multigrid.block_relaxation`), so
  `prepare_blocks` forms `M` as one CSR product of the block diagonal of `D^+` with the
  off-block part of `A`, plus `I`, sorts each row's columns, and prepares
  `GaussSeidelSmoother`'s sweeps on it (native on the CPU); `residual` multiplies by
  `A`. `prepare_hierarchy` passes each level's `block_size` (1 on a scalar fine level,
  the candidate count on SA and aSA coarse levels); `b = 1` and `prepare(A)` are
  `GaussSeidelSmoother`'s sweeps. A float64 CPU block level exports into the native cycle
  (`native.LevelBlockGaussSeidel`: `A` for the residual, the flat `D^+` blocks and the CSR
  `M` with the sweeps' order and pivot tolerance): the extension scales the level's
  right-hand side per node into the level residual vector, which is dead until the next
  residual product, then runs the same sweeps as `NativeSymmetricGaussSeidel`; the
  hierarchy is `Compiled`, not `Refused`. It is no preset's default. Measured at 4
  threads on lap2d n = 10k-100k, box3d n = 27k-97k, a rotated anisotropy and a coefficient
  jump (n = 40k/100k), SA with candidates `[1, x, y(, z)]` took as many PCG steps as
  pointwise Gauss-Seidel except one fewer on the jump (7 against 8, 8 against 9), and
  `prepare_blocks` added 5-35 % to setup, so setup plus solve lost on every case under the
  torch cycle (jump n = 100k: 0.531 against 0.425 s).
  As aSA's solve smoother (three candidates) it took the same steps everywhere and
  solved 10-45 % slower.
- `multigrid.multiplicative.MultiplicativeComposite(components, order)` is a fixed linear preconditioner
  over already-built preconditioners that expose `cycle_form()` (`multigrid.protocols.ExposesCycleForm`,
  for instance `AMGPreconditioner`). It deep copies the components, so it owns them and one
  component given to two composites is two states. On the native contract each component must
  compile to a single-hierarchy cycle (an SA V-cycle, a coarse-only POD projection): a
  `BootCMatchPreconditioner` or another composite compiles to a composite handle, which
  `compile_native_composite` refuses (it takes `native.Multigrid` handles only), so such a
  component makes `apply` raise `NativeLoopUnavailable`. `setup(A)` clears the bound state, sets every
  component up on `A` and decides the form with `multigrid.multiplicative.composite_form`, compiling
  through `compile_composite` and the read-only device registry `COMPOSITE_EXPORT_BY_DEVICE` (filled by
  `register_composite_export`; the AMG package `__init__` registers `"cpu"` ->
  `_native_cycle.compile_native_composite`, a device with none is `Refused`) when all components are
  `Compiled`; a failure part way leaves the composite not ready. `BootCMatchPreconditioner` compiles
  through the same `compile_composite`. `apply` is the compiled composite, else `multiplicative_sweep`
  over the components' `apply`. A `Refused` component refuses the whole composite, and `apply` on a
  float64 CPU residual then raises `NativeLoopUnavailable` (`NO_EXPORT`): the torch sweep is no
  fallback on the native contract. Construction refuses an empty tuple and any component that
  requires flexible CG. It sits in the tree-neutral `multigrid` package so dense and sparse
  preconditioners (a coarse-only POD projection after an AMG) combine through the registry. It is an
  `nn.Module` like `BootCMatchComposite`: the matrix is a buffer, `nn.Module` components are
  submodules, a device or dtype move decides the form again over the moved components, and a
  pickle load does the same (`__setstate__`). Its `placement` is `SEQUENTIAL_SWEEP` when any
  component's is, else `SPMV_BOUND`.
- Every `VCycle` and `WCycle` decides its `CycleForm` once, at `prepare`, however it was
  built: `vcycle_amg`, `wcycle_amg`, the prebuilt presets' `_presets.prebuilt_cycle`
  (adaptive SA, bootstrap AMG, BootCMatch), POD two-grid, or a hand-built
  `AMGPreconditioner`/`VCycle` with a custom `CoarseningStrategy`. The default export,
  `multigrid.cycle.export_registered`, decides the native contract itself, with the
  predicate the native PCG loops use (`utils.native.native_contract` on the finest matrix:
  float64 CPU CSR), and only then looks the device type up in
  `multigrid.cycle.CYCLE_EXPORT_BY_DEVICE`, whose entries only compile (`Compiled`) or
  refuse (`Refused`); the package `__init__` calls `register_cycle_export("cpu",
  _native_cycle.compile_native_cycle)` (the registry is a read-only `MappingProxyType`; every
  smoother it compiles lives here, so importing one registers it), and no preset wires it
  separately. The compiler maps `VGamma.corrections` / `WGamma.corrections` to the native gamma. `prepare_hierarchy` returns `PreparedLevels`, and
  `PreparedLevels.exported(form)` is the only way to the `PreparedHierarchy` a cycle
  applies (it holds the `PreparedLevels` and the form; a direct construction raises), so
  no hierarchy reaches a solve without a form. The form is a closed sum:
  `Compiled(NativeCycle)`, `TorchCycle` (off the native contract, and the setup-time
  cycles, which pass `keep_torch_cycle` so setup stays bitwise the torch cycle's) or
  `Refused` (on the contract, but no compiler is registered for the device, a level or the
  coarse solve has no native form, or the hierarchy was compiled for another cycle
  shape). The refusal belongs to the levels: `prepare` keeps a `Refused` hierarchy
  rather than exporting it again, and `compile_native_cycle` checks every level
  (`utils.native.csr_fits`) before it narrows an index or copies anything, so refusing
  costs one pass over the level kinds. On the contract it narrows each level CSR once and
  copies the whole prepared hierarchy into the extension
  (`NativeCycle`, `utils.native._multigrid`) when every level exports: float64 CSR level
  matrices and transfers whose indices fit 32 bits (`utils.native.csr_operand`
  narrows int64) or a float64 dense basis transfer (`DenseTransferOperator`, POD2G), the
  native Gauss-Seidel, the forward/backward Gauss-Seidel
  (`PreparedForwardBackwardGaussSeidel`, TOMS 2018: forward sweeps pre-smoothing from zero,
  backward sweeps post-smoothing, the direction bound to the cycle's pre/post role as the
  torch smoother binds it) or the weighted-Jacobi smoother (`multigrid.jacobi.PreparedJacobi`, the class the dense tree uses too: its matrix and
  `omega / diag`) or block Gauss-Seidel (`PreparedBlockGaussSeidel` over native sweeps), and the dense LU or
  (pseudo-)inverse coarse solve. BootCMatch compiles each
  hierarchy of its composite, then the composite over them
  (`_native_cycle.compile_native_composite`, a `NativeCycle` over the `MultigridComposite` handle, `utils.native.multigrid_composite`):
  one extension call sweeps the cycles in `composite_order`, each on `r - A x` with its
  own `A` copy, the first visit on `r` itself (the torch path's product on the zero
  iterate gives those values exactly). Its `cycle_form()` is `Compiled(NativeCycle)`
  only when every hierarchy compiled (V- or K-cycle); one `Refused` hierarchy (a user smoother
  with no native form) makes the
  composite `Refused`, never half native; otherwise it is the hierarchies' `TorchCycle`.
  Its setup, which applies its own composite, runs a separate cycle built with
  `keep_torch_cycle` (`BootCMatchBackend.setup_export`; the solve cycle then `prepare`s the returned
  hierarchies), so the hierarchies are bitwise the torch path's for any number of them
  and only the solve-time composite is native. `apply` then runs one extension call per
  float64 `(n,)` column or `(n, k)` block; a block runs one k-wide
  cycle that reads every level matrix, sweep, transfer and coarse factor once for all
  columns (column groups of 8 on stack accumulators), with column `j` bitwise the
  one-column cycle of `rhs[:, j]` at any pool size (`Hierarchy::apply_block_into`).
  A float32 operand into a compiled float64 hierarchy raises
  `NativeLoopUnavailable(OPERAND_OFF_PREPARED)`: a hierarchy prepared from a float32 matrix
  runs the torch cycle; autograd: unsupported (raises
  `AutogradUnsupported` at setup and solve). A `Refused` hierarchy has no silent torch
  cycle on the contract: an apply to a float64 CPU right-hand side (a direct `apply`, FCG,
  a forced torch loop) raises `NativeLoopUnavailable(NO_EXPORT)`, as does a native PCG
  plan; other right-hand sides run the torch cycle. Each level piece's native exporter lives in `NATIVE_SMOOTHER_BY_TYPE`,
  `NATIVE_TRANSFER_BY_TYPE` or `NATIVE_COARSE_BY_TYPE` (`amg/_native_cycle.py`, read-only maps
  keyed on the exact prepared type, consulted at prepare time); a type outside them refuses the cycle. `KCycle` compiles through the same
  default export (`CycleShape` gamma `KCycleGamma(threshold)`, one of the closed `VGamma | WGamma |
  KCycleGamma` the compiler matches exhaustively; `Gamma::K` in
  `multigrid/mod.rs`): below every intermediate level the inner flexible-CG steps keep the
  torch scalar expressions and early-stop test, so one apply equals the torch K-cycle to
  rounding; being nonlinear in its input, a block runs column by column (column `j`
  bitwise the one-column apply; the inner dots and norms reuse a partials buffer kept in
  `KrylovWork`), and the solver that pairs with it is flexible CG: `AMGPreconditioner`
  derives `requires_flexible_cg` from the `KCycle`, and `pcg()`, `PCGSolver` and
  `BatchedPCGSolver` raise `ValueError` for it, native or torch. A
  torch reference passes `export=keep_torch_cycle`. A
  `TorchCycle` preconditioner set up off the contract (float32, another device) used in an
  on-contract solve raises
  `NativeLoopUnavailable(PRECONDITIONER_OFF_CONTRACT)`. The native cycle is a literal port: the Gauss-Seidel levels
  run the very sweep core `NativeSymmetricGaussSeidel` calls, a Jacobi sweep is
  `PreparedJacobi.smooth`'s `x + scale * (rhs - A x)` (from zero first `scale * rhs`),
  and residuals, transfers (CSR rows in storage order, torch does not sort them, a row of
  24 or more entries over four interleaved partial sums; a dense basis row by row, `Phi^T`
  kept as its own row-major copy) and LAPACK's row swaps and LU substitutions (in
  128-column blocks, each block's later rows split over the pool) or the inverse product
  keep the torch operand order, so one apply matches the torch cycle to
  rel <= 1e-12 (measured <= 3.4e-15) with identical PCG and flexible-CG iteration counts
  (`tests/native/test_multigrid_parity.py`, `test_jacobi_cycle_parity.py`). In-process
  against the torch cycle (3 levels, theta 0.02): V 1.13x and W 1.19x at lap2d
  n = 10 000, V 1.28x and W 1.61x at box3d n = 2 744; Gauss-Seidel smoothed adaptive SA
  and bootstrap AMG 1.22-1.28x, BootCMatch 1.25x at box3d and 1.07x at lap2d (its
  970-row coarse inverse is one single-threaded product). The weighted-Jacobi presets
  (the default of every preset) and POD two-grid export too, so that every AMG solves
  inside the native PCG loop like IC(0): a Jacobi level is products only, the
  extension's CSR row kernel is 1.2-1.5x slower than MKL's, and the gain is the torch
  cycle's launches and passes and the torch PCG loop's 45-60 us per iteration. One apply
  native against torch at lap2d n = 50 176 and 99 856 and box3d n = 64 000, 4 threads:
  aggregation 0.98x, 1.17x and 0.99x (parity within the 5 % run-to-run scatter), POD
  two-grid 1.14-1.19x, BootCMatch V 1.21-1.81x and K 1.37-1.80x. A single-hierarchy preconditioner whose
  cycle compiled also runs inside the native PCG and batched PCG loops: `AMGPreconditioner.native_pcg_preconditioner`
  hands its `cycle_form` to `multigrid.cycle.cycle_export`, which matches the form
  exhaustively and takes the `NativeCycle`'s
  `native_pcg_preconditioner()` (`utils.native.PcgMultigrid`), so a whole PCG solve is
  one extension call; BootCMatch's `cycle_form` hands its `Compiled(NativeCycle)` the
  same way (one apply within rel 1e-12 of the torch composite, identical PCG iterations,
  `tests/native/test_bootcmatch_composite_parity.py`). A move (`.to`) turns every form into
  `Undecided` (`PreparedHierarchy.moved_to`), and so does pickling a `Compiled` one (it pickles as
  `Undecided`); `apply`, `form` and the native loops reject `Undecided`
  (`HierarchyNotPreparedError`), and `AMGPreconditioner` (`_apply`, `__setstate__`) and
  BootCMatch (`_apply`, and `__setstate__` for the sparse class, which then compiles the
  composite again) hand the moved or loaded levels straight back to `cycle.prepare`, which
  decides the form again without rebuilding a level: a placement round trip
  (cpu, cuda, cpu), `.double()` of a float32-moved preconditioner or a pickle load lands
  on the contract compiled. A cycle applies a compiled cycle only of its own gamma and
  smoothing steps (`CycleShape`): for a cycle of another shape the form reads `Refused`.
- `_jacobi_omega.jacobi_spectral_radius` is a pure function of the matrix,
  memoized per matrix object (`utils.weak_cache.tensor_memo`: entries die with
  the matrix, in-place edits invalidate, inference tensors are never cached).
  Prolongation smoothing in coarsening and the Jacobi smoother's `prepare`
  receive only the level matrix, so they share one estimate per level through
  its identity. The memo outlives a setup, so repeated setups of one matrix
  object skip the estimate after the first; a benchmark that times repeated
  setups runs each inside `utils.weak_cache.fresh_memos()`, which clears every
  live `weak_memo`/`tensor_memo` (this one, the cached aggregation build) on entry
  and exit while keeping sharing within the block. Nothing estimates in `apply`.
  BootCMatch (and bootstrap AMG given a Jacobi smoother) estimates
  each distinct level matrix once (a later BootCMatch hierarchy on the same fine
  matrix object reuses the finest estimate). Adaptive setup calls
  `approximate_spectral_radius` itself, outside the memo, with the start vector
  drawn from its shared random stream: its estimates of one matrix start from
  different vectors and differ at the 1e-5 level, so merging them changes the
  hierarchy (iteration counts hold, a one-application result moves by 3e-7 to
  1e-5) and they stay separate.
- Setup algorithms that relax the same level matrices many times (compatible
  relaxation, test-vector relaxation, adaptive trial cycles, bootstrap
  improvement passes) own a `GaussSeidelMemo` and a `TransferOperatorMemo`
  for the duration of one setup run. Each is an identity memo (`*Memo`, not
  prepared state: the prepared objects it hands out are the frozen `Prepared*`
  results), stores its matrices beside them so ids cannot be reused, and is
  created fresh per `adaptive_sa_hierarchy` call or per
  `BootstrapAMGPreconditioner.setup()`, so each distinct level matrix gets its
  Gauss-Seidel prepared once and each prolongation is transposed once.
  `_presets.gs_setup_cycle(stage)` builds the GS V(1,1) setup cycle over a
  stage's smoother. Adaptive SA's general stage prepares its trial hierarchy once per
  candidate and swaps in only the level each nested sub-hierarchy solve refits, so the
  densified coarsest `pinv` is computed once per candidate instead of once per trial
  solve.
- `BAMGCoarsening` takes each fine row's LS candidates (the coarse columns of its
  depth `d + 2` neighborhood, pairs sorted by row then column) from
  `kernels.depth_neighborhood.sparse_ls_candidates`, dispatched through
  `LS_CANDIDATES_BY_DEVICE`. On the CPU one native pass expands only the fine rows
  and keeps only coarse columns, never storing the full neighborhood (box3d n = 27 000,
  6 threads: 22 ms per build against 44 ms for the neighborhood plus 60 ms per filter).
  Elsewhere the torch spec `_torch_ls_candidates` filters the neighborhood:
  `BootstrapAMGPreconditioner.setup()` builds one `weak_memo` of
  `sparse_depth_neighborhood` per setup run and hands it to every `BAMGCoarsening` as
  `neighborhood_of`, so the finest matrix's neighborhood, which depends on `A` alone,
  is built once across the initial and every improvement hierarchy; coarse matrices
  are new per hierarchy and are dropped with their matrix. The memo registers weakly
  with `fresh_memos()`, so it leaves the registry once its setup ends.
  `sparse_depth_neighborhood` itself is a native host kernel on every device: rows
  expand in parallel blocks on the extension's pool (per row a deduplicated frontier
  `depth` times, then a sort and the diagonal dropped), concatenated in row order, so
  the output is the same on any thread count.
- `BAMGCoarsening`'s level product `A V` is computed once per level and shared by the
  test-vector weights, the algebraic distance's LSR correction and the LS fit's LSR
  residual (`product=` on each).
- The LS interpolatory-set greedy (`utils.ls_interpolation.batched_select_interpolatory_set`)
  stays torch on every device: it groups rows into width chunks (`_width_chunks`, a
  dynamic program with one numpy int64 `argmin` per run end). A Rust port that walked
  each row's own candidates changed the chosen sets on box3d n = 1 000 (one-apply
  relative difference 0.14), so it is not used.
- `BAMGCoarsening` resolves every empty-interpolatory-set row at once
  (`_strongest_candidates_sparse`, a searchsorted over the distance matrix's row-major
  keys), so the fallback costs one `nonzero` read and one extra row fit, never a host
  read per row.
- Strength of connection runs native on the CPU for float64 values:
  `STRENGTH_BY_DEVICE` (`sparse_strength_of_connection`), `NODE_STRENGTH_BY_DEVICE`
  (`sparse_node_strength`, one dof per node; blocks stay torch) and
  `STRONG_AGGREGATION_BY_DEVICE` (`sparse_strong_aggregation`, strength fused with the
  native aggregation so the graph is never built; `AggregationCoarsening` with one
  scalar candidate and `TargetDimensionCoarsening` call it; several candidates or dofs per
  node take `sparse_node_strength`, `sparse_standard_aggregation` and
  `fit_candidates_csr`). torch's vectorized `sqrt` is not correctly
  rounded (about 1% of f64 inputs are 1 ulp off), so a strength within an ulp of
  `theta` can flip against the torch path; `tests/native/test_strength_parity.py`
  requires identical hierarchy sizes and PCG iteration counts instead. The tentative
  `P0` is built straight as CSR.
- Standard aggregation walks each node's neighbours in ascending column order, a
  deliberate deviation from PyAMG. Pass 2 attaches a node to its *first*
  already-aggregated neighbour, so the aggregates depend on the order of each row's
  columns. PyAMG aggregates its strength graph as SciPy stores it, and on aSA's coarse
  levels that graph comes out of SciPy sparse products whose columns stay in
  accumulation order: unpatched, PyAMG's level-1 aggregates on Poisson 40^2 differ from
  the sorted ones at 46 nodes, and every coarser operator differs by 16-78 % relative.
  torchalg's products (MKL through torch, faer natively) order columns differently
  again, so only a canonical order makes the result independent of the product
  backend. `sparse_standard_aggregation(order="sorted")` (the default) requires
  ascending columns and rejects any other order; `order="stored"` walks them as stored
  and reproduces PyAMG exactly on SciPy's unsorted graph. With PyAMG patched to sort
  its graph first, multilevel SA, aSA and the CR splitting match PyAMG's discrete
  decisions exactly and its operators within the rounding bound on Poisson 2D 40^2 and
  3D 12^3, a rotated anisotropy and a coefficient jump (`tests/sparse/test_reference_parity.py`).
- PyAMG's SA smooths with `block_gauss_seidel`, one block per node of a multi-candidate
  level's BSR storage, solving with each diagonal block's pseudo-inverse:
  `BlockGaussSeidelSmoother`. On the SA problems with candidates `[1, x, y(, z)]` its
  cycle agrees with PyAMG's default cycle to rounding, with equal PCG iteration counts
  (on the coefficient jump 7, against 9 for the pointwise cycle). PyAMG's `gauss_seidel`,
  aSA's default, relaxes point by point on BSR levels as on CSR ones, so it agrees with
  `GaussSeidelSmoother` to rounding.
- The Galerkin product and prolongation smoothing run native on the CPU for float64 CSR
  operands whose sizes fit 32-bit indices: `GALERKIN_BY_DEVICE`
  (`form_sparse_sparse`) and `SMOOTHED_PROLONGATION_BY_DEVICE`
  (`sparse_smoothed_prolongation`). Both multiply on faer's CSR products, which sum each
  entry in the order torch's products do and sort each row, so the values are those of the
  torch path to rounding (bitwise on the benchmark grids, except adaptive smoothed
  aggregation's prolongation at lap2d n = 10 000, 1e-9 relative). MKL's `A @ P0` leaves
  each row's columns unsorted while its COO conversion marks it coalesced, so the torch
  prolongation rebuilds it as a fresh COO and coalesces (sorts) it before the COO
  subtraction, whose sorted merge would otherwise store a column twice. Both paths store
  each column once, ascending. Both are
  float-greedy (coarse values feed the next level's strength test), so
  `tests/native/test_hierarchy_parity.py` requires identical hierarchy sizes and PCG
  iteration counts on the benchmark grids. Elsewhere `form_sparse_sparse` stays on COO: a
  torch CSR `P.T @ (A @ P)` returns unsorted columns, and sorting them costs what the COO
  path spends.
- The dense coarsest-level inverse (`multigrid.coarse_solve.pseudo_inverse_coarse_solver`)
  uses a Cholesky inverse `X` for a symmetric SPD matrix of dimension
  `>= CHOLESKY_MIN_DIMENSION` when `||A||_F ||X||_F` (an upper bound on `kappa_2`)
  is below `0.1 / (c eps)`, which proves `pinv`'s default `rtol = c eps` would
  truncate no singular value, and `pinv` otherwise, so singular, near-singular,
  indefinite, nonsymmetric and small coarse operators are unchanged. The Cholesky
  inverse measured at least as accurate as `pinv` at every `kappa` (forward error
  2.6e-11 against 3.1e-11 at `kappa = 1e6`, c = 256), so the two differ by rounding.
- `kernels.diagonal.sparse_diagonal` is dispatched through `DIAGONAL_BY_DEVICE`: the CPU
  runs the Rust extension for float64 values (bit-identical to the torch
  path, missing diagonals read `0.0`); the torch path scatters masked values instead of
  boolean-indexing them, and its `repeat_interleave` row-index expansion passes
  `output_size`, so neither reads a count back from the device.
- The compatible-relaxation loop (`hcr_operator`, `cr_rate`, `cr_loop`) is shared with the dense tree in
  `torchalg.multigrid.compatible_relaxation`; the sparse tree supplies only the independent set.
- The compatible-relaxation independent set (`_compatible_relaxation._independent_set_of`)
  weighs each candidate by its fine neighbours plus its CR measure and picks the heaviest
  first, updating weights like a classical AMG first pass ([AD11] Sec. 4.2, Brannick and
  Falgout's Algorithm 3.1 step 3.1f, equal to PyAMG's `cr_helper` at every stage of its `CR`
  loop, given the same relaxed error). It is
  sequential graph work, so it runs in the Rust extension (a weight heap) on every device
  after a host copy of the adjacency, measure and masks. Every CR stage restarts from the
  same initial vector ([AD11] Algorithm 1, "with constant u0").
- The CR rate is the ratio of the last two CR iterates, `||e^nu|| / ||e^(nu-1)||`
  (Brannick and Falgout's eq. 3.3), not the [AD11] eq. 3.4 root `(||e^nu|| / ||e^0||)^(1/nu)`.
  Both tend to the spectral radius of the F-relaxation, but the root keeps the first
  sweeps' transient from the random start: on a symmetrically scaled `D A D` (`D` over
  1e-2..1e2) that transient grows the Euclidean error, the root exceeds one, every point
  turns coarse and setup ends with one level. The last-step ratio coarsens `D A D` and
  keeps or lowers the PCG iterations of Poisson, rotated anisotropy and high-contrast
  diffusion. Neither rate is scale-invariant: the measure stays Euclidean in the given
  unknowns, because the diagonally normalized variants under-coarsen high-contrast
  diffusion (`docs/future-algorithmic-changes.md` §9).
- `BootstrapAMGPreconditioner` implements the [STATUS14]/[AD11] variant of bootstrap
  AMG (compatible relaxation, algebraic distances, LS/LSR interpolation) without the
  multigrid eigensolver (MGE) of [STATUS14] Sec. 4: the dense tree's MGE gave no
  iteration gain at 1.6-1.8x the setup cost, so the sparse tree has no `k_e`. Its
  defaults are a Gauss-Seidel V(1,1) solve cycle ([STATUS14] Table 6) and one
  bootstrap setup cycle (`n_bootstrap_cycles=1`, the `m = 1` case of [STATUS14]
  Sec. 4's `V^m` setup), and each coarser level's test vectors start from the canonical
  restriction `V_C` of the finer ones (Sec. 3-4). The tables run `m = 2`; `m = 1` with the Gauss-Seidel cycle
  measured fewer PCG iterations at lower setup cost on lap2d n = 5 000-40 000 and
  box3d n = 5 000-27 000. The test vectors are drawn uniform on `[0, 1)`, whereas
  [STATUS14] draws them from `N(0, 1)`; this deviation is kept as it is.

## References

- [AD11] Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). An algebraic
  distances measure of AMG strength of connection. arXiv:1106.5990. Compatible-relaxation
  coarsening (Algorithm 1), algebraic distance (eq. 4.3-4.4), LS interpolation (Sec. 4.3).
- [BF10] Brannick, J. J., & Falgout, R. D. (2010). Compatible relaxation and coarsening
  in algebraic multigrid. SIAM J. Sci. Comput. 32(3), 1393-1416. Eq. 3.3, the CR rate;
  Algorithm 3.1, the compatible-relaxation independent set.
- [STATUS14] Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2015). Bootstrap
  algebraic multigrid: status report, open problems, and outlook. Numer. Math. Theor.
  Meth. Appl. 8(1), 112-135. arXiv:1406.1819. The bootstrap setup (Sec. 4), LSR
  (Sec. 3) and Tables 1-6.
- [BAMG11] Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). Bootstrap AMG.
  SIAM J. Sci. Comput. 33(2), 612-632. The bootstrap framework, cited through
  [STATUS14].
