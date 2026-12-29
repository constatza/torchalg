# Benchmarks

This directory contains reproducible, opt-in performance experiments. It is
not part of the `torchalg` runtime package and no benchmark result is treated
as a portable performance guarantee: results vary with hardware, PyTorch,
matrix structure, and dtype.

`sparse_dense/` measures dense and CSR implementations across CPU/CUDA. Its
small cross-format correctness coverage lives in
`tests/integration/sparse_dense/` and runs in the ordinary test suite; timing
and report generation never run as part of pytest.

## Performance suites (pytest)

Two permanent tiers, so a regression or win can be attributed to either level:

- `primitives/` — one operation each (coarse solve, smoothing sweeps, triangular
  solve, Galerkin product, neighborhoods, LS interpolation, spectral estimate, CG
  vector ops).
- `algorithms/` — full preconditioners, each timed as separate `setup`,
  `first_apply`, `apply`, `solve` and `solve_k` phases. The gap between `first_apply`
  and `apply` exposes lazy one-off work. `solve` runs PCG to a tolerance and asserts
  convergence, so it doubles as an end-to-end correctness check. `solve_k` is one fresh
  setup plus PCG on `k` distinct right-hand sides, the amortized cost of a shared
  matrix. `amg_gs` is aggregation AMG with a symmetric Gauss-Seidel smoother; the CSR-only
  `bootcmatch_gs` swaps the same smoother into its Jacobi sibling (`adaptive_sa` and
  `bootstrap` already smooth with Gauss-Seidel by default). These are the cells tracking solve-time Gauss-Seidel and the native
  Gauss-Seidel cycle export. Besides the default ladder, the CSR tree runs
  the large cases of `cases.large_csr_cases` (box3d n = 27 000, lap2d n = 40 000); they
  are marked `slow`, so `-m "benchmark and not slow"` skips them.
  `bench_batched_k.py` times `k` right-hand sides of one CSR matrix four ways: `k` native
  single-column solves, `BatchedPCGSolver` on the whole block, `BatchedPCGSolver` over
  column panels of 4, 8 and 16, and the roofline bound of a native batched loop from the
  traffic model in `batched_k.py`. The default run is the quick subset in its module
  docstring (under a minute: lap2d n = 10 000 and box3d n = 27 000, `k` in {4, 16}, the
  fixed window, 3 rounds); the full sweep without `-k` is opt-in and takes over an hour.
  `python -m benchmarks.algorithms.batched_k --predict` prints the model alone and
  `--report RESULT.json` a session's table.

`tmp/` (git-ignored) holds throwaway `compare_<topic>.py` scripts that put a
baseline and a candidate variant side by side on identical inputs. When a candidate
lands in `src/`, its benchmark moves into `primitives/` or `algorithms/` and the
script is deleted.

```sh
export TORCHALG_BENCH_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
uv run pytest benchmarks -m benchmark                 # whole suite
uv run pytest benchmarks/primitives -m benchmark      # one tier
TORCHALG_BENCH_OUT=before.json uv run pytest benchmarks -m benchmark
python -m benchmarks.compare before.json after.json   # speed-up table
```

### Execution control

Every benchmark session runs under an execution profile (`execution.py`): a thread count
`p` (`TORCHALG_BENCH_THREADS`, required, never detected) and an optional cpu list
(`TORCHALG_BENCH_CPUS`, Linux list syntax `0-3,8`). `ab.py` sets both, plus
`OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS`, for every child it
launches; a hand-run session should export the three library variables too, since each
runtime reads them once at load. The session fixture then applies `torch` inter-op 1 and
intra-op `p` (the native rayon pools follow `torch.get_num_threads()`), imports numpy,
scipy and pyamg, and caps every loaded BLAS/OpenMP copy with `threadpoolctl`.

The cap holds or the run fails with `ExecutionMismatch`; a wrong number is never recorded:

- every `threadpool_info()` pool at most `p`, torch intra-op `p` and inter-op 1, checked at
  start and again at the end of the session;
- each timed call's process CPU time over wall time at most `p + 0.5` (windows under
  0.25 s are recorded, not gated). OS thread counts cannot gate this: a capped child keeps
  one idle pool per runtime (about `5p` threads) yet never runs more than `p` at once, so
  the count is only recorded as `os_threads_peak`;
- placement: a cpu list is applied to every thread (`sched_setaffinity` on Linux,
  `psutil` `cpu_affinity` on Windows) and must read back exactly. macOS has no affinity
  API, so the run records `Unpinned("no affinity API")` and continues. On a hybrid CPU
  (Linux `/sys/devices/cpu_core/cpus`, Windows `GetSystemCpuSetInformation`
  `EfficiencyClass`) a pinned efficiency core is refused; elsewhere `core_kinds` is
  `unknown` (macOS reports only a performance-core count).

The session's result file adds a manifest to `environment` (`machine.py` reads the
platform facts, `None` where unreadable): `requested_p`, the requested and applied
`placement`, `affinity` read back, `core_kinds`, `threadpool_info`, `torch_threads`,
`os_threads_peak`, `parallelism_peak`, `platform`, `cpu_model`, `governor`, `turbo`,
1-minute `load_before`/`load_after` with `contended` (load above `p + 1`), the timed
`torchalg_commit` and `torchalg_dirty` (tracked changes only), `native_build` and
library `versions`.

`bench_batched_k.py` sweeps `threads` in {4, 6}; a session runs only the cells matching its
own `p` and skips the rest.

`compare` also prints, per file, each cell's break-even count against Jacobi: the
smallest `k` for which `setup + k * solve` is no more than Jacobi's on the same matrix,
format, device and dtype (`inf` if its solve is not faster). When both files carry
operation counts it ends with the exact count deltas.

### Operation counts

`TORCHALG_BENCH_COUNT=1` makes the `record` fixture run each measured callable once more,
untimed, after its timed calls, under `cost/recorder.py`, and store the totals on the
measurement's `counts` field. The timing path itself is unchanged. The recorder is a
`TorchDispatchMode` that maps every dispatched ATen op to:

- `flops` (W): `2 * m * k * n` per product (sparse: `2 * nnz` per right-hand side),
  one per output element for elementwise ops, one per input element for reductions (two
  for norms), the textbook leading term for factorizations.
- `bytes` (Q): compulsory traffic of an ideal single-pass kernel, every distinct input
  read once plus every output written once, at the tensors' real value and index widths.
- `launches` (L): dispatched ops that do work; views, aliases, uninitialized allocations
  and sparse wrappers of existing buffers are free.
- `syncs` (S): host synchronisations on an accelerator: explicit scalar reads
  (`HOST_SYNC_OPS`, the set the test-suite `DispatchCounter` counts) plus every op whose
  output shape depends on tensor values (`nonzero`, `masked_select`, `unique`, `bincount`,
  boolean-mask indexing, `repeat_interleave` without `output_size`), whose size the host
  must read back. On CPU those ops do not wait, but the count follows the accelerator.

The counts depend only on the ops dispatched and the shapes seen, so they are exact and
reproducible: any difference between two commits is a difference in the work done.

`cost/report.py` prints the same counts without timing anything, as a Markdown table: every
`algorithms/registry.py` spec of both trees, per phase (`setup`, one steady-state `apply`,
one `pcg_iteration` with its apply included), on seeded `cases.py` matrices (CPU, float64):

```sh
uv run python -m benchmarks.cost.report                       # lap2d-n484 and lap2d-n1024
uv run python -m benchmarks.cost.report --case lap2d-n10000
```

### Commit-versus-commit gate

`ab.py` decides whether a change improves the code:

```sh
uv run python -m benchmarks.ab BASE HEAD --threads P [--cpus LIST] [-k EXPR] [-m MARKERS] \
    [--rounds 3] [--confirm-rounds 6] [--chunk 1] [--threshold 0.05] [--min-time 1e-3] \
    [--no-fail] [--count]
uv run python -m benchmarks.ab main HEAD --threads 4 --cpus 0-3 -k "csr and not slow" --count
```

`--threads` is required and `--cpus` optional; together they are the execution profile
every child runs under (see Execution control).

The model is *the current suite times each ref's source*. Each ref is checked out with
`git worktree add --detach` into a temporary directory (removed afterwards), and the
current checkout's `benchmarks/` suite runs against it with the current interpreter and
`PYTHONPATH=<worktree>/src` prepended; before timing, a subprocess checks that `torchalg`
really imports from that worktree. One suite for both sides means both time identical
cells. A cell an older ref cannot run (missing API, failing assertion) is listed as
missing, and a ref's failing pytest run is reported without aborting the comparison. A ref
whose source lacks a name the suite imports (`v0.5.0` has no `torchalg.multigrid.depth`) can
run no cell: the gate stops before timing, names the side and the import error, and fails.
Use the earliest commit that imports the suite as the base instead.

The selection (`-k`, `-m`, the latter ANDed with `benchmark`) is collected against the head
source, the files that hold it are collected against the base source, and it is split into chunks of `--chunk` benchmarks. Each chunk runs all its
rounds back to back, alternating the refs `ABBA`, before the next chunk starts, so both
refs of a cell are measured seconds to minutes apart. Whole-suite runs of identical code
drifted 7-15 % apart on a shared, loaded machine; interleaving per run cannot cancel that,
per cell it does. Each pytest process (about 2 s of start-up) writes a result file and log
under `artifacts/benchmarks/ab/<base>-<head>/<stage>/chunks/`; they are merged into
`<stage>/<side>-r<round>.json`, readable by `compare`, whose `environments` list keeps every
chunk's manifest (each chunk is its own process, with its own load and thread peaks). A cell's time is the median over its
rounds.

The gate runs in two stages. The `screen` stage times every chunk `--rounds` times per ref.
Every chunk holding a cell the screen calls `improved` or `regressed` is then rerun
`--confirm-rounds` times per ref (the `confirm` stage, without counting), and only the
rerun's verdict decides that cell; a flagged cell the rerun cannot measure keeps its screen
verdict. Results and counts are deterministic, so they always come from the screen.

- Time: `improved` (`regressed`) when the slowest (fastest) head round beats (trails) the
  fastest (slowest) base round by more than `threshold`, and by more than either side's
  own round-to-round scatter; else `neutral`. Separate pytest processes running identical
  code scatter by about 10 % (CPU, 20 ms cells, pinned or not), so a median shift alone
  flips by chance. With `r` rounds a pure-noise cell still separates with probability
  `2 / C(2r, r)` (1/3 at 2 rounds, 1/10 at 3, 1/35 at 4, 1/462 at 6): the 3-round screen
  flags about one noise cell in ten and the 6-round rerun clears all but one in 462 of
  those. Calibrate the threshold and round counts on a loaded machine with
  `ab HEAD HEAD`, which must exit 0. Cells faster than `--min-time` seconds on both sides are always `neutral`: identical code in
  separate processes differs by 10-30 % on 2 us - 100 us cells (about 2 % above 1 ms), so
  only their counts can gate them.
- Results: `iterations`, `max_iterations` and `converged` must match exactly; any
  difference is reported as a changed result. Performance work must not change what is
  computed, so a changed result always fails the gate.
- Counts (`--count`): exact; an increase in any count fails, a decrease is a structural
  win even when the timing is neutral.

The report prints the screen verdict of every cell, then each rerun cell's
`screen -> confirmed` verdict. The summary gives the geometric-mean speed-up per phase and
lists confirmed regressions, changed results, count increases and missing cells. The exit
status is 1 on any confirmed time regression, changed result, count increase or failing
head run (either stage), when no cell was measured on both sides, and when a ref cannot
import the suite, unless `--no-fail`.

The default `uv run pytest` excludes these (`-m "not benchmark"`). Suites record
timings to `artifacts/benchmarks/<timestamp>.json` (device, torch version and
the execution manifest included) and assert only correctness, never time. Matrix cases come from
`cases.py` (seeded, file-free); timing goes through `harness.time_callable`
(warm-up, CUDA synchronization, median).

## POD snapshot recipes

`algorithms/snapshots.py` holds the data side of the POD methods; `torchalg` only takes a
snapshot block or a basis. Every recipe takes a sparse CSR matrix:

- `cg_error_snapshots(A, CGErrorSource(samples, stop, seed))`: `z ~ N(0, I)`, exactly
  `stop` CG steps from `x_0 = 0` on `A x = A z` (`BatchedPCGSolver`), rows
  `(r_k, z - x_k)`; a probe that breaks down earlier raises `SnapshotBreakdownError`.
- `jacobi_probe_snapshots(A, JacobiProbeSource(samples, stop, seed, omega=None,
  distribution="gaussian"))`: Gaussian or Rademacher probes damped by `stop` sweeps of
  torchalg's sparse `JacobiSmoother` (`omega = None` is its `1 / rho` rule), rows
  `(A e_k, e_k)`.
- `make_snapshots(case, dtype, device)`: the POD-SOL fit data of the algorithm
  benchmarks, `POD_SNAPSHOTS = 32` SciPy `splu` solves for seeded random `b`. Each
  solve's relative residual is recorded; rows above `1e-6` are dropped and counted.
  Benchmarks never call it: `algorithms.registry.pod_snapshots(case, dtype, device)` is the
  single source of POD fit data (memoized per case, dtype and device; do not mutate the
  result) and raises `RuntimeError` when any row was dropped. Only the registry imports
  `algorithms.snapshots`, enforced by `tests/benchmarks/snapshots/test_registry_provisioning.py`.

Probes are drawn by `numpy.random.default_rng(seed)` as `neuralls` `draw_probes` draws
them, and rows are scaled per pair by `||e_k||^-power` (default unit l2, as in
`neuralls`; `NoScaling` or energy norm on request). On lap2d `n = 400`, 32 probes, seed
7, CG `stop = 20`, Jacobi `stop = 10`, the rows match `neuralls` to `1.7e-16` (Jacobi
bitwise).

## Studies

`studies/` holds one directory per study: its code, a `README.md`, and the records it wrote
under `data/` (and `figures/` where it draws any). Git ignores `data/` and `figures/`; DVC
tracks them, so the repository carries only their `.dvc` pointers and `dvc.lock` hashes.
DVC is in the `data` dependency group (`uv sync --group data`):

- after a study rewrites its records, `uv run dvc add benchmarks/studies/<name>/data` and
  commit the changed `data.dvc`;
- `uv run dvc repro benchmarks/studies/pod_vs_sa/dvc.yaml` redraws the POD versus SA
  figures when a record or the plotting script changed, and does nothing otherwise;
- `uv run dvc push` / `uv run dvc pull` move the records once a remote is configured.

| Study | What it measures |
|---|---|
| [`baseline_audit`](studies/baseline_audit/README.md) | plan 09 S1: torchalg SA and adaptive SA against PyAMG at equal settings |
| [`eigen_ceiling`](studies/eigen_ceiling/README.md) | the exact-eigenvector ceiling every data-driven basis is measured against |
| [`route_a`](studies/route_a/README.md) | SA-PCG against the smoothed POD two-level preconditioner `B_TL` on the elasticity ladder |
| [`pod_vs_sa`](studies/pod_vs_sa/README.md) | the POD-2G / learned local prolongator / SA report and its figures, and the arm gate of the learned prolongator's snapshot sources |

## Throughput studies

`throughput/` holds standalone scripts behind the measurements in
`docs/implementations/` (run with `uv run python -m benchmarks.throughput.<name>`):

- `sparse_backends [--device cuda] [--rows ...]`: level-scheduled against library
  triangular solves, int64 against int32 CSR indices, SpMM against an SpMV loop, COO and
  gather SpMV, dense IC(0) apply.
- `device_crossover`: CPU against GPU per operation as n grows (needs a GPU).
- `time_to_solution`: setup, per-solve time, iterations and break-even count against
  Jacobi for every CSR preconditioner.
- `vs_pyamg [--n 5000]`: PyAMG (Ruge-Stuben with RS or CR splitting, SA, adaptive SA) against the torchalg CSR AMG
  variants on `lap2d` and `box3d`: setup, one PCG solve, iterations and level count.

## Running sparse-vs-dense experiments

Install the benchmark dependency group, then invoke the modules from the
repository root:

```sh
# Broad operation grid: time, storage, transfer, and conversion measurements.
uv run --group benchmark python -m benchmarks.sparse_dense.run

# Decision table and plots for the broad grid.
uv run --group benchmark python -m benchmarks.sparse_dense.report

# Focused dense-vs-CSR scaling, including preconditioner/PCG pipelines.
uv run --group benchmark python -m benchmarks.sparse_dense.scaling
uv run --group benchmark python -m benchmarks.sparse_dense.scaling_report
```

The default output directory is `artifacts/benchmarks/sparse_dense/`, which is
ignored by Git. Pass `--output`, `--input`, or `--plots-dir` to select an
experiment-specific location. Curated figures for documentation may be copied
deliberately to a documentation asset directory; raw CSVs and local plots are
not versioned.

Both runners accept bounded size and timeout options. Use `--help` before a
large run, and use a small explicit output path for a smoke test:

```sh
uv run --group benchmark python -m benchmarks.sparse_dense.run \
  --sizes 500 --output /tmp/torchalg-benchmark-smoke/results.csv
```

The broad runner records one row for each attempted or intentionally skipped
cell. Its triangular-apply family compares dense Cholesky application with
torchalg's setup-prepared, level-scheduled CSR application; factor and schedule
construction remain outside the timed repeated-apply callable. Static
exclusions avoid known impractical dense cubic operations, while runtime memory
and timeout guards remain a second line of protection for attempted cells.
