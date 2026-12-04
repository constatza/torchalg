# Solver Monitoring

`torchalg.monitoring` contains continuous per-iteration telemetry for
solver loops. It is intentionally separate from termination diagnostics:
`IterationHistory` records values collected over time, while convergence and
breakdown facts are stored once in `models.TerminationDiagnostics`.

The package depends only on `torchalg.utils` (the shared `energy_dot`
A-inner-product primitive used by `analysis.py`) - never on solver state,
strategies, or preconditioners.

## Components

- `TraceMode` controls whether scalar telemetry is collected:
  - `DISABLED`: no data is recorded at all.
  - `MINIMAL`: residual norms and the scalar channels below.
- `ScalarHistory` stores immutable scalar sequences (`add`/`prepend` copy the
  tuple, so they are for one-off updates; the solver loop does not use them).
- `IterationHistory` is a small mutable container that applies trace-mode
  policy by appending to private lists (amortized `O(1)` per iteration); its
  history properties materialize immutable `ScalarHistory` snapshots on
  access, so a snapshot never changes as iterations continue. Per-iteration
  vectors are never stored: the solver's vectors are read only to form the
  A-norm error when `x_exact` is supplied. Two scalar channels run
  independently of `TraceMode` (cheap - O(1) floats/iteration):
  - `error_norms`: exact `||u_k - x_exact||_A`, populated whenever an
    `x_exact` (known solution) is supplied to the constructor, via a single
    dot product - no extra matvec, no stored vectors. A caller that holds the
    vectors elsewhere (the native PCG loop) passes the value it computed the
    same way as `log_iteration(error=GivenNorm(...))`; a caller holding the vectors passes `FromVectors(residual, solution)`.
  - `energy_decrements`: CG's exact per-iteration `alpha_k * rho_k` (decrease
    in `||e_k||_A^2`), populated automatically whenever history is enabled at
    all - no ground truth required.
- `analysis.py` (`golub_meurant_error_bound`): an explicit, opt-in post-hoc
  function over a *completed* solve's recorded history. Never run automatically
  inside `solve()`; its look-ahead `delay` is a caller tradeoff.
