# Route A ladder

`run.py` compares SA-PCG (`M`), `M` applied twice (`MM`) and the smoothed POD two-level
preconditioner `B_TL` (ranks 4, 8, 16) on the elasticity ladder, with the 7-point 3-D Poisson
lattice as control:

```
TORCHALG_BENCH_THREADS=4 uv run python -m benchmarks.studies.route_a.run [--smoke]
```

It writes `data/ladder.jsonl` (or `data/smoke.jsonl`), a markdown table and the machine
record; a native refusal is recorded, never replaced by the torch loop. Setup is timed once,
cold; the solve is the median of 3. `uv run dvc add benchmarks/studies/route_a/data` after a
run.

## Elasticity problems

`elasticity.py` generates the matrices: `elasticity_problem(nx, ny)` is Q1 plane-stress
elasticity on `nx` by `ny` square elements, left edge clamped, `n = 2 nx (ny + 1)` (CSR
float64, dofs interleaved `(ux, uy)`). It returns the rigid-body modes `(n, 3)` too: pass
them as `vcycle_amg(candidates=..., dofs_per_node=2)`, otherwise the SA baseline is unfairly
weak. `young_modulus` accepts a per-element `(ny, nx)` tensor for coefficient variation. Use
`theta=0.0` for the SA baseline: at n = 5000 the default 0.25 took 161 PCG iterations
(`rtol=1e-8`, random right-hand side) with or without the modes, against 10 and 19 at 0.
