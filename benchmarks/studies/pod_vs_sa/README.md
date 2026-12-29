# POD versus SA report

`report.md` is the state of POD-2G, the learned local prolongator and SA against each other;
`figures.py` draws its figures into `figures/` from the records the studies wrote:

- `data/`: copies of the parametric scratch records (`benchmarks/tmp/parametric/`) and of the
  plan 09 gate records (worktree `torchalg-wt/pod-lp`), as `report.md` lists them;
- `../baseline_audit/data/baseline_audit.jsonl`;
- `../route_a/data/ladder.jsonl`.

`uv run dvc repro benchmarks/studies/pod_vs_sa/dvc.yaml` redraws them when a record or
`figures.py` changed (`uv run python -m benchmarks.studies.pod_vs_sa.figures` always
redraws). Summaries are median and min-max over held-out members, never a mean; time in the
route A figure is online only (setup plus solve, no snapshot generation).

## Arm gate

`arm_gate.py` checks that a configured POD-SA arm is the measured arm. Through the packaged API
only, on held-out members of one family (`[family] kind`), it runs POD-CG (the global POD
two-grid on plain CG errors) first, then one fit per `[[pod_sa]]` table (one `SnapshotSource`
and Ritz count each), SA and adaptive SA. A table's `hierarchy` chooses the fit variant:
`"frozen"` is `fit_frozen_prolongator` and `frozen_prolongator_amg` (aggregates and tentative
prolongators fixed on the mean construction matrix, each member only re-smoothed),
`"per_matrix"` is `fit_local_prolongator` and `local_prolongator_amg` (every member
aggregated). `arm_gate.toml` is rotated anisotropy with both variants; `arm_gate_elasticity.toml`
is plane-strain elasticity with stiff discs and the frozen damped arm:

```
systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-3 \
  uv run python -m benchmarks.studies.pod_vs_sa.arm_gate benchmarks/studies/pod_vs_sa/arm_gate.toml
```

It appends to the config's `run.output` (`data/arm_gate.jsonl`, `data/arm_gate_elasticity.jsonl`):
a `header` with the config, one `fit` record per fitted arm and size (offline wall time and the
span width, or for a frozen arm its level rows and stop reason; never charged to a member) and
one `arm` record per arm and held-out member (iterations, median setup and solve time, level
rows, operator complexity, why coarsening stopped). The stored files also hold one `peak` record
per run, the peak resident memory of the whole process; the gate does not write that kind and
no script or table reads it.
Every multilevel arm coarsens under the one `CoarseSizeLimit` of `[run]` at every size. Run it
alone, append the exit code and the machine load to `data/arm_gate_runs.log` (137 is out of
memory), then
`uv run dvc add benchmarks/studies/pod_vs_sa/data`.
