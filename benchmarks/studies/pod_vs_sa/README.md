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
