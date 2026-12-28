# Baseline audit

Plan 09 S1: torchalg SA and adaptive SA against PyAMG, equal settings, held-out members only
(seeds 100-104). `config.toml` drives everything (output, threads, tolerance, repeats,
sizes, families); the `run.py` docstring documents its sections and every record kind. Run it
alone on the machine, with `threads` cores free:

```
uv run python -m benchmarks.studies.baseline_audit.run benchmarks/studies/baseline_audit/config.toml
```

The two adaptive arms are equal in three settings that PyAMG's interface does not separate:

- Trial cycles. PyAMG's `prepostsmoother` sets both the cycles that develop the candidates and
  the solve cycle; torchalg takes the trial sweeps as `trial_sweeps`, apart from the solve cycle.
  Every adaptive cell runs once per `[asa] trial_sweeps` value `s` (1 and 2): torchalg with
  `TrialSweeps(s, s)`, PyAMG set up with `s` sweeps and given its V(`n_pre`, `n_post`) solve
  smoothers afterwards, inside the timed setup. V(2,2) trial cycles build better candidates
  than V(1,1): 40 instead of 72 iterations (medians of five seeds) on 64k elasticity dofs with
  four candidates. On one random stream the two libraries agree under either choice
  (member 100, seed 0: 79 and 72 iterations with V(1,1) trial cycles, 44 and 43 with V(2,2)).
- Random stream. Both arms draw their start vectors from `np.random.seed(0)` in the same order.
- What stays different. PyAMG aggregates a coarse level in SciPy's unsorted SpGEMM column
  order, torchalg in ascending order, so coarse aggregates and later candidates differ by
  tie-breaks (a few iterations either way). With PyAMG's aggregation run on sorted indices the
  two candidate spans agree to rounding, which the study's test asserts.

Records are appended to `data/baseline_audit.jsonl`, one JSON line per cell after a header
line. `uv run dvc add benchmarks/studies/baseline_audit/data` after a run.
