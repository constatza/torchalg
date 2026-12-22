# Baseline audit

Plan 09 S1: torchalg SA and adaptive SA against PyAMG, equal settings, held-out members only
(seeds 100-104). `config.toml` drives everything (output, threads, tolerance, repeats,
sizes, families); the `run.py` docstring documents its sections and every record kind. Run it
alone on the machine, with `threads` cores free:

```
uv run python -m benchmarks.studies.baseline_audit.run benchmarks/studies/baseline_audit/config.toml
```

Records are appended to `data/baseline_audit.jsonl`, one JSON line per cell after a header
line. `uv run dvc add benchmarks/studies/baseline_audit/data` after a run.
