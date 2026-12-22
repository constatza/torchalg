# Exact-eigenvector ceiling

`run.py` computes the `c` smallest eigenvectors of a benchmark matrix, the
oracle coarse or deflation space every data-driven basis is measured against (a reference
line, not a competitor): dense `eigh` up to `n = 4096`, `torch.lobpcg` on the CSR matrix
beyond (tolerance `1e-8`). Each row's residual is the relative residual
`||r_i|| / (||v_i|| (||A||_est + |theta_i|))`, the quantity `torch.lobpcg` stops on (not
the absolute `||r_i||`, which is `||A||` times larger); a LOBPCG run that hits its
iteration cap before converging raises `RuntimeError`. `python -m benchmarks.studies.eigen_ceiling.run --count C --budget S
--sizes N1 N2 ...` climbs the ladder until one size takes longer than `S` seconds and
prints the rows and the largest `n` reached as JSON, with the `benchmarks.execution`
machine record; `TORCHALG_BENCH_THREADS` must be set.

Reach on box3d, `c = 16`, 300 s per size, 4 threads pinned to cpus `0-3` (Ryzen 5 5600X,
`TORCHALG_BENCH_THREADS=4 TORCHALG_BENCH_CPUS=0-3 uv run python -m benchmarks.studies.eigen_ceiling.run
--family box3d --count 16 --budget 300 --sizes ...`): the largest `n` within budget is
`512 000` (LOBPCG, 203 s); `729 000` took 309 s. Times grow about as `n^1.5`:

| `n` | method | seconds |
|---|---|---|
| 1 000 | eigh | 0.06 |
| 8 000 | lobpcg | 0.22 |
| 27 000 | lobpcg | 1.5 |
| 64 000 | lobpcg | 6.8 |
| 125 000 | lobpcg | 23-26 |
| 216 000 | lobpcg | 53 |
| 343 000 | lobpcg | 115 |
| 512 000 | lobpcg | 203 |
| 729 000 | lobpcg | 309 (over budget) |

The `box3d` `n = 27 000` case takes 1.5 s; the ceiling was not measured at `lap2d` `n = 40 000`.
