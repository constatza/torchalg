# torchalg

Conjugate Gradient solvers and preconditioners for symmetric positive-definite (SPD)
systems on PyTorch tensors, with a Rust extension for the CPU hot paths.

![Python 3.14](https://img.shields.io/badge/python-3.14-blue)
![Rust 1.100](https://img.shields.io/badge/rust-1.100-orange?logo=rust)
![code style: ruff](https://img.shields.io/badge/code_style-ruff-261230)
[![Test](https://github.com/constatza/torchalg/actions/workflows/testing.yml/badge.svg)](https://github.com/constatza/torchalg/actions/workflows/testing.yml)

## Features

- **Solvers:** `pcg`, `flexible_cg`, and `BatchedPCGSolver` (PCG on the `k` columns of an
  `(n, k)` block for a fixed iteration count).
- **Preconditioners:** `Identity`, `JacobiPreconditioner`, `ILUPreconditioner` (ILU(0)),
  `IC0Preconditioner` (IC(0)), `ICholeskyPreconditioner`, `AMGPreconditioner`
  (smoothed aggregation, `vcycle_amg`/`wcycle_amg` presets), `AdaptiveSAPreconditioner`,
  `BootstrapAMGPreconditioner`, `pod2g_preconditioner` (POD two-grid) and
  `NeuralPreconditioner` (wraps your model).
- **CPU or GPU:** preconditioners are `nn.Module`s; `.to(device=..., dtype=...)` moves
  their whole state. `pcg`/`flexible_cg` choose the device; `device=` overrides.
- **Native CPU path:** float64 CSR work (PCG loop, IC(0)/ILU(0), triangular solves,
  Gauss-Seidel, AMG setup and cycle) runs in `torchalg._rust`, zero-copy.
- **Exact:** `pcg` matches scipy's `cg` iteration for iteration, residual for residual.

Scope: CG family only (no GMRES, no BiCGSTAB).

## Installation

```bash
uv add "torchalg>=0.3,<0.4"
```

Releases are on TestPyPI until the first PyPI release. Add it as an explicit index:

```toml
[tool.uv.sources]
torchalg = { index = "testpypi" }

[[tool.uv.index]]
name = "testpypi"
url = "https://test.pypi.org/simple/"
explicit = true
```

- Development head: `uv add git+https://github.com/constatza/torchalg`.
- Requires Python 3.14, torch `>=2.8,<3`, numpy `>=2,<3`. Your project picks the torch build.
- Wheels: Linux x86_64 (`manylinux_2_28`) and Windows x64. Other platforms build from the
  sdist and need Rust 1.100 ([rustup](https://rustup.rs/)).
- Threads: `torch.set_num_threads(p)` also sets the native solve pool. Native PCG results
  are bitwise identical for any thread count.
- GPU: NVIDIA only (PyPI's CUDA 13.2 build needs driver R580+). ROCm is unsupported:
  rocSPARSE CSR matvec and triangular solves fault on RDNA2.

## Quickstart

```python
import torch
from torchalg import pcg

torch.manual_seed(0)
n = 50
M = torch.randn(n, n, dtype=torch.float64)
A = M @ M.T + n * torch.eye(n, dtype=torch.float64)  # SPD
b = torch.randn(n, dtype=torch.float64)

x, info = pcg(A, b)
print(info.converged, info.iterations, f"{info.residual:.3e}")
```

```text
True 14 5.098e-07
```

## Usage

### `pcg` or `flexible_cg`

- `pcg`: any fixed, linear preconditioner. Cheapest per iteration.
- `flexible_cg`: adds Gram-Schmidt against previous directions. Use it for varying or
  non-linear preconditioners (`ScheduledPreconditioner`, `NeuralPreconditioner`).

For a fixed preconditioner both give the same iterates in exact arithmetic (Notay 2000).

### Preconditioners

Configure in the constructor, bind to a matrix with `.setup(A)` (returns the
preconditioner), pass as `preconditioner=`:

```python
from torchalg.preconditioners.implementations.amg import vcycle_amg

off = torch.ones(59, dtype=torch.float64)
T = 4 * torch.eye(60, dtype=torch.float64) - torch.diag(off, 1) - torch.diag(off, -1)
t = torch.ones(60, dtype=torch.float64)

pcg(T, t)[1].iterations  # 10
pcg(T, t, preconditioner=vcycle_amg(n_levels=2).setup(T))[1].iterations  # 3
```

### Autograd

Solves run under `torch.inference_mode()` by default. Pass `differentiable=True` to
backpropagate through the solve, e.g. to train a preconditioner end to end:

```python
rhs = b.clone().requires_grad_()
x, info = pcg(A, rhs, differentiable=True)
x.sum().backward()  # rhs.grad holds d(sum x)/d rhs
```

### Convergence traces

`trace_mode=TraceMode.FULL` records every iterate. Default `MINIMAL` keeps residual norms
only; `DISABLED` keeps nothing.

```python
from torchalg.monitoring import TraceMode

x, info = pcg(A, b, trace_mode=TraceMode.FULL)
info.residual_history_rel  # (1.0, 0.457..., 0.167..., ...)
info.solution_vectors  # (iterations + 1, n)
```

### Comparing preconditioners

`run_cg_comparison` runs `flexible_cg` with each preconditioner plus an unpreconditioned
baseline; `format_results_summary` ranks them:

```python
from torchalg import format_results_summary, run_cg_comparison
from torchalg.preconditioners.implementations.ilu import ILUPreconditioner
from torchalg.preconditioners.implementations.jacobi import JacobiPreconditioner

results = run_cg_comparison(
    A,
    b,
    preconditioners={
        "jacobi": JacobiPreconditioner().setup(A),
        "ilu": ILUPreconditioner().setup(A),
    },
)
print(format_results_summary(results))
```

```text
Flexible CG results:
- jacobi             status=ok   iters= 14  rel_res=5.053e-07 (abs=4.422e-06)  exact_err=4.373e-07
- ilu                status=ok   iters=  1  rel_res=4.263e-16 (abs=3.730e-15)  exact_err=4.309e-16
- none               status=ok   iters= 14  rel_res=5.098e-07 (abs=4.461e-06)  exact_err=4.228e-07
```

## Testing

```bash
uv run pytest -q                 # unit tests
uv run pytest -q -m benchmark    # scipy-equivalence and Notay (2000) reproduction
```

- Oracle: scipy's `cg` (dev dependency only), compared on iteration counts, residual
  histories and solutions.
- Boundaries: [tach](https://github.com/gauge-sh/tach) enforces the module graph; the
  solver core never imports a concrete preconditioner.
