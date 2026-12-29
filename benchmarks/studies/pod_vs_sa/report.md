# POD-2G, the learned local prolongator and SA: benchmark state

State on 2026-12-28. This report gathers the benchmarks behind plan 09 (dl-experiments
`docs/plans/09-sparse-pod-coarse-spaces.md`) and torchalg `docs/plan.md` §9. Sections 1 to 7
plot records written up to 2026-12-22 on torchalg `04c2925` (v0.5.0), as they were written.
The arm gate sections hold three later runs of `arm_gate.py`: one at `2ea350f` and two at
`d5592bc`. The figures come from `figures.py` in this folder (command at the end).

## Summary

- **Tuned SA beats POD-2G everywhere measured.** Early POD wins came from a bad baseline: the
  SA arm used strength threshold `θ = 0`. With `θ` 0.08, plain SA beats every learned arm on
  the inclusion and elasticity families, and it has no offline cost.
- **Global dense POD-2G depends on mesh size (h).** A fixed-rank coarse space under Jacobi
  smoothing cannot follow a slow space that grows with `n`, so its iterations and its time per
  iteration both grow with `n`.
- **The scalable variant is the learned local prolongator.** It is SA with a per-aggregate
  local SVD of a pooled Ritz span (details under "The scalable variant" below). It cuts
  iterations 2–3× on rotated anisotropy, the one family where tuned SA degrades. It loses on
  time to SA at both sizes. Against aSA with 2 candidates the per-matrix damped arm is not
  faster at 16k (192–323 ms against 148–224 ms, and 192–243 against 176–250 in a second
  run); at 64k it is faster in the `2ea350f` run (753–965 ms against 1084–1400 ms) and in
  one of the two loaded `d5592bc` runs, slower in the other. The 64k comparison needs a
  quiet re-run. On plane-strain elasticity its iterations grow with `n`, and SA with the
  rigid-body modes needs 15.
- **Two corrections to the plans:**
  1. The torchalg 0.5.0 operator is slower online than the prototype that plan 09 quotes. At
     64k it takes 777–957 ms, against 287–318 ms for the prototype, with equal iterations. The
     reason: that code aggregates and runs the per-aggregate SVD on every held-out member,
     while the prototype fitted `P0` once offline on the family's mean matrix. Both are now
     library variants (`PerMatrixFit`, `FrozenFit`); "Frozen against per-matrix" below
     measures them side by side.
  2. Plan 09 says torchalg aSA iterations match PyAMG "at every k". That holds on rotated
     anisotropy, within ±2 per member. It fails on elasticity with 4 candidates: torchalg
     needs 83–98 iterations at 64k, PyAMG 35–65.

## Algorithms in these benchmarks

All arms are preconditioners for PCG (rtol 1e-8, f64, CPU, 4 pinned threads). Multigrid arms
use V(2,2) cycles with a coarsest level of at most 800 rows, unless stated otherwise.

| Arm | What it does | Offline stage |
|---|---|---|
| **Jacobi** | Diagonal scaling, the floor every arm must beat. | none |
| **SA** (smoothed aggregation) | Groups strongly connected dofs into aggregates. Strength is set by threshold `θ`: an edge is strong if \|a_ij\| ≥ θ √(a_ii a_jj). Each aggregate gets one tentative column: the constant restricted to it. One weighted-Jacobi step smooths that tentative prolongator `P0` into `P`. The coarse operator is `PᵀAP`. Recurse; weighted-Jacobi smoothing. | none |
| **rbm-SA** | SA for elasticity with node aggregation (2 dofs per node). Its candidates are the 3 rigid-body modes (2 translations, 1 rotation), not only the constant. It needs node coordinates, so it is the standard choice in a finite-element code. | none |
| **aSA** (adaptive SA, Brezina et al. 2004) | Like SA, but discovers `k` near-null candidates online for each matrix: it relaxes random vectors on `Ax = 0` and rebuilds the hierarchy around them. Each aggregate gets the candidates restricted to it and orthonormalised locally. Smoother: symmetric Gauss-Seidel. | none, but every member pays the candidate search |
| **POD-2G** (Nikolopoulos et al. 2024) | Two-grid. Coarse space `Φ` (n × r, dense) = the leading POD modes of solution snapshots pooled over the training members. Coarse operator `ΦᵀAΦ` (r × r, dense LU). Weighted-Jacobi 2/2 smoothing. Snapshot types: **POD-CG** uses plain-CG error iterates on `Ay = 0`; **POD-JP** uses Jacobi probes `s = Jᵏ z`. | snapshots + SVD or Gram eigensolver |
| **Ritz-2G** | POD-2G, but `Φ` holds `D`-weighted Ritz vectors of the snapshot span, not its POD modes. | same as POD-2G |
| **B_TL** (smoothed POD two-level, `smoothed_pod_preconditioner`) | A whole SA V-cycle `M` is the smoother of a rank-`r` POD coarse space `Φ`. One apply visits `M`, then the coarse correction `C = Φ(ΦᵀAΦ)⁻¹Φᵀ`, then `M` again; error propagator `(I − MA)(I − CA)(I − MA)`, symmetric, so PCG applies. Each PCG iteration costs two V-cycles plus `O(n r)` for the dense correction. | snapshots + Ritz fit of `Φ` |
| **Learned local prolongator, offline `P0`** (prototype `routeb.py`; in the library `fit_frozen_prolongator`, `FrozenFit`) | SA whose tentative columns per aggregate are the constant plus the local singular vectors of a learned span (next section). Aggregates and `P0` are fitted once on the family's mean training matrix. A held-out member pays only prolongator smoothing, Galerkin products and smoothers. | Ritz spans + fit |
| **Learned local prolongator, torchalg 0.5.0** (`local_prolongator_amg`) | The same candidates. Aggregation and the per-aggregate SVD run on each held-out matrix: no stored aggregates, no state between matrices. | Ritz spans |
| **`fixed-inf` control** | The offline aggregates with SA's constant only (floor η = ∞). Separates the effect of reusing aggregates from that of the learned vectors. | aggregation |
| **SA-Morley** (oracle) | SA fed the exact plate near-null space (Morley interpolants of `{1, x, y}`). It is a ceiling, not a competitor. | none |

## Results

### 1. SA must use a tuned strength threshold

![SA iterations against n for four values of θ on three families](figures/fig1_sa_theta.png)

Held-out members 100–102, `rebaseline.jsonl`. At 64k:

- **Plane-stress elasticity (ν 0.3):** `θ` 0 needs 42–49 iterations, 0.08 needs 13, and 0.25
  does not converge (2000).
- **Smooth field:** 9–10 iterations at `θ` ≤ 0.08; 220–226 at 0.25.
- **Rotated anisotropy (random angle):** no `θ` is flat in `n`. `θ` 0.08 needs 45–123
  iterations.

Families not plotted (plan 09, Evidence):

- 96 discs, contrast `10^U(6,7)`: SA `θ = 0` needs 782–1021 iterations at 64k, `θ` 0.02–0.08
  needs 10 (about 105 ms). The best learned arm needs 249 ms plus 19.4 s offline.

### 2. Global dense POD-2G does not scale

![F-PLATE iterations and time per iteration against n](figures/fig2_safail_plate.png)

F-PLATE is a plate-bending family where SA itself degrades: 198–256, 332–405 and 441–486
iterations at 16k, 32k and 64k. Snapshot pool: 8 construction members, 1024 columns, no
spectral gap.

- **Ritz-2G, r 512:** beats SA's iterations at 16k only (66–85). It hits maxiter at 64k
  (1973–2000).
- **POD-2G with CG snapshots, r 512:** 601–724 iterations at 16k, 2000 (not converged) at 64k.
- **Local prolongator, q 8:** scales best of the learned arms (359–442, 614–749, 1122–1454)
  but is still 2.5–3× SA's iterations at 64k.
- **Time per iteration (right panel):** the dense `n × r` transfers give POD-2G and Ritz-2G
  19–22 ms per iteration at 64k, against 1.5 ms for SA. That is the `O(n r)` cost in practice.
- **SA-Morley oracle:** 99–121 iterations at 64k. The exact near-null space beats every
  learned arm.

F-CURL and F-NI4 are not plotted: every learned arm fails there (2000 iterations).

### 3. Rotated anisotropy: fewer iterations, but SA is faster

![Iterations and online time per member at 64k, one row per method](figures/fig3_ani_64k.png)

Setup: eps 1e-3, angle `U(20, 40)` per member, 64k, `θ` 0.08 in every arm, 8 construction
members, offline cost never charged to a member. Dots are members, the tick is the median.

- **Iterations:** SA needs 33–74. The learned arms at η 0.3 need 12–20, as do both the
  prototype and torchalg 0.5.0 with 16 Ritz vectors per member.
- **Time:**
  - SA: 155–220 ms
  - prototype with offline `P0`: 287–318 ms
  - torchalg 0.5.0 (r 16): 777–957 ms
  - torchalg 0.5.0 (r 1): 257–291 ms, but 28–65 iterations
- **Why the learned arm costs more:** its level-1 coarse space is about n/3, twice SA's
  (21485 against 11008 rows). The Galerkin product alone takes 96–105 ms, and an iteration
  costs about 4 ms against 1.3 ms.
- **Against aSA:** the learned arm beats aSA at equal coarse size. aSA with 2 candidates needs
  14–31 iterations in 651–738 ms; with 4 candidates, 6–11 iterations in 2.4–3.1 s.
- **At SA's coarse size** (η 0.9, 11202 rows): the learned arm gives the same iterations as
  SA. All of the gain comes from a larger coarse space.

### 4. Pool size, not vectors per member, sets the result

![Heatmap of median held-out iterations over r and M](figures/fig4_ritz_grid.png)

16k, η 0.3, torchalg 0.5.0 operator. A pool of about 16 columns or more gives 12–15
iterations, whatever the split: 16×1, 8×2, 4×4 or 1×16. There is no further gain beyond
that. Each cell spans 11–48 across the five members, and the r = 16 row does not improve
monotonically with M.

### 5. Elasticity: the learned arm does not scale

![Elasticity iterations and online time against n](figures/fig5_elasticity.png)

Plane-strain elasticity, ν 0.3, 12 stiff discs, given only the matrix (scalar aggregation).
rbm-SA alone uses the node layout.

| Arm | 16k | 32k | 64k |
|---|---|---|---|
| Learned, 2 Ritz vectors per member, 3 per aggregate | 68–75 its | 123–135 | 191–209 its, 803–882 ms |
| aSA, 4 candidates | 28–32 its | 35–44 | 83–98 its, 2.6–2.9 s |
| rbm-SA | 17 its | 15–16 | 15 its, 293–297 ms |

The learned span holds 99.5–99.8 % of each rigid-body mode. SA needs the near-null vectors
almost exactly, so a 0.5 % norm loss is enough to break scaling.

### 6. S1 audit: torchalg against PyAMG

![Iterations scatter and PyAMG/torchalg time ratios](figures/fig6_audit.png)

`../baseline_audit/data/baseline_audit.jsonl`, 270 arm rows, equal settings, held-out members 100–104.

- **Iterations (left):**
  - aSA on anisotropy: on the diagonal, within ±2 per member.
  - aSA on elasticity with 4 candidates: torchalg needs more, 29 against 20 at 16k and 84
    against 48 at 64k (medians).
  - SA and rbm-SA: torchalg needs fewer (anisotropy 38 against 49 at 64k; rbm 15 against 19).
    PyAMG SA on elasticity without modes hits 2000 at 64k.
- **Setup:** torchalg aSA is 1.4–3× faster. Torchalg SA ties PyAMG; rbm-SA is about 0.75×,
  i.e. torchalg is slower.
- **Time per iteration:** torchalg is 2–8× faster in every arm.

The elasticity k = 4 gap is open. It is not explained yet: the smoothers mirror each other
(symmetric Gauss-Seidel in both), but the random candidate start vectors differ.

### 7. Route A: dense two-level POD on top of SA (single matrix)

![Route A ladder: iterations and online time relative to SA against n](figures/fig7_route_a.png)

`benchmarks/studies/route_a/run.py`, 2026-12-16. Each run trains and solves on the same matrix,
so this is a diagnostic, not a family result.

Arms:

- `SA`: the V-cycle `M` alone.
- `B_TL` with rank 16 and two snapshot sources: damped subspace iteration, and PCG-error
  snapshots (the POD-CG analogue). Both keep a Ritz basis of their snapshot span.

Time is online only: the setup of the preconditioner that solves plus the solve. Snapshot
generation and Ritz selection are left out. `B_TL`'s setup already contains its own setup of
`M`, so it is not counted twice. Setup is timed once and the solve is a median of 3, so
differences under about 10 % are within noise.

| n | arm | without modes: its | online / SA | with modes: its | online / SA |
|---|---|---|---|---|---|
| 5,100 | SA | 121 | 1.00 | 11 | 1.00 |
| | `B_TL`, damped | 44 | 0.98 | 7 | 1.16 |
| | `B_TL`, PCG-error | 30 | **0.72** | 7 | 1.20 |
| 14,280 | SA | 202 | 1.00 | 13 | 1.00 |
| | `B_TL`, PCG-error | 77 | 1.07 | 8 | 1.04 |
| 56,112 | SA | 398 | 1.00 | 13 | 1.00 |
| | `B_TL`, damped | 262 | 2.25 | 8 | 1.17 |
| | `B_TL`, PCG-error | 255 | 2.17 | 8 | 1.20 |

- **With rigid-body modes:** `B_TL` saves 4–5 iterations. Its online time stays at 0.94–1.22×
  SA's, which is within noise of SA or slower. Both snapshot sources give identical
  iterations. `B_TL` applies `M` twice per iteration, so part of the drop is the second
  V-cycle, not the POD basis.
- **Without modes:** the POD basis does help. At 5.1k, PCG-error snapshots cut iterations 4×
  and online time to 0.72× SA's, the only clear online win in this ladder. PCG-error
  snapshots beat damped ones (30 against 44, and 77 against 111 at 14k). The gain shrinks
  with `n`: from 14k up SA is fastest, and at 56k `B_TL` is 2.2× SA's time at 1.5× fewer
  iterations.
- The ladder runs SA at `θ = 0`. A re-run at n = 5,100 (2026-12-22, `main` `04c2925`)
  reproduced every stored iteration count. `θ` 0, 0.02 and 0.08 give the same SA iterations
  there (11 with modes, 121 without). `θ` 0.25 breaks rbm-SA (161) but halves plain SA to 58,
  so the "without modes" baseline is not plain SA's best: against `θ` 0.25, `B_TL`'s 30–44
  iterations are a 1.3–1.9× gain, not 2.8–4×.
- Counting the offline snapshot generation and fit as well, `B_TL` is 2.3–13× SA's total
  time; `TL16-pcgerr` is the most expensive offline.

## The scalable variant: learned local prolongator

Code: `src/torchalg/preconditioners/implementations/pod/local_prolongator.py`.

**Offline, once per family:**

- From each of `M` construction members, draw a trial span from the fit's `SnapshotSource`
  (plain CG errors, PCG errors or a damped block) and keep its `r` lowest Ritz vectors of
  `M A` (`pooled_ritz_candidates`).
- Pool them with a rank-revealing SVD into `U` (n × m, with m ≈ 16 columns).

**Online, per matrix and per level:**

1. Aggregate with `θ`. From level 2 on, aggregate the graph of aggregates, so a node's dofs
   are never split.
2. In each aggregate, take `U` restricted to it and projected off the constant, and run a
   local SVD of that `s × m` block. Keep the constant plus the leading left singular vectors
   that clear two cut-offs: `RelativeFloor(η)` and the dtype's rounding-noise level. At most 4
   per aggregate (`MAX_LEARNED_PER_AGGREGATE`), and at most the aggregate size − 1.
3. Smooth `P0` with one Jacobi step, then form the Galerkin product.
4. The next level's candidates are `QᵀB`.

This is Chow's aggregation multilevel method on smooth error vectors (SIAM J. Sci. Comput.
27(5), 2006: sample vectors, a truncated SVD per aggregate with a relative threshold, one
Jacobi smoothing of the prolongator, multilevel), with αSA's per-aggregate localisation. The
difference: the vectors are fitted once per family, not computed again for every matrix.

**Cost.** Symbols:

- `nnz` = nonzeros of A; `r` = rank of the dense POD basis; `m` = pooled span width
- `a` = number of aggregates, `s` = aggregate size, so `a·s = n`
- `C_op` = operator complexity; `c` = coarsest size (at most 800)

| | Dense POD-2G | Local prolongator |
|---|---|---|
| `P` | dense `n × r`, memory O(n r) | sparse, at most 5 columns per aggregate, O(n) |
| Online setup | O(nnz·r + n r² + r³) | O(a·s·m²) = O(n m²) for the local SVDs, plus O(C_op·nnz) for the Galerkin products |
| Per iteration | O(nnz + n r) | O(C_op·nnz) = O(n), plus O(c²) for the coarsest solve |
| Iterations against `n` | grow at fixed `r`; staying flat needs `r` to grow with `n`, so the cost grows faster than O(n) | flat on anisotropy at the two sizes measured for the damped-block source only (12–21 and 12–22; plain CG errors 14–23 and 20–29, PCG errors 11–22 and 17–31); growing on elasticity |
| Offline fit | O(n m²) via the Gram route | same order |

The gain is online. The dense `O(n r)` transfers become `O(n)` sparse ones. The hierarchy, not
a growing `r`, absorbs the `n`-dependence. The total cost is optimal, `O(n)`, only where
iterations stay flat. It loses to tuned SA on the constant factor: its operator complexity is
about 2× SA's.

### Arm gate: every snapshot source through the packaged fit

`arm_gate.py` at `2ea350f`, rotated anisotropy (eps 1e-3, angle `U(20, 40)`), 8 construction
members, 5 held-out members, `θ` 0.08, η 0.3, V(2,2), rtol 1e-8, every multilevel arm under
`CoarseSizeLimit(max_coarse=800, max_levels=10)` at both sizes; every hierarchy stopped on the
size limit. Min–max over the held-out members; time is setup plus solve, offline fit excluded.
Another process shared the machine during the run, so the times are upper bounds and only the
iterations and complexities are exact.

| Arm | 16k its | 16k ms | 16k `C_op` | 64k its | 64k ms | 64k `C_op` |
|---|---|---|---|---|---|---|
| POD-CG, global POD two-grid, plain CG errors (10 steps, 64 per member), rank 100 | 256–277 | 152–164 | 1.07 | 627–657 | 3140–3543 | 1.02 |
| POD-SA, damped block (width 26, 10 sweeps), 16 Ritz per member | 12–21 | 192–323 | 2.63–3.45 | 12–22 | 753–965 | 2.49–2.83 |
| POD-SA, plain CG errors (10 steps, 64 per member), 16 Ritz per member | 14–23 | 222–294 | 3.34–3.53 | 20–29 | 961–1087 | 3.23–3.60 |
| POD-SA, PCG errors (10 steps, 64 per member), 2 Ritz per member | 21–41 | 89–397 | 1.83–2.07 | 28–60 | 316–460 | 1.76–2.00 |
| POD-SA, PCG errors (10 steps, 64 per member), 16 Ritz per member | 11–22 | 183–237 | 2.40–2.98 | 17–31 | 761–1652 | 2.37–2.69 |
| SA, constant only | 26–58 | 45–87 | 1.27–1.35 | 33–74 | 186–342 | 1.29–1.40 |
| aSA, 2 candidates, trial V(1,1) | 11–25 | 148–224 | 2.06–2.64 | 15–30 | 1084–1400 | 2.15–2.68 |
| aSA, 2 candidates, trial V(2,2) | 11–25 | 157–234 | 2.06–2.64 | 14–31 | 1150–2317 | 2.15–2.68 |
| aSA, 4 candidates, trial V(1,1) | 5–7 | 609–779 | 5.50–7.57 | 6–12 | 3882–11257 | 5.65–7.80 |
| aSA, 4 candidates, trial V(2,2) | 5–8 | 557–771 | 5.50–7.57 | 6–11 | 12736–25747 | 5.65–7.80 |

- **The pooled span's width sets the result, more than its source.** With 16 Ritz vectors per
  member (128 columns) the damped block gives 12–21 and 12–22, PCG errors 11–22 and 17–31,
  plain CG errors 14–23 and 20–29. With 2 per member (16 columns) PCG errors give 21–41 and
  28–60, close to SA's 26–58 and 33–74. Only the damped block is flat from 16k to 64k.
- **The 11–16 and 11–17 of section 3's prototype are a different arm.** They come from the
  prototype's `lsa-fixed`: aggregates and `P0` fitted once on the mean construction matrix and
  reused for every member. With the same span the prototype's per-member aggregation gave
  11–20 and 12–20, which the per-matrix operator reproduces (12–21 and 12–22 here; the member
  seeds and the pooling differ from the prototype's). The frozen arm is the next section.
- **Against aSA with 2 candidates** (the same level-1 size, trial V(1,1)): at 64k the damped
  arm needs fewer iterations on every member (12, 13, 22, 19, 12 against 16, 18, 30, 30, 15 on
  members 100 to 104). At 16k it needs fewer only on the hard members 102 and 103 (21 and 19
  against 25 and 23) and as many or more on the other three (12, 16, 12 against 12, 13, 11).
  Its online time is higher at 16k (192–323 ms against 148–224 ms) and
  lower at 64k in this run (753–965 ms against 1084–1400 ms); the two later runs under load
  disagree on the 64k order (next section's records). aSA with 4 candidates needs 5–12
  iterations at an operator complexity of 5.5–7.8.
- **POD-CG at rank 100** needs 256–277 and 627–657 iterations: a fixed-rank global basis does
  not hold its iteration count as `n` grows.

### Frozen against per-matrix hierarchy

`arm_gate.py` at `d5592bc`, same family and settings, run twice. The frozen rows were measured
there with the plain entrywise mean of the construction matrices, before
`fit_frozen_prolongator` divided each member by its mean diagonal; at 16k both rules give
identical level-1 aggregates. A POD-SA arm's `hierarchy` is one of two
fit variants of the library:

- **per-matrix** (`fit_local_prolongator`, `PerMatrixFit`): the fit keeps the span; every
  held-out member is aggregated and gets its own per-aggregate SVDs.
- **frozen** (`fit_frozen_prolongator`, `FrozenFit`): the fit aggregates the entrywise mean of
  the construction matrices once and keeps, per level, the aggregates and the tentative
  prolongator `P0`; a held-out member only gets each `P0` smoothed with its own level matrix
  and the Galerkin products. This is the prototype's `lsa-fixed`, and what Trilinos MueLu
  calls tentative-prolongator reuse (`tP`).

Min–max over the 5 held-out members; offline is the one fit per size (SA setup of the 8
construction members, the span, and for the frozen arms the coarsening of the mean matrix),
never charged to a member. Iterations, level rows and complexities are equal in both runs.
The machine was shared with other projects' jobs during both (12 hardware threads, the gate
on 4), so the times are upper bounds and compare within one size only: the 16k rows are from
the second run (load average 5 at its start, rising to 17), the 64k rows from the first (load
average 12 to 28). Against the `2ea350f` record of the arms both have, that load inflated
the 64k setup times 3 to 19 times (SA 6 to 9 times, per-matrix damped block 3 to 6, per-matrix
plain CG errors 4.5 to 19) and the solve times 3 to 7 times, unevenly between arms, so the
64k rows do not order the arms on time. The second run's 64k part ran under a load of 20 to
25 and is not quoted.

| Arm | Size | its | offline s | setup ms | solve ms | `C_op` | level rows |
|---|---|---|---|---|---|---|---|
| frozen, damped block r16 | 16k | 11–16 | 1.5 | 57–65 | 9–13 | 2.87 | 16384, 5283, 1180, 260 |
| per-matrix, damped block r16 | 16k | 12–21 | 1.2 | 182–228 | 9–16 | 2.63–3.45 | varies, 3939–5283 at level 1 |
| frozen, plain CG errors r16 | 16k | 13–16 | 1.4 | 81–104 | 12–16 | 3.67 | 16384, 6097, 1656, 268 |
| per-matrix, plain CG errors r16 | 16k | 14–23 | 1.2 | 232–288 | 13–21 | 3.34–3.53 | varies |
| SA, constant only | 16k | 26–58 | – | 28–97 | 12–23 | 1.27–1.35 | varies |
| frozen, damped block r16 | 64k | 12–18 | 15.8 | 528–686 | 164–246 | 2.89 | 65536, 21361, 4451, 852, 189 |
| per-matrix, damped block r16 | 64k | 12–22 | 18.0 | 1939–5608 | 144–354 | 2.49–2.83 | varies, 14346–21361 at level 1 |
| frozen, plain CG errors r16 | 64k | 19–22 | 21.9 | 788–1398 | 341–451 | 3.85 | 65536, 24764, 6716, 1002, 144 |
| per-matrix, plain CG errors r16 | 64k | 20–29 | 29.9 | 3895–19496 | 280–608 | 3.23–3.60 | varies |
| SA, constant only | 64k | 33–74 | – | 732–1562 | 394–695 | 1.29–1.40 | varies |

Every hierarchy stopped on the size limit. A frozen arm has one hierarchy shape for the whole
family (the reference's), so its level rows and `C_op` are one number per size.

- **The frozen damped arm is the prototype's arm.** 11–16 at 16k, as the prototype. At 64k
  it gives 12–18 against the prototype's 11–17, for two measured reasons. First, the depth
  rule: the frozen level 3 has 852 rows, above the limit of 800, so `CoarseSizeLimit` adds a
  fifth level where the prototype stopped at four; at four levels (`LevelCount(4)`) the same
  fit gives 12, 11, 18, 16, 12 instead of 12, 13, 18, 16, 12. Second, the draw of the damped
  block: at four levels the fit seeds 0, 1, 2, 3 give 11–18, 11–17, 11–17 and 11–17, and
  seeds 2 and 3 give the prototype's 11, 11, 17, 15, 11 member by member. The right-hand side
  is not a cause: the prototype's one gives the same counts.
- **Frozen needs no more iterations than per-matrix, and fewer on the hard members.** The
  per-matrix arm coarsens members 102 and 103 to a smaller level 1 (14346 rows against 21361
  at 64k) and pays 19–22 iterations there; the frozen arm keeps the reference's 21361 rows on
  every member and needs 16–18.
- **At 16k, online setup is about 3× lower than per-matrix** (57–65 ms against 182–228 ms
  for the damped block, 81–104 ms against 232–288 ms for plain CG errors), since aggregation
  and the per-aggregate SVDs are gone; it stays above SA's setup because the coarse levels
  are about twice as wide. Setup plus solve at 16k is 66–78 ms against SA's 42–109 ms. At
  64k no ratio is claimed: the quoted rows were taken under load (528–686 ms against
  1939–5608 ms for the damped block), and in the other loaded run the plain CG pair is
  reversed (2547–3881 ms frozen against 1616–3483 ms per-matrix). The prototype's
  quiet-machine figures at 64k were about 200 ms against 800 ms (SA 89 ms). A quiet re-run of
  the 64k rows is open.
- **Offline, the frozen fit costs what the per-matrix fit does** plus one coarsening of the
  mean matrix; both are dominated by the members' SA setups and spans, and the difference
  between the two rows of a pair here is machine noise. Both materialise the pooled dense span
  (`n × 128` here; 1.0 GB at `n = 10^6` in float64, about 3 GB at the peak of the pooling
  SVD). The frozen fit drops it and keeps one entry per dof and level.

### The frozen damped arm on elasticity

`arm_gate.py` with `arm_gate_elasticity.toml` at `d5592bc`: plane-strain elasticity, ν 0.3, 12
stiff discs of modulus `10^U(2, 3)`, given only the matrix (scalar aggregation), 8
construction and 5 held-out members, the anisotropy gate's arm unchanged (damped block of
width 26, 10 sweeps, 16 Ritz vectors per member, η 0.3, `θ` 0.08, the same depth rule).
Iterations, min–max over the held-out members; the machine was shared, so no time is quoted.

| Arm | 16k its | 64k its | `C_op` | level rows at 64k |
|---|---|---|---|---|
| POD-SA frozen, damped block r16 | 136–152 | 165–183 | 1.47, 1.43 | 65160, 7360, 1631, 347 |
| aSA, 2 candidates, trial V(1,1) | 141–155 | 358–402 | 1.30, 1.31 | 65160, 7390, 1032, 188 |
| SA, constant only | 698–765 | 1387–1540 | 1.07 | 65160, 3695, 510 |
| POD-CG, rank 100 | 1343–1430 | not converged in 2000 | 1.03, 1.02 | 65160, 100 |

- The frozen arm's count grows by about 1.2× from 16k to 64k, where aSA with 2 candidates
  (the same level-1 size) grows 2.6× and SA 2×. It is not flat, and it is far from SA with
  the rigid-body modes (15–17, section 5).
- Against section 5's learned arm (2 Ritz vectors per member, 3 columns per aggregate, floor
  10⁻⁶: 68–75 at 16k, 191–209 at 64k) this arm is worse at 16k and better at 64k. They are
  different configurations: here η 0.3 cuts the level-1 space to about 2 columns per
  aggregate out of a 128-column span.

## Open

- S3, the family comparison in dl-experiments, is blocked: the compute machine needs the VPN.
- Every 64k time of the arm gate was measured on a shared machine, the frozen-against-per-matrix
  rows under a load average of 12 to 28; they need a quiet re-run (`arm_gate.toml`) before any
  64k time comparison between arms, the one against aSA included. The prototype's 287–318 ms
  online at 64k is the figure to check.
- The frozen fit still builds the pooled dense span while it runs. Avoiding it needs the local
  SVD without the cross-member orthonormalisation, which gives another `P0`; not tried.
- The torchalg vs PyAMG aSA elasticity gap at 4 candidates.

## Records and regeneration

Every record is in `data/` of this folder or of the study that wrote it, tracked by DVC.

| Figure | Record | Written by |
|---|---|---|
| 1 | `data/rebaseline.jsonl` | scratch `benchmarks/tmp/parametric/rebaseline.py` |
| 2 | `data/learned_safail.jsonl`, `data/baselines_safail.jsonl` | scratch `learned_safail.py`, `baselines_safail.py` |
| 3 | `data/asa_rest.txt`, `data/gate_new.jsonl` | stdout log of a parametric scratch run; plan 09 gate, worktree `torchalg-wt/pod-lp` |
| 4 | `data/grid_ritz_members.jsonl` | plan 09 gate, worktree `torchalg-wt/pod-lp` |
| 5 | `data/elast_16_32.txt`, `data/elast_64.txt` | stdout logs of parametric scratch runs |
| 6 | `../baseline_audit/data/baseline_audit.jsonl` | `benchmarks/studies/baseline_audit` |
| 7 | `../route_a/data/ladder.jsonl` | `benchmarks/studies/route_a` |
| arm gate tables | `data/arm_gate.jsonl` (one run per `header` record: `2ea350f`, then `d5592bc` twice with the frozen arms), `data/arm_gate_runs.log` | `arm_gate.py` with `arm_gate.toml` |
| frozen arm on elasticity | `data/arm_gate_elasticity.jsonl`, `data/arm_gate_runs.log` | `arm_gate.py` with `arm_gate_elasticity.toml` |

```
uv run dvc repro benchmarks/studies/pod_vs_sa/dvc.yaml
```
