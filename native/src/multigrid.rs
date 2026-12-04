//! Multigrid V-, W- and K-cycle apply over a prepared, validated hierarchy.
//!
//! A literal port of the torch cycles (`torchalg.multigrid.cycle`): pre-smooth from the
//! zero guess, then `gamma` rounds of residual `rhs - A x`, restriction `R r`, the
//! recursive coarse correction and `x + P e`, then post-smoothing; the coarsest level
//! solves with the exported LU factors or applies the exported (pseudo-)inverse. Every
//! elementwise expression keeps the torch operand order, so the two paths differ only in
//! the summation order of the products. A cycle writes into a [`Workspace`] allocated once
//! per hierarchy user (a PCG solve, one Python apply), not into fresh vectors per level.
//!
//! A level smooths with symmetric Gauss-Seidel ([`Smoother::GaussSeidel`]) in its prepared
//! order, natural (a sequential recurrence on either path) or multicolour (each colour class
//! one parallel step, see `gauss_seidel`), with forward Gauss-Seidel sweeps before the
//! coarse correction and backward ones after it ([`Smoother::ForwardBackwardGaussSeidel`]),
//! with weighted Jacobi ([`Smoother::Jacobi`]), or with block Gauss-Seidel
//! ([`Smoother::BlockGaussSeidel`]): the right-hand side scaled by the node blocks'
//! pseudo-inverses, then symmetric Gauss-Seidel on the scaled matrix.
//! It transfers through CSR `P` and `R` ([`Transfer::Sparse`]) or one dense basis `Phi`
//! ([`Transfer::Dense`], POD2G).
//!
//! A [`Composite`] (`BootCMatch`) applies several hierarchies over one matrix in sequence,
//! each cycle on the residual the previous ones left, in one call.
//!
//! The K-cycle ([`Gamma::K`], the torch `KCycle`) replaces the coarse solve below every
//! intermediate level with at most two flexible-CG steps preconditioned by the next
//! level's K-cycle, the scalars and the early-stop test in the torch expressions. It
//! depends on its input nonlinearly, so a block runs column by column.
//!
//! # References
//!
//! - Briggs, W. L., Henson, V. E., and `McCormick`, S. F. (2000). *A Multigrid Tutorial*
//!   (2nd ed.). SIAM. The V-cycle and the `gamma`-cycle.
//! - Notay, Y. (2010). An aggregation-based algebraic multigrid method. *ETNA* 37,
//!   123-146. Algorithm 3.2, the K-cycle.
//! - Trottenberg, U., Oosterlee, C. W., and Schüller, A. (2001). *Multigrid*. Academic
//!   Press.
#![forbid(unsafe_code)]

use crate::csr::{Csr, CsrRef, check};
use crate::error::NativeError;
use crate::gauss_seidel::{GaussSeidel, NaturalGaussSeidel, Start, Sweep};
use crate::par::{
    DOT_CHUNK, ROW_MIN, block_row_min, chunks, dense_dot, dot_group, dot_with, entries, groups,
    with_width,
};
use rayon::prelude::*;
use std::sync::Arc;

/// Weighted Jacobi on one level, a literal port of `PreparedJacobi`: a sweep is
/// `x + scale * (rhs - A x)` with `scale = omega / diag(A)` (0 on a near-zero diagonal),
/// and from the zero guess the first sweep is `scale * rhs`.
pub struct Jacobi {
    a: Csr,
    scale: Vec<f64>,
}

impl Jacobi {
    /// Validates that `a` is square and `scale` has one entry per row.
    ///
    /// # Errors
    /// [`NativeError::Length`] on either mismatch.
    pub fn new(a: Csr, scale: &[f64]) -> Result<Self, NativeError> {
        let (n, n_cols) = (a.as_ref().n_rows(), a.as_ref().n_cols());
        check("jacobi matrix columns", n, n_cols)?;
        check("jacobi scale", n, scale.len())?;
        Ok(Self {
            a,
            scale: scale.to_vec(),
        })
    }

    /// `steps` sweeps in place on the row-major `k`-column block `x` from `start`;
    /// `residual` is scratch of `n * k` entries. Column `j` is bitwise the `k = 1`
    /// smoothing of column `j`.
    fn smooth(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
        start: Start,
        steps: usize,
        residual: &mut [f64],
    ) {
        let sweeps = match start {
            Start::Current => steps,
            Start::Zero => {
                let Some(rest) = steps.checked_sub(1) else {
                    x.fill(0.0);
                    return;
                };
                self.update(x, rhs, k, |_, s, b| s * b);
                rest
            }
        };
        let a = self.a.as_ref();
        for _ in 0..sweeps {
            if k == 1 {
                a.residual_into(rhs, x, residual);
            } else {
                a.residual_block_into(rhs, x, k, residual);
            }
            self.update(x, residual, k, |x, s, r| x + s * r);
        }
    }

    /// `x[i, j] = step(x[i, j], scale[i], by[i, j])`, rows split over the current pool.
    fn update(
        &self,
        x: &mut [f64],
        by: &[f64],
        k: usize,
        step: impl Fn(f64, f64, f64) -> f64 + Sync,
    ) {
        if k == 1 {
            // One-entry chunks cost rayon a split per row: 40 against 6 us at n = 50 176.
            x.par_iter_mut()
                .zip(by)
                .zip(&self.scale)
                .with_min_len(ROW_MIN)
                .for_each(|((x, &b), &s)| *x = step(*x, s, b));
            return;
        }
        x.par_chunks_mut(k)
            .zip(by.par_chunks(k))
            .zip(&self.scale)
            .with_min_len(block_row_min(k))
            .for_each(|((x, by), &s)| {
                for (x, &b) in x.iter_mut().zip(by) {
                    *x = step(*x, s, b);
                }
            });
    }
}

/// Block Gauss-Seidel on one level, a literal port of `PreparedBlockGaussSeidel`: node-major
/// blocks of `block` dofs relax as symmetric Gauss-Seidel on `M = D^+ A` (identity diagonal
/// blocks) with right-hand side `D^+ rhs`. The residual of a cycle stays on the level
/// matrix `A`, not `M`.
pub struct BlockGaussSeidel {
    a: Csr,
    /// `D_I^+` per node, row-major `block x block` blocks in node order.
    inverse: Vec<f64>,
    block: usize,
    sweeps: GaussSeidel<u32>,
}

impl BlockGaussSeidel {
    /// Validates that `a` is square, `block` divides its rows, `inverse` holds one
    /// `block x block` block per node and `sweeps` is on a matrix of `a`'s size.
    ///
    /// # Errors
    /// [`NativeError::Length`] on any mismatch.
    pub fn new(
        a: Csr,
        inverse: &[f64],
        block: usize,
        sweeps: GaussSeidel<u32>,
    ) -> Result<Self, NativeError> {
        let (n, n_cols) = (a.as_ref().n_rows(), a.as_ref().n_cols());
        check("block matrix columns", n, n_cols)?;
        check("block size", 1, block.min(1))?;
        check("block rows", 0, n % block)?;
        check("block sweeps", n, sweeps.n())?;
        check("block inverses", n * block, inverse.len())?;
        Ok(Self {
            a,
            inverse: inverse.to_vec(),
            block,
            sweeps,
        })
    }

    /// `out = D^+ rhs` on row-major `k`-column blocks: node `I`'s rows are `D_I^+` times
    /// its `block` rows of `rhs`, one node per task.
    fn scale(&self, rhs: &[f64], k: usize, out: &mut [f64]) {
        let (b, span) = (self.block, self.block * k);
        out.par_chunks_mut(span)
            .zip(rhs.par_chunks(span))
            .zip(self.inverse.par_chunks(b * b))
            .with_min_len(block_row_min(span))
            .for_each(|((out, rhs), inverse)| {
                for (row, out) in inverse.chunks(b).zip(out.chunks_mut(k)) {
                    for (j, o) in out.iter_mut().enumerate() {
                        *o = row.iter().zip(rhs.chunks(k)).map(|(&d, r)| d * r[j]).sum();
                    }
                }
            });
    }

    /// `steps` symmetric block iterations in place on the `k`-column block `x` from
    /// `start`; `scaled` is scratch of `n * k` entries for `D^+ rhs`, `carried` the sweeps'.
    #[allow(clippy::too_many_arguments)]
    fn smooth(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
        start: Start,
        steps: usize,
        scaled: &mut [f64],
        carried: &mut [f64],
    ) -> Result<(), NativeError> {
        let scaled = &mut scaled[..rhs.len()];
        self.scale(rhs, k, scaled);
        if k == 1 {
            self.sweeps
                .smooth_into(scaled, x, start, steps, None, carried)
        } else {
            self.sweeps
                .smooth_block_into(scaled, x, k, start, steps, carried)
        }
    }
}

/// How a non-coarsest level smooths. The smoother owns the level matrix, so the residual
/// products read the very copy the sweeps do.
pub enum Smoother {
    /// Symmetric Gauss-Seidel: the core the standalone smoother runs, so the cycle's
    /// sweeps equal the torch cycle's bitwise.
    GaussSeidel(GaussSeidel<u32>),
    /// Forward sweeps pre-smoothing from zero, backward sweeps post-smoothing (TOMS 2018
    /// Section 7), on the same core swept one direction at a time: the torch
    /// `PreparedForwardBackwardGaussSeidel`, which binds the forward direction to
    /// `smooth_from_zero` and the backward one to `smooth`, as [`Start`] does here. The
    /// torch twin sweeps only the natural order, so the core is a [`NaturalGaussSeidel`].
    ForwardBackwardGaussSeidel(NaturalGaussSeidel<u32>),
    /// Weighted Jacobi.
    Jacobi(Jacobi),
    /// Block Gauss-Seidel: the torch `PreparedBlockGaussSeidel`.
    BlockGaussSeidel(BlockGaussSeidel),
}

/// A row-major dense matrix whose product rows are each one [`dense_dot`].
struct RowMajor {
    rows: usize,
    cols: usize,
    values: Vec<f64>,
}

impl RowMajor {
    fn new(
        what: &'static str,
        rows: usize,
        cols: usize,
        values: Vec<f64>,
    ) -> Result<Self, NativeError> {
        check(what, rows.saturating_mul(cols), values.len())?;
        Ok(Self { rows, cols, values })
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.values[i * self.cols..(i + 1) * self.cols]
    }

    /// `combine(out_i, row_i . x)` per row; each task takes at least [`DOT_CHUNK`]
    /// entries' worth of rows.
    fn product(&self, x: &[f64], out: &mut [f64], combine: impl Fn(&mut f64, f64) + Sync) {
        out.par_iter_mut()
            .enumerate()
            .with_min_len((DOT_CHUNK / self.cols.max(1)).max(1))
            .for_each(|(i, o)| combine(o, dense_dot(self.row(i), x)));
    }

    /// [`Self::product`] on a row-major `k`-column block, each column bitwise its own
    /// product: each row is read once for all columns.
    fn product_block(
        &self,
        x: &[f64],
        out: &mut [f64],
        k: usize,
        combine: impl Fn(&mut f64, f64) + Sync,
    ) {
        out.par_chunks_mut(k)
            .enumerate()
            .with_min_len((DOT_CHUNK / self.cols.saturating_mul(k).max(1)).max(1))
            .for_each(|(i, o)| {
                let row = self.row(i);
                for (s, w) in groups(k) {
                    with_width!(w, W => {
                        let dots = dot_group::<W>(row, |m| entries(x, m * k + s));
                        for j in 0..W {
                            combine(&mut o[s + j], dots[j]);
                        }
                    });
                }
            });
    }
}

/// A dense `n x c` basis `Phi`: prolongation `Phi e` and restriction `Phi^T r`, as
/// `DenseTransferOperator` applies them. `Phi^T` is kept as its own row-major copy, so
/// both products read contiguous rows.
pub struct DenseTransfer {
    phi: RowMajor,
    phi_t: RowMajor,
}

/// Rows of `Phi` transposed per tile. Within a tile, column `j` reads one cache line per
/// row and the next 7 columns reuse those lines, so the live read set is about 64 lines
/// (4 KiB) whatever `c` is, and each destination column gets one contiguous 512 B write
/// run. Untiled alternatives lose: a j-outer loop re-walks all `n` rows per column, a
/// working set of `n` lines (about 3 MiB at n = 50176) evicted before reuse, and an
/// i-outer loop writes `c` streams `n * 8` bytes apart, which map to one L1 set and
/// conflict when `n * 8` is a multiple of the 4 KiB set period. Residual: a power-of-two
/// `c >= 128` maps a tile's rows to few L1 sets, so reads then hit L2, still amortized
/// per line.
const TRANSPOSE_TILE: usize = 64;

impl DenseTransfer {
    /// Copies the row-major `n x c` basis (the one copy of `phi`) and builds its
    /// transpose with sequential reads of `phi`.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `phi` is not `n * c` long.
    pub fn new(n: usize, c: usize, phi: &[f64]) -> Result<Self, NativeError> {
        check("dense prolongation", n.saturating_mul(c), phi.len())?;
        let mut transposed = vec![0.0; phi.len()];
        for (tile, rows) in phi.chunks(TRANSPOSE_TILE * c.max(1)).enumerate() {
            let first = tile * TRANSPOSE_TILE;
            for j in 0..c {
                for (i, row) in rows.chunks_exact(c).enumerate() {
                    transposed[j * n + first + i] = row[j];
                }
            }
        }
        Ok(Self {
            phi: RowMajor::new("dense prolongation", n, c, phi.to_vec())?,
            phi_t: RowMajor::new("dense restriction", c, n, transposed)?,
        })
    }
}

/// The transfers between a level and the next.
pub enum Transfer {
    /// CSR prolongation `P` (`n x n_next`) and restriction `R` (`n_next x n`).
    Sparse {
        /// The prolongation.
        p: Csr,
        /// The restriction.
        r: Csr,
    },
    /// One dense basis, `P = Phi` and `R = Phi^T`.
    Dense(DenseTransfer),
}

impl Transfer {
    /// Checks the transfer against a level of `n` rows; returns the next level's size.
    fn chain(&self, n: usize) -> Result<usize, NativeError> {
        match self {
            Transfer::Sparse { p, r } => {
                let (p, r) = (p.as_ref(), r.as_ref());
                check("prolongation rows", n, p.n_rows())?;
                check("restriction columns", n, r.n_cols())?;
                check("restriction rows", p.n_cols(), r.n_rows())?;
                Ok(p.n_cols())
            }
            Transfer::Dense(dense) => {
                check("prolongation rows", n, dense.phi.rows)?;
                Ok(dense.phi.cols)
            }
        }
    }

    /// Rows of the next level.
    fn coarse_n(&self) -> usize {
        match self {
            Transfer::Sparse { p, .. } => p.as_ref().n_cols(),
            Transfer::Dense(dense) => dense.phi.cols,
        }
    }

    /// `out = R residual` on a row-major `k`-column block.
    fn restrict(&self, residual: &[f64], out: &mut [f64], k: usize) {
        match (self, k) {
            (Transfer::Sparse { r, .. }, 1) => r.as_ref().mul_into(residual, out),
            (Transfer::Sparse { r, .. }, _) => r.as_ref().mul_rows_block_into(0, residual, k, out),
            (Transfer::Dense(dense), 1) => dense.phi_t.product(residual, out, |o, v| *o = v),
            (Transfer::Dense(dense), _) => {
                dense.phi_t.product_block(residual, out, k, |o, v| *o = v);
            }
        }
    }

    /// `x = x + P e` on a row-major `k`-column block, each row's product added as soon as
    /// it is summed.
    fn prolongate_add(&self, e: &[f64], x: &mut [f64], k: usize) {
        match (self, k) {
            (Transfer::Sparse { p, .. }, 1) => p.as_ref().mul_add_into(e, x),
            (Transfer::Sparse { p, .. }, _) => p.as_ref().mul_add_block_into(e, k, x),
            (Transfer::Dense(dense), 1) => dense.phi.product(e, x, |o, v| *o += v),
            (Transfer::Dense(dense), _) => dense.phi.product_block(e, x, k, |o, v| *o += v),
        }
    }
}

/// The sweep direction of [`Smoother::ForwardBackwardGaussSeidel`]: a cycle pre-smooths
/// from zero (forward) and post-smooths from the corrected iterate (backward).
fn pre_or_post(start: Start) -> Sweep {
    match start {
        Start::Zero => Sweep::Forward,
        Start::Current => Sweep::Backward,
    }
}

/// A non-coarsest level: its smoother and transfers to the next level.
pub struct FineLevel {
    smoother: Smoother,
    transfer: Transfer,
}

impl FineLevel {
    /// Bundles one level; dimensions are checked by [`Hierarchy::new`].
    #[must_use]
    pub fn new(smoother: Smoother, transfer: Transfer) -> Self {
        Self { smoother, transfer }
    }

    /// The level matrix.
    fn a(&self) -> CsrRef<'_> {
        match &self.smoother {
            Smoother::GaussSeidel(gs) => gs.matrix(),
            Smoother::ForwardBackwardGaussSeidel(gs) => gs.matrix(),
            Smoother::Jacobi(jacobi) => jacobi.a.as_ref(),
            Smoother::BlockGaussSeidel(block) => block.a.as_ref(),
        }
    }

    fn n(&self) -> usize {
        self.a().n_rows()
    }

    /// `steps` iterations in place on the row-major `k`-column block `x` from `start`;
    /// `carried` is the smoother's scratch of `n * k` entries; `scratch` is another one a
    /// smoother may overwrite (the cycle's residual vector, which is dead until the next
    /// residual product).
    #[allow(clippy::too_many_arguments)]
    fn smooth(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
        start: Start,
        steps: usize,
        carried: &mut [f64],
        scratch: &mut [f64],
    ) {
        // `Hierarchy::new` chains the level sizes and `apply_into` checks `rhs`, `out` and
        // the workspace against them, so every length matches here.
        let done = match (&self.smoother, k) {
            (Smoother::GaussSeidel(gs), 1) => gs.smooth_into(rhs, x, start, steps, None, carried),
            (Smoother::GaussSeidel(gs), _) => {
                gs.smooth_block_into(rhs, x, k, start, steps, carried)
            }
            (Smoother::ForwardBackwardGaussSeidel(gs), 1) => {
                gs.sweep_into(pre_or_post(start), rhs, x, start, steps, carried)
            }
            (Smoother::ForwardBackwardGaussSeidel(gs), _) => {
                gs.sweep_block_into(pre_or_post(start), rhs, x, k, start, steps, carried)
            }
            (Smoother::Jacobi(jacobi), _) => {
                jacobi.smooth(rhs, x, k, start, steps, carried);
                Ok(())
            }
            (Smoother::BlockGaussSeidel(block), _) => {
                block.smooth(rhs, x, k, start, steps, scratch, carried)
            }
        };
        done.expect("level and workspace lengths are checked before a cycle");
    }
}

/// Pivoted dense LU factors of the coarsest matrix, as LAPACK `getrf` returns them, cut
/// into the column blocks [`Lu::substitute`] reads.
pub struct Lu {
    n: usize,
    /// One per [`SUBSTITUTION_BLOCK`] columns, in column order.
    blocks: Vec<FactorBlock>,
    /// 0-based row swaps, applied in order.
    pivots: Vec<usize>,
}

/// The factors in columns `start..start + width`, each part row-major `width` wide: the
/// diagonal tile (rows of the block), the lower panel (every later row) and the upper
/// panel (every earlier row). A substitution step streams one panel front to back
/// instead of one short segment per row of the `n`-wide factors: 1882 rows cold, 4
/// threads, 317 against 422 us.
struct FactorBlock {
    start: usize,
    width: usize,
    diagonal: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl Lu {
    /// Validates the row-major `n x n` factors (unit lower `L` below the diagonal, `U` on
    /// and above it); `pivots` are LAPACK's 1-based row swaps.
    ///
    /// # Errors
    /// [`NativeError::Length`] on a shape mismatch, [`NativeError::Pivot`] on a pivot
    /// outside `1..=n`.
    pub fn new(n: usize, lu: &[f64], pivots: &[i32]) -> Result<Self, NativeError> {
        check("coarse lu", n.saturating_mul(n), lu.len())?;
        check("coarse pivots", n, pivots.len())?;
        let pivots = pivots
            .iter()
            .enumerate()
            .map(|(position, &p)| match usize::try_from(p) {
                Ok(p) if (1..=n).contains(&p) => Ok(p - 1),
                _ => Err(NativeError::Pivot { position }),
            })
            .collect::<Result<_, _>>()?;
        let rows = |rows: std::ops::Range<usize>, columns: std::ops::Range<usize>| {
            rows.flat_map(|i| &lu[i * n + columns.start..i * n + columns.end])
                .copied()
                .collect()
        };
        let blocks = (0..n)
            .step_by(SUBSTITUTION_BLOCK)
            .map(|start| {
                let end = (start + SUBSTITUTION_BLOCK).min(n);
                FactorBlock {
                    start,
                    width: end - start,
                    diagonal: rows(start..end, start..end),
                    lower: rows(end..n, start..end),
                    upper: rows(0..start, start..end),
                }
            })
            .collect();
        Ok(Self { n, blocks, pivots })
    }

    /// `getrs` into `b`: the row swaps, then the unit-lower and upper substitutions.
    fn solve_into(&self, rhs: &[f64], b: &mut [f64]) {
        b.copy_from_slice(rhs);
        for (i, &p) in self.pivots.iter().enumerate() {
            b.swap(i, p);
        }
        self.substitute(b, 1);
    }

    /// [`Self::solve_into`] on a row-major `k`-column block, each column bitwise its own
    /// solve: the factors are read once for all columns.
    fn solve_block_into(&self, rhs: &[f64], b: &mut [f64], k: usize) {
        b.copy_from_slice(rhs);
        for (i, &p) in self.pivots.iter().enumerate() {
            for j in 0..k {
                b.swap(i * k + j, p * k + j);
            }
        }
        self.substitute(b, k);
    }

    /// The unit-lower then the upper substitution on the row-major `k`-column block `b`,
    /// one column block at a time: the block's rows run in order on its diagonal tile,
    /// then every later row (earlier, going up) subtracts its panel row's dot, split over
    /// the pool. A row's dots are over fixed column blocks in a fixed order, so the
    /// result is bitwise the same on any pool size; only the summation order differs from
    /// `getrs`. Row dots over the whole `n`-wide factors on one thread held a 1882-row
    /// solve to 1.99 against LAPACK's 1.16 ms.
    fn substitute(&self, b: &mut [f64], k: usize) {
        // An empty block has no rows to solve; `par_chunks_mut(0)` would panic.
        if k == 0 {
            return;
        }
        let min_len = (DOT_CHUNK / (SUBSTITUTION_BLOCK * k)).max(1);
        for block in &self.blocks {
            let (j0, w) = (block.start, block.width);
            for r in 0..w {
                let (done, at) = b.split_at_mut((j0 + r) * k);
                let row = &block.diagonal[r * w..r * w + r];
                row_dots(row, &done[j0 * k..], k, |j, dot| at[j] -= dot);
            }
            let (done, later) = b.split_at_mut((j0 + w) * k);
            let solved = &done[j0 * k..];
            later
                .par_chunks_mut(k)
                .zip(block.lower.par_chunks(w))
                .with_min_len(min_len)
                .for_each(|(out, row)| row_dots(row, solved, k, |j, dot| out[j] -= dot));
        }
        for block in self.blocks.iter().rev() {
            let (j0, w) = (block.start, block.width);
            for r in (0..w).rev() {
                let (head, after) = b.split_at_mut((j0 + r + 1) * k);
                let row = &block.diagonal[r * w..(r + 1) * w];
                let (pivot, at) = (row[r], &mut head[(j0 + r) * k..]);
                row_dots(&row[r + 1..], after, k, |j, dot| {
                    at[j] = (at[j] - dot) / pivot;
                });
            }
            let (earlier, solved) = b.split_at_mut(j0 * k);
            let solved = &solved[..w * k];
            earlier
                .par_chunks_mut(k)
                .zip(block.upper.par_chunks(w))
                .with_min_len(min_len)
                .for_each(|(out, row)| row_dots(row, solved, k, |j, dot| out[j] -= dot));
        }
    }
}

/// Columns of one factor block of the coarse substitution ([`Lu::substitute`]); 128 and
/// 256 timed alike at 784-1882 rows, 32 and 64 lost (more serial steps and fork-joins).
const SUBSTITUTION_BLOCK: usize = 128;

/// `f(j, row . column j of b)` for each column of the row-major `k`-column block `b`,
/// whose first `row.len()` rows are read; column `j` is bitwise [`dense_dot`].
fn row_dots(row: &[f64], b: &[f64], k: usize, mut f: impl FnMut(usize, f64)) {
    if k == 1 {
        f(0, dense_dot(row, &b[..row.len()]));
        return;
    }
    for (s, w) in groups(k) {
        with_width!(w, W => {
            let dots = dot_group::<W>(row, |m| entries(b, m * k + s));
            for (j, dot) in dots.into_iter().enumerate() {
                f(s + j, dot);
            }
        });
    }
}

/// `inverse @ rhs` with a row-major `n x n` (pseudo-)inverse of the coarsest matrix.
pub struct Inverse(RowMajor);

impl Inverse {
    /// Validates the shape.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `values` is not `n * n` long.
    pub fn new(n: usize, values: &[f64]) -> Result<Self, NativeError> {
        Ok(Self(RowMajor::new(
            "coarse inverse",
            n,
            n,
            values.to_vec(),
        )?))
    }

    fn solve_into(&self, rhs: &[f64], out: &mut [f64]) {
        self.0.product(rhs, out, |o, v| *o = v);
    }

    /// [`Self::solve_into`] on a row-major `k`-column block, each column bitwise its own
    /// product.
    fn solve_block_into(&self, rhs: &[f64], out: &mut [f64], k: usize) {
        self.0.product_block(rhs, out, k, |o, v| *o = v);
    }
}

/// The direct solve of the coarsest level.
pub enum Coarse {
    /// `getrs` with the exported LU factors.
    Lu(Lu),
    /// One product with the exported (pseudo-)inverse.
    Inverse(Inverse),
}

impl Coarse {
    fn n(&self) -> usize {
        match self {
            Coarse::Lu(lu) => lu.n,
            Coarse::Inverse(inverse) => inverse.0.rows,
        }
    }

    fn solve_into(&self, rhs: &[f64], out: &mut [f64]) {
        match self {
            Coarse::Lu(lu) => lu.solve_into(rhs, out),
            Coarse::Inverse(inverse) => inverse.solve_into(rhs, out),
        }
    }

    fn solve_block_into(&self, rhs: &[f64], out: &mut [f64], k: usize) {
        match self {
            Coarse::Lu(lu) => lu.solve_block_into(rhs, out, k),
            Coarse::Inverse(inverse) => inverse.solve_block_into(rhs, out, k),
        }
    }
}

/// How each visit of a level corrects from the next one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gamma {
    /// One correction: the V-cycle.
    V,
    /// Two corrections, the residual recomputed before the second: the W-cycle.
    W,
    /// One correction, solved below every intermediate level by at most two flexible-CG
    /// steps preconditioned by the next level's K-cycle; the second step is skipped once
    /// the residual fell to `threshold` times its start (Notay's K-cycle).
    K {
        /// Notay's `t`: the fraction of the starting residual that ends an inner solve.
        threshold: f64,
    },
}

impl Gamma {
    fn corrections(self) -> usize {
        match self {
            Gamma::V | Gamma::K { .. } => 1,
            Gamma::W => 2,
        }
    }
}

/// One fine level's scratch: its smoother's carried products and residual, and the next
/// level's right-hand side and solution.
struct LevelWork {
    carried: Vec<f64>,
    residual: Vec<f64>,
    coarse_rhs: Vec<f64>,
    coarse_x: Vec<f64>,
}

/// One intermediate level's inner flexible-CG vectors of a K-cycle: `A c`, the residual
/// after the first step, the second cycle `d` and `A d`, and the chunk partials of its
/// dots and norms, so an inner step allocates nothing.
struct KrylovWork {
    v: Vec<f64>,
    tilde: Vec<f64>,
    d: Vec<f64>,
    w: Vec<f64>,
    partials: Vec<f64>,
}

/// [`dot`] with its chunk partials in `partials` (one per [`DOT_CHUNK`] chunk of `a`).
fn dot_in(a: &[f64], b: &[f64], partials: &mut [f64]) -> f64 {
    if a.len() <= DOT_CHUNK {
        return dense_dot(a, b);
    }
    dot_with(a, b, partials)
}

/// Every vector one cycle needs, sized to one hierarchy and block width by
/// [`Hierarchy::block_workspace`], so a solve allocates it once instead of about seven
/// vectors per level per cycle.
pub struct Workspace {
    /// One per fine level, `k` columns wide; one column for a K-cycle.
    levels: Vec<LevelWork>,
    /// A K-cycle's [`KrylovWork`] of fine levels `1..`; empty for V and W.
    krylov: Vec<KrylovWork>,
    /// A K-cycle block's current column of `rhs` and of the result; empty otherwise.
    column_rhs: Vec<f64>,
    column_x: Vec<f64>,
    /// The block width it holds, 1 for [`Hierarchy::workspace`].
    k: usize,
}

/// A prepared hierarchy and the cycle that applies it.
pub struct Hierarchy {
    fine: Vec<FineLevel>,
    coarsest: Coarse,
    gamma: Gamma,
    n_pre: usize,
    n_post: usize,
}

impl Hierarchy {
    /// Checks that consecutive levels chain: `P` is `n x n_next`, `R` is `n_next x n`, and
    /// the coarsest solve matches the last `n_next`. Each `A` is square by construction.
    ///
    /// # Errors
    /// [`NativeError::Length`] at the first dimension that does not chain.
    pub fn new(
        fine: Vec<FineLevel>,
        coarsest: Coarse,
        gamma: Gamma,
        n_pre: usize,
        n_post: usize,
    ) -> Result<Self, NativeError> {
        let mut next = None;
        for level in &fine {
            let n = level.n();
            if let Some(expected) = next {
                check("level matrix", expected, n)?;
            }
            next = Some(level.transfer.chain(n)?);
        }
        if let Some(expected) = next {
            check("coarsest matrix", expected, coarsest.n())?;
        }
        Ok(Self {
            fine,
            coarsest,
            gamma,
            n_pre,
            n_post,
        })
    }

    /// Rows of the finest level.
    #[must_use]
    pub fn n(&self) -> usize {
        self.fine
            .first()
            .map_or_else(|| self.coarsest.n(), FineLevel::n)
    }

    /// The scratch [`Self::apply_into`] needs for this hierarchy.
    #[must_use]
    pub fn workspace(&self) -> Workspace {
        self.block_workspace(1)
    }

    /// The scratch [`Self::apply_block_into`] needs for `k`-column blocks.
    #[must_use]
    pub fn block_workspace(&self, k: usize) -> Workspace {
        let width = self.level_width(k);
        let levels = self
            .fine
            .iter()
            .map(|level| {
                let (n, next) = (level.n() * width, level.transfer.coarse_n() * width);
                LevelWork {
                    carried: vec![0.0; n],
                    residual: vec![0.0; n],
                    coarse_rhs: vec![0.0; next],
                    coarse_x: vec![0.0; next],
                }
            })
            .collect();
        let krylov = self
            .krylov_levels()
            .iter()
            .map(|level| {
                let n = level.n();
                KrylovWork {
                    v: vec![0.0; n],
                    tilde: vec![0.0; n],
                    d: vec![0.0; n],
                    w: vec![0.0; n],
                    partials: vec![0.0; chunks(n)],
                }
            })
            .collect();
        let column = self.column_len(k);
        Workspace {
            levels,
            krylov,
            column_rhs: vec![0.0; column],
            column_x: vec![0.0; column],
            k,
        }
    }

    /// The columns one level workspace holds for a `k`-column apply: a K-cycle runs a
    /// block one column at a time.
    fn level_width(&self, k: usize) -> usize {
        match self.gamma {
            Gamma::V | Gamma::W => k,
            Gamma::K { .. } => 1,
        }
    }

    /// The fine levels a K-cycle solves with inner flexible-CG steps: all but the finest.
    fn krylov_levels(&self) -> &[FineLevel] {
        match self.gamma {
            Gamma::V | Gamma::W => &[],
            Gamma::K { .. } => self.fine.get(1..).unwrap_or_default(),
        }
    }

    /// Entries of the one-column copies a `k`-column K-cycle block runs through.
    fn column_len(&self, k: usize) -> usize {
        match (self.gamma, k) {
            (Gamma::K { .. }, 2..) => self.n(),
            (Gamma::V | Gamma::W | Gamma::K { .. }, _) => 0,
        }
    }

    /// One cycle from the zero guess.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` does not have one entry per finest row.
    pub fn apply(&self, rhs: &[f64]) -> Result<Vec<f64>, NativeError> {
        check("rhs", self.n(), rhs.len())?;
        let mut out = vec![0.0; self.n()];
        self.apply_into(&mut self.workspace(), rhs, &mut out)?;
        Ok(out)
    }

    /// One cycle from the zero guess into `out`, all scratch taken from `work`.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` or `out` does not have one entry per finest row,
    /// or `work` was built for another hierarchy.
    pub fn apply_into(
        &self,
        work: &mut Workspace,
        rhs: &[f64],
        out: &mut [f64],
    ) -> Result<(), NativeError> {
        self.check_block(work, rhs, out, 1)?;
        self.cycle(&self.fine, &mut work.levels, &mut work.krylov, rhs, out, 1);
        Ok(())
    }

    /// One cycle from the zero guess on a row-major `(n, k)` block. Each level matrix,
    /// sweep, transfer and the coarse factors are read once per block, and column `j` of
    /// `out` is bitwise [`Self::apply`] of column `j` of `rhs`: every column keeps its
    /// per-row expressions, operand order, row order and dot lanes. A K-cycle runs the
    /// columns one after another.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` or `out` does not have `n * k` entries, or
    /// `work` was built for another hierarchy or block width.
    pub fn apply_block_into(
        &self,
        work: &mut Workspace,
        rhs: &[f64],
        out: &mut [f64],
        k: usize,
    ) -> Result<(), NativeError> {
        self.check_block(work, rhs, out, k)?;
        match (self.gamma, k) {
            (_, 0) => {}
            (Gamma::V | Gamma::W, _) | (Gamma::K { .. }, 1) => {
                self.cycle(&self.fine, &mut work.levels, &mut work.krylov, rhs, out, k);
            }
            (Gamma::K { .. }, _) => self.columns(work, rhs, out, k),
        }
        Ok(())
    }

    /// The K-cycle of each column of the row-major `k`-column block `rhs` into `out`.
    // shortcut: a K-cycle block runs column by column (each column's inner steps stop on
    // their own); fuse the columns when batched K-cycle solves need the speed.
    fn columns(&self, work: &mut Workspace, rhs: &[f64], out: &mut [f64], k: usize) {
        let Workspace {
            levels,
            krylov,
            column_rhs,
            column_x,
            ..
        } = work;
        for j in 0..k {
            for (c, row) in column_rhs.iter_mut().zip(rhs.chunks_exact(k)) {
                *c = row[j];
            }
            self.cycle(&self.fine, levels, krylov, column_rhs, column_x, 1);
            for (row, &c) in out.chunks_exact_mut(k).zip(column_x.iter()) {
                row[j] = c;
            }
        }
    }

    /// [`Self::apply_block_into`] into a new block.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` does not have `n * k` entries.
    pub fn apply_block(&self, rhs: &[f64], k: usize) -> Result<Vec<f64>, NativeError> {
        let mut out = vec![0.0; self.n().saturating_mul(k)];
        self.apply_block_into(&mut self.block_workspace(k), rhs, &mut out, k)?;
        Ok(out)
    }

    /// The operand and workspace lengths of a `k`-column apply.
    fn check_block(
        &self,
        work: &Workspace,
        rhs: &[f64],
        out: &[f64],
        k: usize,
    ) -> Result<(), NativeError> {
        let len = self.n().saturating_mul(k);
        check("rhs", len, rhs.len())?;
        check("out", len, out.len())?;
        check("workspace columns", k, work.k)?;
        check("workspace levels", self.fine.len(), work.levels.len())?;
        let width = self.level_width(k);
        for (level, scratch) in self.fine.iter().zip(&work.levels) {
            check("workspace rows", level.n() * width, scratch.carried.len())?;
            check(
                "workspace coarse rows",
                level.transfer.coarse_n() * width,
                scratch.coarse_x.len(),
            )?;
        }
        let krylov = self.krylov_levels();
        check("workspace krylov levels", krylov.len(), work.krylov.len())?;
        for (level, scratch) in krylov.iter().zip(&work.krylov) {
            check("workspace krylov rows", level.n(), scratch.v.len())?;
        }
        check("workspace column", self.column_len(k), work.column_x.len())?;
        Ok(())
    }

    /// The cycle from `levels[0]` down on a row-major `k`-column block, written into `x`;
    /// `work` pairs with `levels`, and a K-cycle's `krylov` (one column) with `levels[1..]`.
    fn cycle(
        &self,
        levels: &[FineLevel],
        work: &mut [LevelWork],
        krylov: &mut [KrylovWork],
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
    ) {
        let (Some((level, coarser)), Some((here, deeper))) =
            (levels.split_first(), work.split_first_mut())
        else {
            if k == 1 {
                self.coarsest.solve_into(rhs, x);
            } else {
                self.coarsest.solve_block_into(rhs, x, k);
            }
            return;
        };
        level.smooth(
            rhs,
            x,
            k,
            Start::Zero,
            self.n_pre,
            &mut here.carried,
            &mut here.residual,
        );
        for _ in 0..self.gamma.corrections() {
            if k == 1 {
                level.a().residual_into(rhs, x, &mut here.residual);
            } else {
                level.a().residual_block_into(rhs, x, k, &mut here.residual);
            }
            level
                .transfer
                .restrict(&here.residual, &mut here.coarse_rhs, k);
            match (self.gamma, krylov.split_first_mut()) {
                (Gamma::K { threshold }, Some((inner, rest))) => self.inner_krylov(
                    threshold,
                    coarser,
                    deeper,
                    inner,
                    rest,
                    &here.coarse_rhs,
                    &mut here.coarse_x,
                ),
                // The level above the coarsest, and every V- and W-cycle level, recurse.
                (Gamma::V | Gamma::W | Gamma::K { .. }, _) => self.cycle(
                    coarser,
                    deeper,
                    krylov,
                    &here.coarse_rhs,
                    &mut here.coarse_x,
                    k,
                ),
            }
            level.transfer.prolongate_add(&here.coarse_x, x, k);
        }
        level.smooth(
            rhs,
            x,
            k,
            Start::Current,
            self.n_post,
            &mut here.carried,
            &mut here.residual,
        );
    }

    /// At most two flexible-CG steps from zero on `levels[0]` into `out`, each
    /// preconditioned by one K-cycle from that level; the torch `KCycle._inner_krylov`
    /// literally, its scalars in the same expressions. `inner` is this level's vectors,
    /// `deeper` those of the levels below.
    #[allow(clippy::too_many_arguments)]
    fn inner_krylov(
        &self,
        threshold: f64,
        levels: &[FineLevel],
        work: &mut [LevelWork],
        inner: &mut KrylovWork,
        deeper: &mut [KrylovWork],
        rhs: &[f64],
        out: &mut [f64],
    ) {
        let KrylovWork {
            v,
            tilde,
            d,
            w,
            partials,
        } = inner;
        let a = levels[0].a();
        // `c` lives in `out` until the final combination overwrites it in place.
        self.cycle(levels, work, deeper, rhs, out, 1);
        a.mul_into(out, v);
        let rho1 = dot_in(out, v, partials);
        let alpha1 = dot_in(out, rhs, partials);
        let step = alpha1 / rho1;
        tilde
            .par_iter_mut()
            .zip(rhs)
            .zip(&*v)
            .with_min_len(ROW_MIN)
            .for_each(|((t, b), v)| *t = b - step * v);
        if dot_in(tilde, tilde, partials).sqrt() <= threshold * dot_in(rhs, rhs, partials).sqrt() {
            out.par_iter_mut()
                .with_min_len(ROW_MIN)
                .for_each(|c| *c *= step);
            return;
        }
        self.cycle(levels, work, deeper, tilde, d, 1);
        a.mul_into(d, w);
        let gamma = dot_in(d, v, partials);
        let beta = dot_in(d, w, partials);
        let alpha2 = dot_in(d, tilde, partials);
        let rho2 = beta - gamma * gamma / rho1;
        let along_c = alpha1 / rho1 - gamma * alpha2 / (rho1 * rho2);
        let along_d = alpha2 / rho2;
        out.par_iter_mut()
            .zip(&*d)
            .with_min_len(ROW_MIN)
            .for_each(|(c, d)| *c = along_c * *c + along_d * d);
    }
}

/// A composite of hierarchies over one matrix `A`, a literal port of the torch
/// `BootCMatchPreconditioner.apply`: from `x = 0`, each component cycle of the application
/// order in turn adds its cycle of the current residual, `x = x + cycle_j(rhs - A x)`.
///
/// The first visit's product is on the zero iterate, so it applies the first cycle to
/// `rhs` itself: the torch path's `rhs - A 0` and `0 + c` are those values exactly.
/// Components are shared ([`Arc`]) with the handles they were compiled into, and one
/// may appear more than once in the order (the symmetrized `B_0 .. B_{r-1} .. B_0`).
pub struct Composite {
    a: Csr,
    components: Vec<Arc<Hierarchy>>,
    first: usize,
    rest: Vec<usize>,
}

/// The scratch of one composite apply: one [`Workspace`] per component, the residual and
/// the correction.
pub struct CompositeWorkspace {
    parts: Vec<Workspace>,
    residual: Vec<f64>,
    correction: Vec<f64>,
}

impl Composite {
    /// Checks that `a` is square, every component's finest level has its rows, and
    /// `order` is non-empty and names components only.
    ///
    /// # Errors
    /// [`NativeError::Length`] on a dimension mismatch; [`NativeError::CompositeOrder`] at
    /// the first order entry that is missing or names no component.
    pub fn new(
        a: Csr,
        components: Vec<Arc<Hierarchy>>,
        order: &[usize],
    ) -> Result<Self, NativeError> {
        let n = a.as_ref().n_rows();
        check("composite matrix columns", n, a.as_ref().n_cols())?;
        for component in &components {
            check("composite component rows", n, component.n())?;
        }
        if let Some(position) = order.iter().position(|&j| j >= components.len()) {
            return Err(NativeError::CompositeOrder { position });
        }
        let (&first, rest) = order
            .split_first()
            .ok_or(NativeError::CompositeOrder { position: 0 })?;
        Ok(Self {
            a,
            components,
            first,
            rest: rest.to_vec(),
        })
    }

    /// Rows of `A`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.a.as_ref().n_rows()
    }

    /// The scratch [`Self::apply_into`] needs.
    #[must_use]
    pub fn workspace(&self) -> CompositeWorkspace {
        self.block_workspace(1)
    }

    /// The scratch [`Self::apply_block_into`] needs for `k`-column blocks.
    #[must_use]
    pub fn block_workspace(&self, k: usize) -> CompositeWorkspace {
        CompositeWorkspace {
            parts: self
                .components
                .iter()
                .map(|component| component.block_workspace(k))
                .collect(),
            residual: vec![0.0; self.n() * k],
            correction: vec![0.0; self.n() * k],
        }
    }

    /// One composite apply from the zero guess into `out`.
    ///
    /// # Errors
    /// As [`Self::apply_block_into`] with `k = 1`.
    pub fn apply_into(
        &self,
        work: &mut CompositeWorkspace,
        rhs: &[f64],
        out: &mut [f64],
    ) -> Result<(), NativeError> {
        self.apply_block_into(work, rhs, out, 1)
    }

    /// One composite apply on a row-major `(n, k)` block; column `j` of `out` is bitwise
    /// the one-column apply of column `j` of `rhs`, as every component cycle's is.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` or `out` does not have `n * k` entries, or
    /// `work` was built for another composite or block width.
    pub fn apply_block_into(
        &self,
        work: &mut CompositeWorkspace,
        rhs: &[f64],
        out: &mut [f64],
        k: usize,
    ) -> Result<(), NativeError> {
        let len = self.n().saturating_mul(k);
        check("rhs", len, rhs.len())?;
        check("out", len, out.len())?;
        check("workspace rows", len, work.residual.len())?;
        check(
            "workspace components",
            self.components.len(),
            work.parts.len(),
        )?;
        let CompositeWorkspace {
            parts,
            residual,
            correction,
        } = work;
        self.components[self.first].apply_block_into(&mut parts[self.first], rhs, out, k)?;
        let a = self.a.as_ref();
        for &j in &self.rest {
            if k == 1 {
                a.residual_into(rhs, out, residual);
            } else {
                a.residual_block_into(rhs, out, k, residual);
            }
            self.components[j].apply_block_into(&mut parts[j], residual, correction, k)?;
            out.par_iter_mut()
                .zip(&*correction)
                .with_min_len(ROW_MIN)
                .for_each(|(x, c)| *x += c);
        }
        Ok(())
    }

    /// [`Self::apply_block_into`] into a new block.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` does not have `n * k` entries.
    pub fn apply_block(&self, rhs: &[f64], k: usize) -> Result<Vec<f64>, NativeError> {
        let mut out = vec![0.0; self.n().saturating_mul(k)];
        self.apply_block_into(&mut self.block_workspace(k), rhs, &mut out, k)?;
        Ok(out)
    }
}

/// Hierarchies for tests across the crate.
#[cfg(test)]
pub(crate) mod testing {
    #![allow(clippy::cast_precision_loss)]

    use super::*;
    use crate::csr::Order;

    /// The Gauss-Seidel smoother of `tridiag(-1, 2, -1)` of size `n`.
    fn laplacian(n: usize) -> GaussSeidel<u32> {
        let (crow, col, values) = crate::testing::laplacian(n).into_parts();
        GaussSeidel::new(n, crow, col, &values, 1e-14).unwrap()
    }

    /// Weighted Jacobi with `omega = 2 / 3` on `tridiag(-1, 2, -1)` of size `n`.
    pub(crate) fn jacobi(n: usize) -> Jacobi {
        Jacobi::new(crate::testing::laplacian(n), &vec![1.0 / 3.0; n]).unwrap()
    }

    /// Prolongation and restriction aggregating runs of 8 rows.
    fn transfers(n: usize) -> (Csr, Csr) {
        let coarse = n.div_ceil(8);
        let index = |i: usize| u32::try_from(i).unwrap();
        let crow: Vec<u32> = (0..=n).map(index).collect();
        let to_coarse: Vec<u32> = (0..n).map(|i| index(i / 8)).collect();
        let p = Csr::new((n, coarse), &crow, &to_coarse, &vec![1.0; n], Order::Any).unwrap();
        let r_crow: Vec<u32> = (0..=coarse).map(|j| index((8 * j).min(n))).collect();
        let r_col: Vec<u32> = (0..n).map(index).collect();
        let r = Csr::new((coarse, n), &r_crow, &r_col, &vec![0.125; n], Order::Any).unwrap();
        (p, r)
    }

    /// A dense `n x ceil(n / 8)` basis: the runs-of-8 aggregates plus a small fill.
    pub(crate) fn basis(n: usize) -> (usize, Vec<f64>) {
        let c = n.div_ceil(8);
        let phi = (0..n * c)
            .map(|at| {
                let (i, j) = (at / c, at % c);
                f64::from(u8::from(i / 8 == j)) + 0.01 * ((i + 3 * j) % 7) as f64
            })
            .collect();
        (c, phi)
    }

    /// The smoother and transfer kind of one fine level.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Kind {
        /// Gauss-Seidel with the sparse runs-of-8 transfers.
        GaussSeidelSparse,
        /// Weighted Jacobi with the sparse runs-of-8 transfers.
        JacobiSparse,
        /// Gauss-Seidel with the dense [`basis`].
        GaussSeidelDense,
        /// Weighted Jacobi with the dense [`basis`].
        JacobiDense,
        /// Forward/backward Gauss-Seidel with the sparse runs-of-8 transfers.
        ForwardBackwardSparse,
    }

    /// One fine level of `n` rows of `kind`.
    pub(crate) fn level(n: usize, kind: Kind) -> FineLevel {
        let sparse = || {
            let (p, r) = transfers(n);
            Transfer::Sparse { p, r }
        };
        let dense = || {
            let (c, phi) = basis(n);
            Transfer::Dense(DenseTransfer::new(n, c, &phi).unwrap())
        };
        let (smoother, transfer) = match kind {
            Kind::GaussSeidelSparse => (Smoother::GaussSeidel(laplacian(n)), sparse()),
            Kind::JacobiSparse => (Smoother::Jacobi(jacobi(n)), sparse()),
            Kind::GaussSeidelDense => (Smoother::GaussSeidel(laplacian(n)), dense()),
            Kind::JacobiDense => (Smoother::Jacobi(jacobi(n)), dense()),
            Kind::ForwardBackwardSparse => {
                let (crow, col, values) = crate::testing::laplacian(n).into_parts();
                let gs = NaturalGaussSeidel::new(n, crow, col, &values, 1e-14).unwrap();
                (Smoother::ForwardBackwardGaussSeidel(gs), sparse())
            }
        };
        FineLevel::new(smoother, transfer)
    }

    /// The dense coarsest solve of [`three_level`].
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Dense {
        /// LU factors with row swaps.
        Lu,
        /// An explicit inverse.
        Inverse,
    }

    /// Two Gauss-Seidel levels of `n` and `ceil(n / 8)` rows over a dense coarsest level
    /// of `ceil(n / 64)`, solved as `dense` says.
    pub(crate) fn three_level(n: usize, gamma: Gamma, dense_solve: Dense) -> Hierarchy {
        three_level_of(n, gamma, dense_solve, [Kind::GaussSeidelSparse; 2])
    }

    /// [`three_level`] with the two fine levels of `kinds`.
    pub(crate) fn three_level_of(
        n: usize,
        gamma: Gamma,
        dense_solve: Dense,
        kinds: [Kind; 2],
    ) -> Hierarchy {
        hierarchy_of(n, gamma, dense_solve, &kinds)
    }

    /// Fine levels of `kinds`, of `n` rows and each next one `ceil(m / 8)` of the last `m`, over
    /// the dense coarsest level below them, solved as `dense_solve` says.
    pub(crate) fn hierarchy_of(
        n: usize,
        gamma: Gamma,
        dense_solve: Dense,
        kinds: &[Kind],
    ) -> Hierarchy {
        let sizes: Vec<usize> = std::iter::successors(Some(n), |m| Some(m.div_ceil(8)))
            .take(kinds.len() + 1)
            .collect();
        let nc = sizes[kinds.len()];
        let dense: Vec<f64> = (0..nc * nc)
            .map(|k| match (k / nc, k % nc) {
                (i, j) if i == j => 2.0 + (i % 5) as f64,
                (i, j) => 0.1 * ((i + 2 * j) % 3) as f64 - 0.1,
            })
            .collect();
        let coarsest = match dense_solve {
            Dense::Lu => {
                let pivots: Vec<i32> = (0..nc)
                    .map(|i| {
                        i32::try_from(if i % 2 == 0 { (i + 2).min(nc) } else { i + 1 }).unwrap()
                    })
                    .collect();
                Coarse::Lu(Lu::new(nc, &dense, &pivots).unwrap())
            }
            Dense::Inverse => Coarse::Inverse(Inverse::new(nc, &dense).unwrap()),
        };
        let levels = sizes
            .iter()
            .zip(kinds)
            .map(|(&size, &kind)| level(size, kind))
            .collect();
        Hierarchy::new(levels, coarsest, gamma, 1, 2).unwrap()
    }

    /// A symmetrized composite `B_0, B_1, B_0` over `tridiag(-1, 2, -1)` of size `n`: a
    /// Gauss-Seidel V-cycle with the coarse LU and a W-cycle with the inverse, so that PCG
    /// still converges on it.
    pub(crate) fn composite(n: usize) -> Composite {
        let components = vec![
            Arc::new(three_level(n, Gamma::V, Dense::Lu)),
            Arc::new(three_level(n, Gamma::W, Dense::Inverse)),
        ];
        Composite::new(crate::testing::laplacian(n), components, &[0, 1, 0]).unwrap()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

    use super::*;
    use crate::csr::Order;
    use crate::par::{dot, norm};
    use crate::testing::{bits, on_pool};
    use testing::Dense;

    const TOL: f64 = 1e-14;
    // A = tridiag(-1, 2, -1) on 4 rows; P aggregates pairs, R = P^T.
    const CROW: [u32; 5] = [0, 2, 5, 8, 10];
    const COL: [u32; 10] = [0, 1, 0, 1, 2, 1, 2, 3, 2, 3];
    const VALUES: [f64; 10] = [2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0];

    fn gauss_seidel() -> GaussSeidel<u32> {
        GaussSeidel::new(4, &CROW, &COL, &VALUES, TOL).unwrap()
    }

    fn csr(shape: (usize, usize), crow: &[u32], col: &[u32], values: &[f64]) -> Csr {
        Csr::new(shape, crow, col, values, Order::Any).unwrap()
    }

    fn transfers() -> (Csr, Csr) {
        (
            csr((4, 2), &[0, 1, 2, 3, 4], &[0, 0, 1, 1], &[1.0; 4]),
            csr((2, 4), &[0, 2, 4], &[0, 1, 2, 3], &[1.0; 4]),
        )
    }

    fn gauss_seidel_level(p: Csr, r: Csr) -> FineLevel {
        FineLevel::new(
            Smoother::GaussSeidel(gauss_seidel()),
            Transfer::Sparse { p, r },
        )
    }

    fn two_level(gamma: Gamma, n_pre: usize, n_post: usize) -> Hierarchy {
        let (p, r) = transfers();
        // R A P = [[2, -1], [-1, 2]]; getrf: no swap, L21 = -1/2, U = [[2, -1], [0, 3/2]].
        let lu = Lu::new(2, &[2.0, -1.0, -0.5, 1.5], &[1, 2]).unwrap();
        let level = gauss_seidel_level(p, r);
        Hierarchy::new(vec![level], Coarse::Lu(lu), gamma, n_pre, n_post).unwrap()
    }

    #[test]
    fn coarse_lu_solves_the_galerkin_system() {
        let lu = Lu::new(2, &[2.0, -1.0, -0.5, 1.5], &[1, 2]).unwrap();
        let mut x = [0.0; 2];
        lu.solve_into(&[1.0, 1.0], &mut x);
        assert!((x[0] - 1.0).abs() < 1e-15 && (x[1] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn lu_replays_row_swaps() {
        // A = [[0, 1], [2, 3]]: getrf swaps rows 1 and 2, L21 = 0, U = [[2, 3], [0, 1]].
        let lu = Lu::new(2, &[2.0, 3.0, 0.0, 1.0], &[2, 2]).unwrap();
        // A x = [1, 5] has x = [1, 1].
        let mut x = [0.0; 2];
        lu.solve_into(&[1.0, 5.0], &mut x);
        assert!((x[0] - 1.0).abs() < 1e-15 && (x[1] - 1.0).abs() < 1e-15);
    }

    /// `getrs` as plain row dots over the `n`-wide factors, the substitution order
    /// before the column blocks.
    fn row_dot_solve(n: usize, factors: &[f64], pivots: &[i32], rhs: &[f64]) -> Vec<f64> {
        let mut b = rhs.to_vec();
        for (i, &p) in pivots.iter().enumerate() {
            b.swap(i, usize::try_from(p).unwrap() - 1);
        }
        for i in 0..n {
            b[i] -= crate::par::dense_dot(&factors[i * n..i * n + i], &b[..i]);
        }
        for i in (0..n).rev() {
            let row = &factors[i * n..(i + 1) * n];
            b[i] = (b[i] - crate::par::dense_dot(&row[i + 1..], &b[i + 1..])) / row[i];
        }
        b
    }

    #[test]
    fn blocked_lu_matches_row_dots_and_is_bitwise_across_pools_and_columns() {
        // Three column blocks, the last one partial, and swaps reaching across blocks.
        let n = 2 * SUBSTITUTION_BLOCK + 37;
        let mut factors = crate::testing::seeded(n * n, 3);
        for (i, f) in factors.iter_mut().enumerate() {
            *f = if i / n == i % n {
                4.0 + *f
            } else {
                *f / n as f64
            };
        }
        let pivots: Vec<i32> = (0..n)
            .map(|i| i32::try_from((i * 7 + 3) % (n - i) + i + 1).unwrap())
            .collect();
        let lu = Lu::new(n, &factors, &pivots).unwrap();
        let rhs = crate::testing::seeded(n, 4);
        let want = row_dot_solve(n, &factors, &pivots, &rhs);
        let solve = |threads| {
            on_pool(threads, || {
                let mut x = vec![0.0; n];
                lu.solve_into(&rhs, &mut x);
                x
            })
        };
        let got = solve(1);
        let error = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0, f64::max);
        assert!(error <= 1e-14 * want.iter().fold(0.0, |m: f64, w| m.max(w.abs())));
        for threads in [3, 7] {
            assert_eq!(bits(&solve(threads)), bits(&got), "{threads} threads");
        }
        for k in [3, 9] {
            let block: Vec<f64> = (0..n * k)
                .map(|e| rhs[e / k] * (1.0 + (e % k) as f64))
                .collect();
            let mut out = vec![0.0; n * k];
            on_pool(3, || lu.solve_block_into(&block, &mut out, k));
            for j in 0..k {
                let column: Vec<f64> = block.iter().skip(j).step_by(k).copied().collect();
                let mut one = vec![0.0; n];
                lu.solve_into(&column, &mut one);
                let got: Vec<f64> = out.iter().skip(j).step_by(k).copied().collect();
                assert_eq!(bits(&got), bits(&one), "k {k}, column {j}");
            }
        }
        // An empty block is a no-op, not a zero-width chunking panic.
        lu.solve_block_into(&[], &mut [], 0);
    }

    #[test]
    fn v_cycle_without_smoothing_is_the_coarse_correction() {
        // x = P (R A P)^-1 R b with b = 1: R b = [2, 2], coarse solution [2, 2].
        let h = two_level(Gamma::V, 0, 0);
        assert_eq!(h.apply(&[1.0; 4]).unwrap(), vec![2.0; 4]);
    }

    #[test]
    fn w_cycle_makes_two_corrections() {
        // Second correction: r = b - A [2,2,2,2] = [-1, 1, 1, -1], R r = [0, 0].
        let h = two_level(Gamma::W, 0, 0);
        assert_eq!(h.apply(&[1.0; 4]).unwrap(), vec![2.0; 4]);
    }

    #[test]
    fn smoothed_cycle_matches_the_hand_assembled_one() {
        let hierarchy = two_level(Gamma::V, 1, 2);
        let rhs = [1.0, -2.0, 0.5, 3.0];
        let (gs, (p, r)) = (gauss_seidel(), transfers());
        let x = gs.smooth(&rhs, None, 1, None).unwrap();
        let ax = gs.matrix().mul(&x);
        let residual: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
        let mut correction = vec![0.0; 2];
        hierarchy
            .coarsest
            .solve_into(&r.as_ref().mul(&residual), &mut correction);
        let x: Vec<f64> = x
            .iter()
            .zip(p.as_ref().mul(&correction))
            .map(|(x, p)| x + p)
            .collect();
        let want = gs.smooth(&rhs, Some(&x), 2, None).unwrap();
        assert_eq!(hierarchy.apply(&rhs).unwrap(), want);
    }

    /// `PreparedJacobi.smooth_from_zero` (`x` `None`) or `.smooth`, in torch's operation
    /// order: `x + scale * (rhs - A x)`, from zero first `scale * rhs`.
    fn torch_jacobi(level: &Jacobi, rhs: &[f64], x: Option<&[f64]>, steps: usize) -> Vec<f64> {
        let (mut x, sweeps) = match (x, steps) {
            (Some(x), _) => (x.to_vec(), steps),
            (None, 0) => return vec![0.0; rhs.len()],
            (None, _) => (
                level.scale.iter().zip(rhs).map(|(s, b)| s * b).collect(),
                steps - 1,
            ),
        };
        for _ in 0..sweeps {
            let ax = level.a.as_ref().mul(&x);
            let scaled: Vec<f64> = rhs
                .iter()
                .zip(&ax)
                .zip(&level.scale)
                .map(|((b, a), s)| s * (b - a))
                .collect();
            x = x.iter().zip(&scaled).map(|(x, s)| x + s).collect();
        }
        x
    }

    #[test]
    fn jacobi_smoothing_is_the_torch_sweep() {
        let jacobi = testing::jacobi(5);
        let rhs = [1.0, -2.0, 0.5, 3.0, 0.25];
        let start = [0.5, 0.0, -1.0, 2.0, 1.0];
        let mut residual = vec![f64::NAN; 5];
        for steps in 0..4 {
            let mut x = vec![f64::NAN; 5];
            jacobi.smooth(&rhs, &mut x, 1, Start::Zero, steps, &mut residual);
            assert_eq!(
                x,
                torch_jacobi(&jacobi, &rhs, None, steps),
                "{steps} from zero"
            );
            let mut x = start.to_vec();
            jacobi.smooth(&rhs, &mut x, 1, Start::Current, steps, &mut residual);
            assert_eq!(
                x,
                torch_jacobi(&jacobi, &rhs, Some(&start), steps),
                "{steps}"
            );
        }
    }

    /// Two nodes of two dofs: `D_I^+` row-major per node.
    const BLOCK_INVERSE: [f64; 8] = [0.5, 0.25, -0.125, 0.75, 1.5, -0.5, 0.25, 0.125];

    fn block_level() -> BlockGaussSeidel {
        BlockGaussSeidel::new(
            csr((4, 4), &CROW, &COL, &VALUES),
            &BLOCK_INVERSE,
            2,
            gauss_seidel(),
        )
        .unwrap()
    }

    /// `D^+ rhs` by node, one column of the block at a time, then the plain sweeps.
    fn scale_then_sweep(level: &BlockGaussSeidel, rhs: &[f64], k: usize, steps: usize) -> Vec<f64> {
        let mut scaled = vec![0.0; rhs.len()];
        for (node, inverse) in BLOCK_INVERSE.chunks(4).enumerate() {
            for i in 0..2 {
                for j in 0..k {
                    scaled[(2 * node + i) * k + j] = (0..2)
                        .map(|c| inverse[2 * i + c] * rhs[(2 * node + c) * k + j])
                        .sum();
                }
            }
        }
        let mut x = vec![0.0; rhs.len()];
        let mut carried = vec![0.0; rhs.len()];
        level
            .sweeps
            .smooth_block_into(&scaled, &mut x, k, Start::Zero, steps, &mut carried)
            .unwrap();
        x
    }

    #[test]
    fn block_smoothing_is_the_scaled_right_hand_side_swept() {
        let level = block_level();
        for k in [1, 3] {
            let rhs = crate::testing::seeded(4 * k, 5);
            for steps in 1..4 {
                let mut x = vec![f64::NAN; 4 * k];
                let (mut scaled, mut carried) = (vec![f64::NAN; 4 * k], vec![f64::NAN; 4 * k]);
                level
                    .smooth(
                        &rhs,
                        &mut x,
                        k,
                        Start::Zero,
                        steps,
                        &mut scaled,
                        &mut carried,
                    )
                    .unwrap();
                assert_eq!(
                    bits(&x),
                    bits(&scale_then_sweep(&level, &rhs, k, steps)),
                    "k = {k}, {steps} steps"
                );
            }
        }
    }

    #[test]
    fn block_level_residual_is_on_the_level_matrix() {
        let (p, r) = transfers();
        let level = FineLevel::new(
            Smoother::BlockGaussSeidel(block_level()),
            Transfer::Sparse { p, r },
        );
        assert_eq!(level.n(), 4);
        let x = [1.0, 2.0, 3.0, 4.0];
        let mut residual = [0.0; 4];
        level.a().residual_into(&[0.0; 4], &x, &mut residual);
        assert_eq!(residual.to_vec(), vec![0.0, 0.0, 0.0, -5.0]);
    }

    #[test]
    fn dense_transfer_applies_the_basis_and_its_transpose() {
        let (n, k) = (19, 1);
        let (c, phi) = testing::basis(n);
        let transfer = Transfer::Dense(DenseTransfer::new(n, c, &phi).unwrap());
        assert_eq!(transfer.chain(n), Ok(c));
        let r = crate::testing::seeded(n, 3);
        let mut coarse = vec![f64::NAN; c];
        transfer.restrict(&r, &mut coarse, k);
        for (j, got) in coarse.iter().enumerate() {
            let want: f64 = (0..n).map(|i| phi[i * c + j] * r[i]).sum();
            assert!((got - want).abs() < TOL, "restrict row {j}");
        }
        let start = crate::testing::seeded(n, 4);
        let mut x = start.clone();
        transfer.prolongate_add(&coarse, &mut x, k);
        for (i, got) in x.iter().enumerate() {
            let pe: f64 = (0..c).map(|j| phi[i * c + j] * coarse[j]).sum();
            assert!((got - (start[i] + pe)).abs() < TOL, "prolongate row {i}");
        }
    }

    #[test]
    fn jacobi_dense_cycle_matches_the_hand_assembled_one() {
        // tridiag(-1, 2, -1) on 16 rows, dense basis to 2 rows, coarse solve by inverse.
        let (n, c) = (16, 2);
        let (_, phi) = testing::basis(n);
        let a = crate::testing::laplacian(n);
        let ap: Vec<f64> = (0..c)
            .flat_map(|j| {
                a.as_ref()
                    .mul(&(0..n).map(|i| phi[i * c + j]).collect::<Vec<_>>())
            })
            .collect();
        // Phi^T A Phi, then its 2 x 2 inverse.
        let g = |i: usize, j: usize| (0..n).map(|m| phi[m * c + i] * ap[j * n + m]).sum::<f64>();
        let det = g(0, 0) * g(1, 1) - g(0, 1) * g(1, 0);
        let inverse = [g(1, 1) / det, -g(0, 1) / det, -g(1, 0) / det, g(0, 0) / det];
        let level = testing::level(n, testing::Kind::JacobiDense);
        let h = Hierarchy::new(
            vec![level],
            Coarse::Inverse(Inverse::new(c, &inverse).unwrap()),
            Gamma::V,
            2,
            2,
        )
        .unwrap();
        let jacobi = testing::jacobi(n);
        let rhs = crate::testing::seeded(n, 5);
        let x = torch_jacobi(&jacobi, &rhs, None, 2);
        let residual = a.as_ref().residual(&rhs, &x);
        let restricted: Vec<f64> = (0..c)
            .map(|j| (0..n).map(|i| phi[i * c + j] * residual[i]).sum())
            .collect();
        let e: Vec<f64> = (0..c)
            .map(|i| (0..c).map(|j| inverse[i * c + j] * restricted[j]).sum())
            .collect();
        let x: Vec<f64> = (0..n)
            .map(|i| x[i] + (0..c).map(|j| phi[i * c + j] * e[j]).sum::<f64>())
            .collect();
        let want = torch_jacobi(&jacobi, &rhs, Some(&x), 2);
        let got = h.apply(&rhs).unwrap();
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < TOL));
    }

    #[test]
    fn rejects_jacobi_and_dense_transfer_shapes() {
        let rectangular = csr((2, 4), &[0, 2, 4], &[0, 1, 2, 3], &[1.0; 4]);
        assert!(matches!(
            Jacobi::new(rectangular, &[1.0; 2]),
            Err(NativeError::Length {
                what: "jacobi matrix columns",
                ..
            })
        ));
        assert!(matches!(
            Jacobi::new(crate::testing::laplacian(4), &[1.0; 3]),
            Err(NativeError::Length {
                what: "jacobi scale",
                ..
            })
        ));
        assert!(matches!(
            DenseTransfer::new(4, 2, &[1.0; 7]),
            Err(NativeError::Length {
                what: "dense prolongation",
                ..
            })
        ));
        let (_, phi) = testing::basis(8);
        let level = FineLevel::new(
            Smoother::Jacobi(testing::jacobi(4)),
            Transfer::Dense(DenseTransfer::new(8, 1, &phi).unwrap()),
        );
        let lu = Lu::new(1, &[1.0], &[1]).unwrap();
        assert_eq!(
            Hierarchy::new(vec![level], Coarse::Lu(lu), Gamma::V, 1, 1).err(),
            Some(NativeError::Length {
                what: "prolongation rows",
                expected: 4,
                got: 8
            })
        );
    }

    #[test]
    fn coarse_inverse_matches_the_coarse_lu() {
        // (R A P)^-1 = [[2, -1], [-1, 2]]^-1 = [[2, 1], [1, 2]] / 3.
        let third = 1.0 / 3.0;
        let inverse = Inverse::new(2, &[2.0 * third, third, third, 2.0 * third]).unwrap();
        let two_level_lu = two_level(Gamma::V, 1, 2);
        let (p, r) = transfers();
        let level = gauss_seidel_level(p, r);
        let with_inverse =
            Hierarchy::new(vec![level], Coarse::Inverse(inverse), Gamma::V, 1, 2).unwrap();
        let rhs = [1.0, -2.0, 0.5, 3.0];
        let (got, want) = (
            with_inverse.apply(&rhs).unwrap(),
            two_level_lu.apply(&rhs).unwrap(),
        );
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-14));
    }

    #[test]
    fn rejects_levels_that_do_not_chain() {
        let p = csr((4, 1), &[0, 1, 2, 3, 4], &[0; 4], &[1.0; 4]);
        let r = csr((1, 4), &[0, 4], &[0, 1, 2, 3], &[1.0; 4]);
        let lu = Lu::new(2, &[1.0, 0.0, 0.0, 1.0], &[1, 2]).unwrap();
        let level = gauss_seidel_level(p, r);
        assert_eq!(
            Hierarchy::new(vec![level], Coarse::Lu(lu), Gamma::V, 1, 1).err(),
            Some(NativeError::Length {
                what: "coarsest matrix",
                expected: 1,
                got: 2
            })
        );
    }

    #[test]
    fn rejects_out_of_range_pivots_and_coarse_shapes() {
        assert_eq!(
            Lu::new(1, &[1.0], &[0]).err(),
            Some(NativeError::Pivot { position: 0 })
        );
        assert_eq!(
            Lu::new(usize::MAX, &[], &[]).err(),
            Some(NativeError::Length {
                what: "coarse lu",
                expected: usize::MAX,
                got: 0
            })
        );
        assert_eq!(
            Inverse::new(2, &[1.0; 3]).err(),
            Some(NativeError::Length {
                what: "coarse inverse",
                expected: 4,
                got: 3
            })
        );
    }

    /// The allocating cycle as it was before workspaces: the oracle `apply_into` must
    /// reproduce bitwise.
    fn reference_cycle(h: &Hierarchy, depth: usize, rhs: &[f64]) -> Vec<f64> {
        let Some(level) = h.fine.get(depth) else {
            return match &h.coarsest {
                Coarse::Lu(lu) => {
                    let mut b = vec![0.0; lu.n];
                    lu.solve_into(rhs, &mut b);
                    b
                }
                Coarse::Inverse(inverse) => (0..inverse.0.rows)
                    .map(|i| dense_dot(inverse.0.row(i), rhs))
                    .collect(),
            };
        };
        let smooth = |x: Option<&[f64]>, steps| match &level.smoother {
            Smoother::GaussSeidel(gs) => gs.smooth(rhs, x, steps, None).unwrap(),
            Smoother::ForwardBackwardGaussSeidel(gs) => {
                let (direction, start, mut out) = match x {
                    None => (Sweep::Forward, Start::Zero, vec![0.0; rhs.len()]),
                    Some(x) => (Sweep::Backward, Start::Current, x.to_vec()),
                };
                gs.sweep_into(
                    direction,
                    rhs,
                    &mut out,
                    start,
                    steps,
                    &mut vec![0.0; rhs.len()],
                )
                .unwrap();
                out
            }
            Smoother::Jacobi(jacobi) => torch_jacobi(jacobi, rhs, x, steps),
            Smoother::BlockGaussSeidel(block) => {
                let mut scaled = vec![0.0; rhs.len()];
                block.scale(rhs, 1, &mut scaled);
                block.sweeps.smooth(&scaled, x, steps, None).unwrap()
            }
        };
        let mut x = smooth(None, h.n_pre);
        let coarse_solve = |rhs: &[f64]| match h.gamma {
            Gamma::K { threshold } if depth + 1 < h.fine.len() => {
                reference_inner_krylov(h, threshold, depth + 1, rhs)
            }
            Gamma::V | Gamma::W | Gamma::K { .. } => reference_cycle(h, depth + 1, rhs),
        };
        for _ in 0..h.gamma.corrections() {
            let residual = level.a().residual(rhs, &x);
            let coarse = match &level.transfer {
                Transfer::Sparse { p, r } => {
                    let coarse = coarse_solve(&r.as_ref().mul(&residual));
                    p.as_ref().mul(&coarse)
                }
                Transfer::Dense(dense) => {
                    let restricted: Vec<f64> = (0..dense.phi_t.rows)
                        .map(|j| dense_dot(dense.phi_t.row(j), &residual))
                        .collect();
                    let coarse = coarse_solve(&restricted);
                    (0..dense.phi.rows)
                        .map(|i| dense_dot(dense.phi.row(i), &coarse))
                        .collect()
                }
            };
            for (xi, pe) in x.iter_mut().zip(coarse) {
                *xi += pe;
            }
        }
        smooth(Some(&x), h.n_post)
    }

    /// The torch `KCycle._inner_krylov` with allocating vectors: the oracle of the fused
    /// inner steps.
    fn reference_inner_krylov(
        h: &Hierarchy,
        threshold: f64,
        depth: usize,
        rhs: &[f64],
    ) -> Vec<f64> {
        let a = h.fine[depth].a();
        let scaled = |s: f64, v: &[f64]| v.iter().map(|v| s * v).collect::<Vec<_>>();
        let c = reference_cycle(h, depth, rhs);
        let v = a.mul(&c);
        let (rho1, alpha1) = (dot(&c, &v), dot(&c, rhs));
        let step_v = scaled(alpha1 / rho1, &v);
        let tilde: Vec<f64> = rhs.iter().zip(&step_v).map(|(b, sv)| b - sv).collect();
        if norm(&tilde) <= threshold * norm(rhs) {
            return scaled(alpha1 / rho1, &c);
        }
        let d = reference_cycle(h, depth, &tilde);
        let w = a.mul(&d);
        let (gamma, beta, alpha2) = (dot(&d, &v), dot(&d, &w), dot(&d, &tilde));
        let rho2 = beta - gamma * gamma / rho1;
        let along_c = scaled(alpha1 / rho1 - gamma * alpha2 / (rho1 * rho2), &c);
        let along_d = scaled(alpha2 / rho2, &d);
        along_c.iter().zip(&along_d).map(|(x, y)| x + y).collect()
    }

    /// Every combination of smoother and transfer, on hierarchies whose dense basis sits
    /// on the middle level (a finest dense basis of `3 * DOT_CHUNK` rows is 150 MB).
    const CASES: [(Gamma, Dense, [testing::Kind; 2]); 9] = [
        (Gamma::V, Dense::Lu, [testing::Kind::GaussSeidelSparse; 2]),
        (
            Gamma::K { threshold: 0.25 },
            Dense::Lu,
            [testing::Kind::GaussSeidelSparse; 2],
        ),
        // Every inner solve takes both steps, then stops after one.
        (
            Gamma::K { threshold: 0.0 },
            Dense::Inverse,
            [testing::Kind::JacobiSparse, testing::Kind::JacobiDense],
        ),
        (
            Gamma::K { threshold: 1e6 },
            Dense::Lu,
            [
                testing::Kind::JacobiSparse,
                testing::Kind::GaussSeidelSparse,
            ],
        ),
        (
            Gamma::W,
            Dense::Inverse,
            [testing::Kind::GaussSeidelSparse; 2],
        ),
        (
            Gamma::W,
            Dense::Inverse,
            [testing::Kind::JacobiSparse, testing::Kind::JacobiDense],
        ),
        (
            Gamma::V,
            Dense::Lu,
            [testing::Kind::JacobiSparse, testing::Kind::GaussSeidelDense],
        ),
        (
            Gamma::W,
            Dense::Lu,
            [
                testing::Kind::ForwardBackwardSparse,
                testing::Kind::GaussSeidelSparse,
            ],
        ),
        (
            Gamma::K { threshold: 0.25 },
            Dense::Inverse,
            [testing::Kind::ForwardBackwardSparse; 2],
        ),
    ];

    #[test]
    fn workspace_cycles_equal_the_allocating_cycle_bitwise() {
        let n = 3 * DOT_CHUNK + 5;
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 - 50.0).collect();
        for (gamma, dense, kinds) in CASES {
            let h = testing::three_level_of(n, gamma, dense, kinds);
            let want = bits(&reference_cycle(&h, 0, &rhs));
            let mut work = h.workspace();
            for threads in [1, 3, 7] {
                let got = on_pool(threads, || {
                    let mut out = vec![f64::NAN; n];
                    // Twice through one workspace: a stale workspace must not leak in.
                    h.apply_into(&mut work, &rhs, &mut out).unwrap();
                    h.apply_into(&mut work, &rhs, &mut out).unwrap();
                    out
                });
                assert_eq!(bits(&got), want, "{gamma:?}, {kinds:?}, {threads} threads");
            }
            assert_eq!(bits(&h.apply(&rhs).unwrap()), want);
        }
    }

    #[test]
    fn block_cycle_columns_equal_one_column_cycles_bitwise() {
        let n = 3 * DOT_CHUNK + 5;
        for (gamma, dense, kinds) in CASES {
            let h = testing::three_level_of(n, gamma, dense, kinds);
            for k in [1, 2, 8, 9, 16] {
                let rhs = crate::testing::seeded(n * k, 11);
                let want: Vec<Vec<u64>> = (0..k)
                    .map(|j| {
                        let column: Vec<f64> = rhs.iter().skip(j).step_by(k).copied().collect();
                        bits(&h.apply(&column).unwrap())
                    })
                    .collect();
                let mut work = h.block_workspace(k);
                for threads in [1, 3, 7] {
                    let got = on_pool(threads, || {
                        let mut out = vec![f64::NAN; n * k];
                        // Twice through one workspace: a stale workspace must not leak in.
                        h.apply_block_into(&mut work, &rhs, &mut out, k).unwrap();
                        h.apply_block_into(&mut work, &rhs, &mut out, k).unwrap();
                        out
                    });
                    for (j, want) in want.iter().enumerate() {
                        let column: Vec<f64> = got.iter().skip(j).step_by(k).copied().collect();
                        assert_eq!(
                            &bits(&column),
                            want,
                            "{gamma:?}, {kinds:?}, k {k}, column {j}, {threads} threads"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn nested_k_cycles_equal_the_allocating_cycle_bitwise() {
        let n = 3 * DOT_CHUNK + 5;
        let rhs = crate::testing::seeded(n, 14);
        let kinds = [testing::Kind::GaussSeidelSparse; 3];
        let mut results = Vec::new();
        for threshold in [0.0, 0.25, 1e6] {
            let h = testing::hierarchy_of(n, Gamma::K { threshold }, Dense::Lu, &kinds);
            let want = bits(&reference_cycle(&h, 0, &rhs));
            let mut work = h.workspace();
            for threads in [1, 3, 7] {
                let got = on_pool(threads, || {
                    let mut out = vec![f64::NAN; n];
                    h.apply_into(&mut work, &rhs, &mut out).unwrap();
                    h.apply_into(&mut work, &rhs, &mut out).unwrap();
                    out
                });
                assert_eq!(bits(&got), want, "threshold {threshold}, {threads} threads");
            }
            results.push(want);
        }
        let v = testing::hierarchy_of(n, Gamma::V, Dense::Lu, &kinds);
        results.push(bits(&v.apply(&rhs).unwrap()));
        // Two steps (threshold 0), one step (1e6) and the V-cycle's plain coarse correction
        // differ, so both branches of the inner solve ran.
        let [two, _, one, v] = &results[..] else {
            unreachable!("three thresholds and the V-cycle")
        };
        assert!(two != one && one != v && two != v);
    }

    #[test]
    fn rejects_a_v_cycle_workspace_for_a_k_cycle() {
        let n = 64;
        let k_cycle = testing::three_level(n, Gamma::K { threshold: 0.25 }, Dense::Lu);
        let v_cycle = testing::three_level(n, Gamma::V, Dense::Lu);
        let mut out = vec![0.0; n];
        assert_eq!(
            k_cycle.apply_into(&mut v_cycle.workspace(), &vec![1.0; n], &mut out),
            Err(NativeError::Length {
                what: "workspace krylov levels",
                expected: 1,
                got: 0
            })
        );
        assert!(matches!(
            k_cycle.apply_block_into(
                &mut k_cycle.workspace(),
                &vec![1.0; 2 * n],
                &mut [0.0; 128],
                2
            ),
            Err(NativeError::Length {
                what: "workspace columns",
                ..
            })
        ));
    }

    #[test]
    fn block_cycle_rejects_a_workspace_of_another_width() {
        let h = two_level(Gamma::V, 1, 1);
        let mut out = [0.0; 8];
        assert_eq!(
            h.apply_block_into(&mut h.block_workspace(3), &[1.0; 8], &mut out, 2),
            Err(NativeError::Length {
                what: "workspace columns",
                expected: 2,
                got: 3
            })
        );
        assert!(matches!(
            h.apply_block(&[1.0; 7], 2),
            Err(NativeError::Length { what: "rhs", .. })
        ));
    }

    #[test]
    fn rejects_another_hierarchys_workspace() {
        let h = two_level(Gamma::V, 1, 1);
        let other = testing::three_level(64, Gamma::V, Dense::Lu);
        let mut out = [0.0; 4];
        assert_eq!(
            h.apply_into(&mut other.workspace(), &[1.0; 4], &mut out),
            Err(NativeError::Length {
                what: "workspace levels",
                expected: 1,
                got: 2
            })
        );
        let mut short = [0.0; 3];
        assert!(matches!(
            h.apply_into(&mut h.workspace(), &[1.0; 4], &mut short),
            Err(NativeError::Length { what: "out", .. })
        ));
    }

    /// The torch composite literally: `x = x + cycle_j(rhs - A x)` from `x = 0`, the first
    /// product included, through allocating applies.
    fn reference_composite(c: &Composite, rhs: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; rhs.len()];
        for &j in std::iter::once(&c.first).chain(&c.rest) {
            let correction = c.components[j]
                .apply(&c.a.as_ref().residual(rhs, &x))
                .unwrap();
            x = x.iter().zip(&correction).map(|(x, e)| x + e).collect();
        }
        x
    }

    #[test]
    fn composite_equals_the_unfused_composite_bitwise() {
        let n = 3 * DOT_CHUNK + 5;
        let c = testing::composite(n);
        let rhs = crate::testing::seeded(n, 12);
        let want = bits(&reference_composite(&c, &rhs));
        let mut work = c.workspace();
        for threads in [1, 3, 7] {
            let got = on_pool(threads, || {
                let mut out = vec![f64::NAN; n];
                // Twice through one workspace: a stale workspace must not leak in.
                c.apply_into(&mut work, &rhs, &mut out).unwrap();
                c.apply_into(&mut work, &rhs, &mut out).unwrap();
                out
            });
            assert_eq!(bits(&got), want, "{threads} threads");
        }
    }

    #[test]
    fn composite_block_columns_equal_one_column_applies_bitwise() {
        let n = 3 * DOT_CHUNK + 5;
        let c = testing::composite(n);
        for k in [1, 3, 9] {
            let rhs = crate::testing::seeded(n * k, 13);
            let want: Vec<Vec<u64>> = (0..k)
                .map(|j| {
                    let column: Vec<f64> = rhs.iter().skip(j).step_by(k).copied().collect();
                    bits(&c.apply_block(&column, 1).unwrap())
                })
                .collect();
            let mut work = c.block_workspace(k);
            for threads in [1, 3, 7] {
                let got = on_pool(threads, || {
                    let mut out = vec![f64::NAN; n * k];
                    c.apply_block_into(&mut work, &rhs, &mut out, k).unwrap();
                    out
                });
                for (j, want) in want.iter().enumerate() {
                    let column: Vec<f64> = got.iter().skip(j).step_by(k).copied().collect();
                    assert_eq!(&bits(&column), want, "k {k}, column {j}, {threads} threads");
                }
            }
        }
    }

    #[test]
    fn composite_rejects_bad_orders_sizes_and_workspaces() {
        let component = || Arc::new(testing::three_level(64, Gamma::V, Dense::Lu));
        let a = || crate::testing::laplacian(64);
        for (order, position) in [(&[][..], 0), (&[0, 1][..], 1)] {
            assert!(matches!(
                Composite::new(a(), vec![component()], order),
                Err(NativeError::CompositeOrder { position: p }) if p == position
            ));
        }
        assert!(matches!(
            Composite::new(crate::testing::laplacian(65), vec![component()], &[0]),
            Err(NativeError::Length {
                what: "composite component rows",
                ..
            })
        ));
        let c = Composite::new(a(), vec![component()], &[0, 0]).unwrap();
        let mut out = [0.0; 64];
        assert!(matches!(
            c.apply_into(&mut c.block_workspace(2), &[1.0; 64], &mut out),
            Err(NativeError::Length {
                what: "workspace rows",
                ..
            })
        ));
        assert!(matches!(
            c.apply_into(&mut c.workspace(), &[1.0; 63], &mut out),
            Err(NativeError::Length { what: "rhs", .. })
        ));
    }

    #[test]
    fn rejects_a_short_rhs() {
        assert_eq!(
            two_level(Gamma::V, 1, 1).apply(&[1.0; 3]),
            Err(NativeError::Length {
                what: "rhs",
                expected: 4,
                got: 3
            })
        );
    }

    fn basis(n: usize, c: usize) -> Vec<f64> {
        (0..n * c)
            .map(|i| (i as f64).sin() + 1.0 / (1.0 + i as f64))
            .collect()
    }

    #[test]
    fn dense_transfer_stores_phi_and_its_transpose_bitwise() {
        for (n, c) in [(37, 5), (9, 1), (130, 3), (0, 4), (4, 0)] {
            let phi = basis(n, c);
            let dense = DenseTransfer::new(n, c, &phi).unwrap();
            let reference: Vec<f64> = (0..c)
                .flat_map(|j| (0..n).map(move |i| (i, j)))
                .map(|(i, j)| phi[i * c + j])
                .collect();
            assert_eq!(bits(&dense.phi.values), bits(&phi));
            assert_eq!(bits(&dense.phi_t.values), bits(&reference));
        }
    }

    #[test]
    fn dense_transfer_rejects_a_wrong_length_basis() {
        assert!(DenseTransfer::new(4, 3, &[0.0; 11]).is_err());
    }
}
