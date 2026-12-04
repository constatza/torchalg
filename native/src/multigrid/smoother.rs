use super::FineLevel;
use crate::csr::{Csr, check};
use crate::error::NativeError;
use crate::gauss_seidel::{AtomicScratch, GaussSeidel, NaturalGaussSeidel, Start, Sweep};
use crate::par::{ROW_MIN, block_row_min};
use rayon::prelude::*;

/// Weighted Jacobi on one level, a literal port of `PreparedJacobi`: a sweep is
/// `x + scale * (rhs - A x)` with `scale = omega / diag(A)` (0 on a near-zero diagonal),
/// and from the zero guess the first sweep is `scale * rhs`.
pub struct Jacobi {
    pub(super) a: Csr,
    pub(super) scale: Vec<f64>,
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
    pub(super) fn smooth(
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
    pub(super) a: Csr,
    /// `D_I^+` per node, row-major `block x block` blocks in node order.
    pub(super) inverse: Vec<f64>,
    pub(super) block: usize,
    pub(super) sweeps: GaussSeidel<u32>,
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
    pub(super) fn scale(&self, rhs: &[f64], k: usize, out: &mut [f64]) {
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
    pub(super) fn smooth(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
        start: Start,
        steps: usize,
        scaled: &mut [f64],
        carried: &mut [f64],
        atomic: &mut AtomicScratch,
    ) {
        let scaled = &mut scaled[..rhs.len()];
        self.scale(rhs, k, scaled);
        if k == 1 {
            self.sweeps
                .smooth_into_unchecked(scaled, x, start, steps, None, carried, atomic);
        } else {
            self.sweeps
                .smooth_block_into_unchecked(scaled, x, k, start, steps, carried, atomic);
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

/// The sweep direction of [`Smoother::ForwardBackwardGaussSeidel`]: a cycle pre-smooths
/// from zero (forward) and post-smooths from the corrected iterate (backward).
fn pre_or_post(start: Start) -> Sweep {
    match start {
        Start::Zero => Sweep::Forward,
        Start::Current => Sweep::Backward,
    }
}

impl FineLevel {
    /// `steps` iterations in place on the row-major `k`-column block `x` from `start`;
    /// `carried` is the smoother's scratch of `n * k` entries and `atomic` its level-schedule copies; `scratch` is another one a
    /// smoother may overwrite (the cycle's residual vector, which is dead until the next
    /// residual product).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn smooth(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
        start: Start,
        steps: usize,
        carried: &mut [f64],
        atomic: &mut AtomicScratch,
        scratch: &mut [f64],
    ) {
        // `Hierarchy::new` chains the level sizes and `apply_into` checks `rhs`, `out` and
        // the workspace against them, so every length matches here.
        match (&self.smoother, k) {
            (Smoother::GaussSeidel(gs), 1) => {
                gs.smooth_into_unchecked(rhs, x, start, steps, None, carried, atomic);
            }
            (Smoother::GaussSeidel(gs), _) => {
                gs.smooth_block_into_unchecked(rhs, x, k, start, steps, carried, atomic);
            }
            (Smoother::ForwardBackwardGaussSeidel(gs), 1) => {
                gs.sweep_into_unchecked(pre_or_post(start), rhs, x, start, steps, carried, atomic);
            }
            (Smoother::ForwardBackwardGaussSeidel(gs), _) => {
                gs.sweep_block_into_unchecked(
                    pre_or_post(start),
                    rhs,
                    x,
                    k,
                    start,
                    steps,
                    carried,
                    atomic,
                );
            }
            (Smoother::Jacobi(jacobi), _) => jacobi.smooth(rhs, x, k, start, steps, carried),
            (Smoother::BlockGaussSeidel(block), _) => {
                block.smooth(rhs, x, k, start, steps, scratch, carried, atomic);
            }
        }
    }
}
