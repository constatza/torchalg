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

mod coarse;
mod composite;
mod smoother;
mod transfer;
mod workspace;

pub use coarse::{Coarse, Inverse, Lu};
pub use composite::{Composite, CompositeWorkspace};
pub use smoother::{BlockGaussSeidel, Jacobi, Smoother};
pub use transfer::{DenseTransfer, Transfer};
pub use workspace::Workspace;
use workspace::{CycleScratch, Descent, Inner, KrylovWork, LevelWork, Step};

use crate::csr::{CsrRef, check};
use crate::error::NativeError;
use crate::gauss_seidel::{AtomicScratch, Start};
use crate::par::{DOT_CHUNK, ROW_MIN, chunks, dense_dot, dot_with};
use rayon::prelude::*;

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
    pub(super) fn a(&self) -> CsrRef<'_> {
        match &self.smoother {
            Smoother::GaussSeidel(gs) => gs.matrix(),
            Smoother::ForwardBackwardGaussSeidel(gs) => gs.matrix(),
            Smoother::Jacobi(jacobi) => jacobi.a.as_ref(),
            Smoother::BlockGaussSeidel(block) => block.a.as_ref(),
        }
    }

    pub(super) fn n(&self) -> usize {
        self.a().n_rows()
    }
}

/// [`dot`] with its chunk partials in `partials` (one per [`DOT_CHUNK`] chunk of `a`).
fn dot_in(a: &[f64], b: &[f64], partials: &mut [f64]) -> f64 {
    if a.len() <= DOT_CHUNK {
        return dense_dot(a, b);
    }
    dot_with(a, b, partials)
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
        let shape = self.workspace_shape(k);
        let levels = self
            .fine
            .iter()
            .map(|level| {
                let (n, next) = (shape.rows(level), shape.coarse_rows(level));
                LevelWork {
                    carried: vec![0.0; n],
                    atomic: AtomicScratch::new(),
                    residual: vec![0.0; n],
                    coarse_rhs: vec![0.0; next],
                    coarse_x: vec![0.0; next],
                }
            })
            .collect();
        let cycle = match shape.k_cycle {
            None => CycleScratch::Plain,
            Some(KCycleShape {
                levels: inner,
                column,
            }) => CycleScratch::K {
                krylov: inner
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
                    .collect(),
                column_rhs: vec![0.0; column],
                column_x: vec![0.0; column],
            },
        };
        Workspace { levels, cycle, k }
    }

    /// The sizes of a `k`-column workspace: the single source for both building it and
    /// checking one.
    fn workspace_shape(&self, k: usize) -> WorkspaceShape<'_> {
        match self.gamma {
            // A K-cycle runs a block one column at a time; its inner steps sit on every
            // fine level but the finest, and a block of two or more columns copies one
            // column of `rhs` and of the result.
            Gamma::K { .. } => WorkspaceShape {
                width: 1,
                k_cycle: Some(KCycleShape {
                    levels: self.fine.get(1..).unwrap_or_default(),
                    column: if k >= 2 { self.n() } else { 0 },
                }),
            },
            Gamma::V | Gamma::W => WorkspaceShape {
                width: k,
                k_cycle: None,
            },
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
        self.cycle(work.descent(&self.fine), rhs, out, 1);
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
        let Workspace { levels, cycle, .. } = work;
        match (cycle, k) {
            (_, 0) => {}
            (CycleScratch::Plain, _) => {
                let descent = Descent {
                    levels: &self.fine,
                    work: levels,
                    krylov: &mut [],
                };
                self.cycle(descent, rhs, out, k);
            }
            (CycleScratch::K { krylov, .. }, 1) => {
                let descent = Descent {
                    levels: &self.fine,
                    work: levels,
                    krylov,
                };
                self.cycle(descent, rhs, out, 1);
            }
            (
                CycleScratch::K {
                    krylov,
                    column_rhs,
                    column_x,
                },
                _,
            ) => {
                let descent = Descent {
                    levels: &self.fine,
                    work: levels,
                    krylov,
                };
                self.columns(descent, (column_rhs, column_x), rhs, out, k);
            }
        }
        Ok(())
    }

    /// The K-cycle of each column of the row-major `k`-column block `rhs` into `out`, through
    /// the `(rhs, result)` column copies.
    // shortcut: a K-cycle block runs column by column (each column's inner steps stop on
    // their own); fuse the columns when batched K-cycle solves need the speed.
    fn columns(
        &self,
        mut descent: Descent<'_>,
        (column_rhs, column_x): (&mut [f64], &mut [f64]),
        rhs: &[f64],
        out: &mut [f64],
        k: usize,
    ) {
        for j in 0..k {
            for (c, row) in column_rhs.iter_mut().zip(rhs.chunks_exact(k)) {
                *c = row[j];
            }
            self.cycle(descent.reborrow(), column_rhs, column_x, 1);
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
        let shape = self.workspace_shape(k);
        check("workspace levels", self.fine.len(), work.levels.len())?;
        for (level, scratch) in self.fine.iter().zip(&work.levels) {
            check("workspace rows", shape.rows(level), scratch.carried.len())?;
            check(
                "workspace coarse rows",
                shape.coarse_rows(level),
                scratch.coarse_x.len(),
            )?;
        }
        match (&shape.k_cycle, &work.cycle) {
            (None, CycleScratch::Plain) => Ok(()),
            (
                Some(expected),
                CycleScratch::K {
                    krylov,
                    column_rhs,
                    column_x,
                },
            ) => {
                check(
                    "workspace krylov levels",
                    expected.levels.len(),
                    krylov.len(),
                )?;
                for (level, scratch) in expected.levels.iter().zip(krylov) {
                    check("workspace krylov rows", level.n(), scratch.v.len())?;
                }
                check("workspace column rhs", expected.column, column_rhs.len())?;
                check("workspace column", expected.column, column_x.len())
            }
            // A V or W workspace for a K-cycle hierarchy, or the reverse.
            (expected, found) => check(
                "workspace K-cycle scratch",
                usize::from(expected.is_some()),
                usize::from(matches!(found, CycleScratch::K { .. })),
            ),
        }
    }

    /// The cycle from the first level of `descent` down on a row-major `k`-column block,
    /// written into `x`.
    fn cycle(&self, descent: Descent<'_>, rhs: &[f64], x: &mut [f64], k: usize) {
        let Some(Step {
            level,
            here,
            mut below,
            mut inner,
        }) = descent.split_first()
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
            &mut here.atomic,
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
            match (self.gamma, inner.as_mut()) {
                (Gamma::K { threshold }, Some(inner)) => self.inner_krylov(
                    threshold,
                    below.reborrow(),
                    inner,
                    &here.coarse_rhs,
                    &mut here.coarse_x,
                ),
                // The level above the coarsest, and every V- and W-cycle level, recurse.
                (Gamma::V | Gamma::W | Gamma::K { .. }, _) => {
                    self.cycle(below.reborrow(), &here.coarse_rhs, &mut here.coarse_x, k);
                }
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
            &mut here.atomic,
            &mut here.residual,
        );
    }

    /// At most two flexible-CG steps from zero on the first level of `descent` into `out`,
    /// each preconditioned by one K-cycle from that level; the torch
    /// `KCycle._inner_krylov` literally, its scalars in the same expressions. `inner` is
    /// this level's vectors and matrix.
    fn inner_krylov(
        &self,
        threshold: f64,
        mut descent: Descent<'_>,
        inner: &mut Inner<'_>,
        rhs: &[f64],
        out: &mut [f64],
    ) {
        let Inner {
            work:
                KrylovWork {
                    v,
                    tilde,
                    d,
                    w,
                    partials,
                },
            a,
        } = inner;
        // `c` lives in `out` until the final combination overwrites it in place.
        self.cycle(descent.reborrow(), rhs, out, 1);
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
        self.cycle(descent, tilde, d, 1);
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

/// The row counts a [`Workspace`] holds for one hierarchy and block width.
struct WorkspaceShape<'a> {
    /// Columns of each level's vectors.
    width: usize,
    /// A K-cycle's extra vectors; `None` for V and W.
    k_cycle: Option<KCycleShape<'a>>,
}

struct KCycleShape<'a> {
    /// The fine levels with inner steps: all but the finest.
    levels: &'a [FineLevel],
    /// Entries of each one-column copy; zero below two columns.
    column: usize,
}

impl WorkspaceShape<'_> {
    fn rows(&self, level: &FineLevel) -> usize {
        level.n() * self.width
    }

    fn coarse_rows(&self, level: &FineLevel) -> usize {
        level.transfer.coarse_n() * self.width
    }
}

/// Hierarchies for tests across the crate.
#[cfg(test)]
pub(crate) mod testing;

#[cfg(test)]
mod tests;
