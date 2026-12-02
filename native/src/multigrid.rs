//! Multigrid V- and W-cycle apply over a prepared, validated hierarchy.
//!
//! A literal port of the torch cycles (`torchalg.multigrid.cycle`): pre-smooth from the
//! zero guess, then `gamma` rounds of residual `rhs - A x`, restriction `R r`, the
//! recursive coarse correction and `x + P e`, then post-smoothing; the coarsest level
//! solves with the exported LU factors or applies the exported (pseudo-)inverse. Every
//! elementwise expression keeps the torch operand order, so the two paths differ only in
//! the summation order of the products. A cycle writes into a [`Workspace`] allocated once
//! per hierarchy user (a PCG solve, one Python apply), not into fresh vectors per level.
//!
//! Every level smooths with symmetric Gauss-Seidel in its prepared order: natural (a
//! sequential recurrence on either path) or multicolour (each colour class one parallel
//! step, see `gauss_seidel`). Weighted Jacobi is four products per level, which here run on one thread against
//! torch's several, and measured slower than the torch cycle; it stays there.
//!
//! # References
//!
//! - Briggs, W. L., Henson, V. E., and `McCormick`, S. F. (2000). *A Multigrid Tutorial*
//!   (2nd ed.). SIAM. The V-cycle and the `gamma`-cycle.
//! - Trottenberg, U., Oosterlee, C. W., and Schüller, A. (2001). *Multigrid*. Academic
//!   Press.
#![forbid(unsafe_code)]

use crate::csr::{Csr, CsrRef, check};
use crate::error::NativeError;
use crate::gauss_seidel::{Start, SymmetricGaussSeidel};
use crate::par::{DOT_CHUNK, dense_dot, dot_group, entries, groups, with_width};
use rayon::prelude::*;

/// A non-coarsest level: its Gauss-Seidel smoother and transfers to the next level.
///
/// The smoother owns the level matrix, so the residual products read the very copy the
/// sweeps do. It is the same symmetric Gauss-Seidel core the standalone smoother runs, so
/// the cycle's sweeps equal the torch cycle's bitwise.
pub struct FineLevel {
    smoother: SymmetricGaussSeidel<u32>,
    p: Csr,
    r: Csr,
}

impl FineLevel {
    /// Bundles one level; dimensions are checked by [`Hierarchy::new`].
    #[must_use]
    pub fn new(smoother: SymmetricGaussSeidel<u32>, p: Csr, r: Csr) -> Self {
        Self { smoother, p, r }
    }

    /// The level matrix.
    fn a(&self) -> CsrRef<'_> {
        self.smoother.matrix()
    }

    fn n(&self) -> usize {
        self.smoother.n()
    }

    /// The prolongation to this level from the next.
    fn p(&self) -> CsrRef<'_> {
        self.p.as_ref()
    }

    /// The restriction from this level to the next.
    fn r(&self) -> CsrRef<'_> {
        self.r.as_ref()
    }

    /// [`Self::smooth`] on a row-major `k`-column block.
    fn smooth_block(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
        start: Start,
        steps: usize,
        carried: &mut [f64],
    ) {
        self.smoother
            .smooth_block_into(rhs, x, k, start, steps, carried)
            .expect("level and workspace lengths are checked before a cycle");
    }

    /// `steps` symmetric iterations in place on `x` from `start`.
    fn smooth(&self, rhs: &[f64], x: &mut [f64], start: Start, steps: usize, carried: &mut [f64]) {
        // `Hierarchy::new` chains the level sizes and `apply_into` checks `rhs`, `out` and
        // the workspace against them, so every length matches here.
        self.smoother
            .smooth_into(rhs, x, start, steps, None, carried)
            .expect("level and workspace lengths are checked before a cycle");
    }
}

/// Pivoted dense LU factors of the coarsest matrix, as LAPACK `getrf` returns them.
pub struct Lu {
    n: usize,
    /// Row-major `n x n`: unit lower `L` below the diagonal, `U` on and above it.
    factors: Vec<f64>,
    /// 0-based row swaps, applied in order.
    pivots: Vec<usize>,
}

impl Lu {
    /// Validates the factors; `pivots` are LAPACK's 1-based row swaps.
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
        Ok(Self {
            n,
            factors: lu.to_vec(),
            pivots,
        })
    }

    /// `getrs` into `b`: the row swaps, then the unit-lower and upper substitutions.
    fn solve_into(&self, rhs: &[f64], b: &mut [f64]) {
        let n = self.n;
        b.copy_from_slice(rhs);
        for (i, &p) in self.pivots.iter().enumerate() {
            b.swap(i, p);
        }
        for i in 0..n {
            let row = &self.factors[i * n..i * n + i];
            b[i] -= dense_dot(row, &b[..i]);
        }
        for i in (0..n).rev() {
            let row = &self.factors[i * n..(i + 1) * n];
            b[i] = (b[i] - dense_dot(&row[i + 1..], &b[i + 1..])) / row[i];
        }
    }

    /// [`Self::solve_into`] on a row-major `k`-column block, each column bitwise its own
    /// solve: the factors are read once for all columns.
    fn solve_block_into(&self, rhs: &[f64], b: &mut [f64], k: usize) {
        let n = self.n;
        b.copy_from_slice(rhs);
        for (i, &p) in self.pivots.iter().enumerate() {
            for j in 0..k {
                b.swap(i * k + j, p * k + j);
            }
        }
        for i in 0..n {
            let row = &self.factors[i * n..i * n + i];
            for (s, w) in groups(k) {
                with_width!(w, W => {
                    let dots = dot_group::<W>(row, |m| entries(b, m * k + s));
                    for j in 0..W {
                        b[i * k + s + j] -= dots[j];
                    }
                });
            }
        }
        for i in (0..n).rev() {
            let row = &self.factors[i * n..(i + 1) * n];
            for (s, w) in groups(k) {
                with_width!(w, W => {
                    let dots = dot_group::<W>(&row[i + 1..], |m| entries(b, (i + 1 + m) * k + s));
                    for (j, dot) in dots.iter().enumerate() {
                        let at = i * k + s + j;
                        b[at] = (b[at] - dot) / row[i];
                    }
                });
            }
        }
    }
}

/// `inverse @ rhs` with a row-major `n x n` (pseudo-)inverse of the coarsest matrix.
pub struct Inverse {
    n: usize,
    values: Vec<f64>,
}

impl Inverse {
    /// Validates the shape.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `values` is not `n * n` long.
    pub fn new(n: usize, values: &[f64]) -> Result<Self, NativeError> {
        check("coarse inverse", n.saturating_mul(n), values.len())?;
        Ok(Self {
            n,
            values: values.to_vec(),
        })
    }

    fn solve_into(&self, rhs: &[f64], out: &mut [f64]) {
        // Each task takes at least DOT_CHUNK entries' worth of rows.
        out.par_iter_mut()
            .enumerate()
            .with_min_len((DOT_CHUNK / self.n.max(1)).max(1))
            .for_each(|(i, o)| *o = dense_dot(&self.values[i * self.n..(i + 1) * self.n], rhs));
    }

    /// [`Self::solve_into`] on a row-major `k`-column block, each column bitwise its own
    /// product: each inverse row is read once for all columns.
    fn solve_block_into(&self, rhs: &[f64], out: &mut [f64], k: usize) {
        let n = self.n;
        out.par_chunks_mut(k)
            .enumerate()
            .with_min_len((DOT_CHUNK / n.saturating_mul(k).max(1)).max(1))
            .for_each(|(i, o)| {
                let row = &self.values[i * n..(i + 1) * n];
                for (s, w) in groups(k) {
                    with_width!(w, W => {
                        o[s..s + W].copy_from_slice(&dot_group::<W>(row, |m| entries(rhs, m * k + s)));
                    });
                }
            });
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
            Coarse::Inverse(inverse) => inverse.n,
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

/// How many coarse corrections each visit of a level makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gamma {
    /// One correction: the V-cycle.
    V,
    /// Two corrections, the residual recomputed before the second: the W-cycle.
    W,
}

impl Gamma {
    fn corrections(self) -> usize {
        match self {
            Gamma::V => 1,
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

/// Every vector one cycle needs, sized to one hierarchy and block width by
/// [`Hierarchy::block_workspace`], so a solve allocates it once instead of about seven
/// vectors per level per cycle.
pub struct Workspace {
    levels: Vec<LevelWork>,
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
            let (p, r) = (level.p(), level.r());
            check("prolongation rows", n, p.n_rows())?;
            check("restriction columns", n, r.n_cols())?;
            check("restriction rows", p.n_cols(), r.n_rows())?;
            next = Some(p.n_cols());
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
        let levels = self
            .fine
            .iter()
            .map(|level| {
                let (n, next) = (level.n() * k, level.p().n_cols() * k);
                LevelWork {
                    carried: vec![0.0; n],
                    residual: vec![0.0; n],
                    coarse_rhs: vec![0.0; next],
                    coarse_x: vec![0.0; next],
                }
            })
            .collect();
        Workspace { levels, k }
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
        self.cycle(&self.fine, &mut work.levels, rhs, out);
        Ok(())
    }

    /// One cycle from the zero guess on a row-major `(n, k)` block. Each level matrix,
    /// sweep, transfer and the coarse factors are read once per block, and column `j` of
    /// `out` is bitwise [`Self::apply`] of column `j` of `rhs`: every column keeps its
    /// per-row expressions, operand order, row order and dot lanes.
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
        match k {
            0 => {}
            1 => self.cycle(&self.fine, &mut work.levels, rhs, out),
            _ => self.cycle_block(&self.fine, &mut work.levels, rhs, out, k),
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
        for (level, scratch) in self.fine.iter().zip(&work.levels) {
            check("workspace rows", level.n() * k, scratch.carried.len())?;
            check(
                "workspace coarse rows",
                level.p().n_cols() * k,
                scratch.coarse_x.len(),
            )?;
        }
        Ok(())
    }

    /// The cycle from `levels[0]` down, written into `x`; `work` pairs with `levels`.
    fn cycle(&self, levels: &[FineLevel], work: &mut [LevelWork], rhs: &[f64], x: &mut [f64]) {
        let (Some((level, coarser)), Some((here, deeper))) =
            (levels.split_first(), work.split_first_mut())
        else {
            self.coarsest.solve_into(rhs, x);
            return;
        };
        level.smooth(rhs, x, Start::Zero, self.n_pre, &mut here.carried);
        for _ in 0..self.gamma.corrections() {
            level.a().residual_into(rhs, x, &mut here.residual);
            level.r().mul_into(&here.residual, &mut here.coarse_rhs);
            self.cycle(coarser, deeper, &here.coarse_rhs, &mut here.coarse_x);
            level.p().mul_add_into(&here.coarse_x, x);
        }
        level.smooth(rhs, x, Start::Current, self.n_post, &mut here.carried);
    }

    /// [`Self::cycle`] on a row-major `k`-column block.
    fn cycle_block(
        &self,
        levels: &[FineLevel],
        work: &mut [LevelWork],
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
    ) {
        let (Some((level, coarser)), Some((here, deeper))) =
            (levels.split_first(), work.split_first_mut())
        else {
            self.coarsest.solve_block_into(rhs, x, k);
            return;
        };
        level.smooth_block(rhs, x, k, Start::Zero, self.n_pre, &mut here.carried);
        for _ in 0..self.gamma.corrections() {
            level.a().residual_block_into(rhs, x, k, &mut here.residual);
            level
                .r()
                .mul_rows_block_into(0, &here.residual, k, &mut here.coarse_rhs);
            self.cycle_block(coarser, deeper, &here.coarse_rhs, &mut here.coarse_x, k);
            level.p().mul_add_block_into(&here.coarse_x, k, x);
        }
        level.smooth_block(rhs, x, k, Start::Current, self.n_post, &mut here.carried);
    }
}

/// Hierarchies for tests across the crate.
#[cfg(test)]
pub(crate) mod testing {
    #![allow(clippy::cast_precision_loss)]

    use super::*;
    use crate::csr::Order;

    /// The Gauss-Seidel smoother of `tridiag(-1, 2, -1)` of size `n`.
    fn laplacian(n: usize) -> SymmetricGaussSeidel<u32> {
        let (crow, col, values) = crate::testing::laplacian(n).into_parts();
        SymmetricGaussSeidel::new(n, crow, col, &values, 1e-14).unwrap()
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
        let mid = n.div_ceil(8);
        let nc = mid.div_ceil(8);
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
        let levels = [n, mid]
            .into_iter()
            .map(|size| {
                let (p, r) = transfers(size);
                FineLevel::new(laplacian(size), p, r)
            })
            .collect();
        Hierarchy::new(levels, coarsest, gamma, 1, 2).unwrap()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_precision_loss)]

    use super::*;
    use crate::csr::Order;
    use crate::testing::{bits, on_pool};
    use testing::Dense;

    const TOL: f64 = 1e-14;
    // A = tridiag(-1, 2, -1) on 4 rows; P aggregates pairs, R = P^T.
    const CROW: [u32; 5] = [0, 2, 5, 8, 10];
    const COL: [u32; 10] = [0, 1, 0, 1, 2, 1, 2, 3, 2, 3];
    const VALUES: [f64; 10] = [2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0];

    fn gauss_seidel() -> SymmetricGaussSeidel<u32> {
        SymmetricGaussSeidel::new(4, &CROW, &COL, &VALUES, TOL).unwrap()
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

    fn two_level(gamma: Gamma, n_pre: usize, n_post: usize) -> Hierarchy {
        let (p, r) = transfers();
        // R A P = [[2, -1], [-1, 2]]; getrf: no swap, L21 = -1/2, U = [[2, -1], [0, 3/2]].
        let lu = Lu::new(2, &[2.0, -1.0, -0.5, 1.5], &[1, 2]).unwrap();
        let level = FineLevel::new(gauss_seidel(), p, r);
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
        let level = &hierarchy.fine[0];
        let x = gauss_seidel().smooth(&rhs, None, 1, None).unwrap();
        let ax = level.a().mul(&x);
        let r: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
        let mut correction = vec![0.0; 2];
        hierarchy
            .coarsest
            .solve_into(&level.r().mul(&r), &mut correction);
        let x: Vec<f64> = x
            .iter()
            .zip(level.p().mul(&correction))
            .map(|(x, p)| x + p)
            .collect();
        let want = gauss_seidel().smooth(&rhs, Some(&x), 2, None).unwrap();
        assert_eq!(hierarchy.apply(&rhs).unwrap(), want);
    }

    #[test]
    fn coarse_inverse_matches_the_coarse_lu() {
        // (R A P)^-1 = [[2, -1], [-1, 2]]^-1 = [[2, 1], [1, 2]] / 3.
        let third = 1.0 / 3.0;
        let inverse = Inverse::new(2, &[2.0 * third, third, third, 2.0 * third]).unwrap();
        let two_level_lu = two_level(Gamma::V, 1, 2);
        let (p, r) = transfers();
        let level = FineLevel::new(gauss_seidel(), p, r);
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
        let level = FineLevel::new(gauss_seidel(), p, r);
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
                Coarse::Inverse(inverse) => (0..inverse.n)
                    .map(|i| dense_dot(&inverse.values[i * inverse.n..(i + 1) * inverse.n], rhs))
                    .collect(),
            };
        };
        let mut x = level.smoother.smooth(rhs, None, h.n_pre, None).unwrap();
        for _ in 0..h.gamma.corrections() {
            let residual = level.a().residual(rhs, &x);
            let coarse = reference_cycle(h, depth + 1, &level.r().mul(&residual));
            for (xi, pe) in x.iter_mut().zip(level.p().mul(&coarse)) {
                *xi += pe;
            }
        }
        level
            .smoother
            .smooth(rhs, Some(&x), h.n_post, None)
            .unwrap()
    }

    #[test]
    fn workspace_cycles_equal_the_allocating_cycle_bitwise() {
        let n = 3 * DOT_CHUNK + 5;
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 - 50.0).collect();
        for (gamma, dense) in [(Gamma::V, Dense::Lu), (Gamma::W, Dense::Inverse)] {
            let h = testing::three_level(n, gamma, dense);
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
                assert_eq!(bits(&got), want, "{gamma:?}, {threads} threads");
            }
            assert_eq!(bits(&h.apply(&rhs).unwrap()), want);
        }
    }

    #[test]
    fn block_cycle_columns_equal_one_column_cycles_bitwise() {
        let n = 3 * DOT_CHUNK + 5;
        for (gamma, dense) in [(Gamma::V, Dense::Lu), (Gamma::W, Dense::Inverse)] {
            let h = testing::three_level(n, gamma, dense);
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
                            "{gamma:?}, k {k}, column {j}, {threads} threads"
                        );
                    }
                }
            }
        }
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
}
