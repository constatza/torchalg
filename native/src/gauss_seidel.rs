//! Symmetric Gauss-Seidel on a prepared, validated CSR matrix.
//!
//! One symmetric iteration is a forward sweep over the rows in ascending order then a
//! backward sweep in descending order, each updating `x` in place. Row `i` splits its
//! stored entries by position against the diagonal into `lower = Σ_{j<i} a_ij x_j` and
//! `upper = Σ_{j>i} a_ij x_j`, each summed over ascending columns. The forward sweep
//! sets `x_i = ((b_i - upper) - lower) / a_ii`, which is the torch path's
//! `(D + L) x = b - U x_old` per row; the backward sweep sets
//! `x_i = ((b_i - lower) - upper) / a_ii`. The torch path takes `U x` from a library
//! product and solves with a library substitution, so the two agree to rounding, not
//! bitwise.
//!
//! A row whose diagonal is missing or at most `zero_pivot_tol` in magnitude is frozen
//! to its target, as the torch path's identity rows: `x_i = b_i - upper` forward and
//! `x_i = b_i - lower` backward. A row outside the optional `active` mask keeps its
//! value for the whole call.
//!
//! When both sweeps' dependency levels are wide (mean width at least
//! [`LEVEL_WIDTH_MIN`]) and a pool of more than one thread runs the call, each sweep
//! runs level by level, the rows of one level in parallel. A row's update is the same
//! expression in the same operand order either way, so the result is bitwise the same;
//! `x` and the carried products then live in relaxed `AtomicU64` bits, since `unsafe` is
//! denied and one level's rows are not contiguous.
#![forbid(unsafe_code)]

use crate::csr::{Csr, CsrRef, Order, check};
use crate::error::NativeError;
use crate::levels::{self, Schedule};
use crate::par::{LANES, ROW_MIN, block_row_min, dot_group, entries, groups, with_width};
use crate::trsv::Triangle;
use faer::Index;
use rayon::prelude::*;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Fewest mean rows per level for a level-scheduled sweep. Measured on 2^18 rows in
/// levels of exactly `w` rows at 6 threads: 0.88-1.12x the row sweep at `w = 1024`,
/// 1.38-1.60x at 2048. One level's fork-join costs more than narrower levels save.
pub const LEVEL_WIDTH_MIN: usize = 2048;

/// How a sweep resolves one row.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pivot {
    /// The diagonal is missing or at most `zero_pivot_tol` in magnitude: the row takes its
    /// target unscaled.
    Frozen,
    /// Divide by the stored diagonal.
    Divide(f64),
}

/// An owned, validated CSR matrix with its diagonal split and pivots resolved.
pub struct SymmetricGaussSeidel<I: Index> {
    a: Csr<I>,
    /// Per row, the stored positions `start..lower_end` hold `j < i` and
    /// `upper_start..end` hold `j > i`; precomputed so a sweep never branches per entry.
    /// Positions are below `nnz`, so they keep the index width.
    lower_end: Vec<I>,
    upper_start: Vec<I>,
    pivots: Vec<Pivot>,
    /// Both sweeps' dependency levels, built by the first call that could split them and
    /// kept only when both reach a mean width of `level_width_min` rows.
    levels: OnceLock<Option<Levels>>,
    /// A test override of [`LEVEL_WIDTH_MIN`].
    #[cfg(test)]
    level_width_min: usize,
}

/// The level schedules of the forward (strict lower) and backward (strict upper) sweeps.
struct Levels {
    forward: Schedule,
    backward: Schedule,
}

/// `sum_j values_j x(col_j)` over [`LANES`] interleaved partial sums: the lane split and
/// combine of [`crate::par::dense_dot`], kept a separate kernel because it gathers `x`
/// through `col`.
fn dot<I: Index>(col: &[I], values: &[f64], x: impl Fn(usize) -> f64) -> f64 {
    let mut lanes = [0.0; LANES];
    let (cc, ct) = col.as_chunks::<LANES>();
    let (vc, vt) = values.as_chunks::<LANES>();
    for (c, v) in cc.iter().zip(vc) {
        for l in 0..LANES {
            lanes[l] += v[l] * x(c[l].zx());
        }
    }
    let tail = ct.iter().zip(vt).fold(0.0, |s, (j, a)| s + a * x(j.zx()));
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + tail
}

/// Whether `row` is outside the `active` mask, so a sweep leaves it alone.
fn inactive(active: Option<&[bool]>, row: usize) -> bool {
    active.is_some_and(|mask| !mask[row])
}

impl<I: Index> SymmetricGaussSeidel<I> {
    /// Validates and copies the square matrix; its rows must ascend.
    ///
    /// # Errors
    /// As [`CsrRef::new`] with [`Order::Sorted`]: the first violated CSR invariant, an
    /// unsorted row, or a values array of the wrong length.
    pub fn new<'a>(
        n: usize,
        crow: impl Into<Cow<'a, [I]>>,
        col: impl Into<Cow<'a, [I]>>,
        values: &[f64],
        zero_pivot_tol: f64,
    ) -> Result<Self, NativeError> {
        let owned = Csr::from_cow((n, n), crow.into(), col.into(), values, Order::Sorted)?;
        let a = owned.as_ref();
        let structure = a.structure();
        let mut lower_end = Vec::with_capacity(n);
        let mut upper_start = Vec::with_capacity(n);
        let mut pivots = Vec::with_capacity(n);
        for row in 0..n {
            let split = structure.diagonal_split(row);
            let diagonal = split.diagonal.map_or(0.0, |p| a.values()[p]);
            lower_end.push(I::truncate(split.below.end));
            upper_start.push(I::truncate(split.above.start));
            pivots.push(if diagonal.abs() <= zero_pivot_tol {
                Pivot::Frozen
            } else {
                Pivot::Divide(diagonal)
            });
        }
        Ok(Self {
            a: owned,
            lower_end,
            upper_start,
            pivots,
            levels: OnceLock::new(),
            #[cfg(test)]
            level_width_min: LEVEL_WIDTH_MIN,
        })
    }

    /// The level schedules when both sweeps are wide, built once on first use, so setup
    /// and single-thread calls never pay their `O(nnz)` recurrence (measured +50 % on
    /// construction at lap2d n = 40 000). An allocation failure keeps the row sweep.
    fn levels(&self) -> Option<&Levels> {
        self.levels
            .get_or_init(|| {
                let structure = self.a.as_ref().structure();
                let schedule = |triangle| {
                    Schedule::of_csr(structure, triangle, self.level_width_min())
                        .ok()
                        .flatten()
                };
                Some(Levels {
                    forward: schedule(Triangle::Lower)?,
                    backward: schedule(Triangle::Upper)?,
                })
            })
            .as_ref()
    }

    /// The fewest mean rows per level a kept schedule needs.
    #[cfg(not(test))]
    #[allow(clippy::unused_self)] // `self` carries the override under test
    fn level_width_min(&self) -> usize {
        LEVEL_WIDTH_MIN
    }

    /// The fewest mean rows per level a kept schedule needs: the test override.
    #[cfg(test)]
    fn level_width_min(&self) -> usize {
        self.level_width_min
    }

    /// The number of rows.
    #[must_use]
    pub fn n(&self) -> usize {
        self.pivots.len()
    }

    /// The owned matrix.
    #[must_use]
    pub fn matrix(&self) -> CsrRef<'_, I> {
        self.a.as_ref()
    }

    /// Applies `steps` symmetric iterations in place to the column `x`.
    ///
    /// `x` of `None` starts from zero, which skips the first `U x` product.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs`, `x` or `active` do not have one entry per row.
    pub fn smooth(
        &self,
        rhs: &[f64],
        x: Option<&[f64]>,
        steps: usize,
        active: Option<&[bool]>,
    ) -> Result<Vec<f64>, NativeError> {
        let (mut out, start) = match x {
            Some(start) => (start.to_vec(), Start::Current),
            None => (vec![0.0; self.n()], Start::Zero),
        };
        self.smooth_into(
            rhs,
            &mut out,
            start,
            steps,
            active,
            &mut vec![0.0; self.n()],
        )?;
        Ok(out)
    }

    /// [`Self::smooth`] in place: `x` holds the start under [`Start::Current`] and the
    /// result after; `carried` is scratch of one entry per row.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs`, `active`, `x` or `carried` do not have one entry
    /// per row.
    pub fn smooth_into(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        start: Start,
        steps: usize,
        active: Option<&[bool]>,
        carried: &mut [f64],
    ) -> Result<(), NativeError> {
        check("rhs", self.n(), rhs.len())?;
        if let Some(mask) = active {
            check("active", self.n(), mask.len())?;
        }
        check("x", self.n(), x.len())?;
        check("carried", self.n(), carried.len())?;
        if levels::parallel()
            && let Some(levels) = self.levels()
        {
            self.smooth_levels(levels, rhs, x, start, steps, active);
            return Ok(());
        }
        // `carried[i]` holds the half-row product the next sweep reuses: `upper_i` before a
        // forward sweep, `lower_i` before a backward one (see `sweep`).
        match start {
            Start::Current => {
                for (row, c) in carried.iter_mut().enumerate() {
                    *c = self.part(self.upper(row), |j| x[j]);
                }
            }
            Start::Zero => {
                x.fill(0.0);
                carried.fill(0.0);
            }
        }
        for _ in 0..steps {
            self.sweep(Sweep::Forward, rhs, x, carried, active);
            self.sweep(Sweep::Backward, rhs, x, carried, active);
        }
        Ok(())
    }

    /// [`Self::smooth_into`] level by level on atomic copies of `x` and the carried
    /// products; lengths are checked by the caller.
    fn smooth_levels(
        &self,
        levels: &Levels,
        rhs: &[f64],
        x: &mut [f64],
        start: Start,
        steps: usize,
        active: Option<&[bool]>,
    ) {
        let shared = |v: f64| AtomicU64::new(v.to_bits());
        let load = |v: &AtomicU64| f64::from_bits(v.load(Ordering::Relaxed));
        let rows = (0..self.n()).into_par_iter().with_min_len(ROW_MIN);
        let (xs, carried): (Vec<_>, Vec<_>) = match start {
            Start::Current => rows
                .map(|row| (shared(x[row]), shared(self.part(self.upper(row), |j| x[j]))))
                .unzip(),
            Start::Zero => rows.map(|_| (shared(0.0), shared(0.0))).unzip(),
        };
        for _ in 0..steps {
            for (direction, schedule) in [
                (Sweep::Forward, &levels.forward),
                (Sweep::Backward, &levels.backward),
            ] {
                schedule.for_each_row(|row| {
                    if inactive(active, row) {
                        return;
                    }
                    let first = load(&carried[row]);
                    let (fresh, value) = self.update(direction, row, rhs, first, |j| load(&xs[j]));
                    carried[row].store(fresh.to_bits(), Ordering::Relaxed);
                    xs[row].store(value.to_bits(), Ordering::Relaxed);
                });
            }
        }
        x.par_iter_mut()
            .zip(&xs)
            .with_min_len(ROW_MIN)
            .for_each(|(v, s)| *v = load(s));
    }

    /// Row `row`'s fresh half-row product for `direction` and its new value, given the
    /// carried product `first` and `x` read through `x`.
    fn update(
        &self,
        direction: Sweep,
        row: usize,
        rhs: &[f64],
        first: f64,
        x: impl Fn(usize) -> f64,
    ) -> (f64, f64) {
        let fresh_range = match direction {
            Sweep::Forward => self.lower(row),
            Sweep::Backward => self.upper(row),
        };
        let fresh = self.part(fresh_range, x);
        let value = match self.pivots[row] {
            Pivot::Frozen => rhs[row] - first,
            Pivot::Divide(diagonal) => ((rhs[row] - first) - fresh) / diagonal,
        };
        (fresh, value)
    }

    /// The stored positions of row `row`'s entries left of the diagonal.
    fn lower(&self, row: usize) -> Range<usize> {
        self.a.as_ref().structure().crow()[row].zx()..self.lower_end[row].zx()
    }

    /// The stored positions of row `row`'s entries right of the diagonal.
    fn upper(&self, row: usize) -> Range<usize> {
        self.upper_start[row].zx()..self.a.as_ref().structure().crow()[row + 1].zx()
    }

    /// `sum_j a_ij x_j` over the stored positions `range`.
    fn part(&self, range: Range<usize>, x: impl Fn(usize) -> f64) -> f64 {
        let a = self.a.as_ref();
        dot(&a.structure().col()[range.clone()], &a.values()[range], x)
    }

    /// One sweep, computing only the half-row product whose columns it has updated.
    ///
    /// Forward row `i` reads `upper_i = Σ_{j>i} a_ij x_j` from `carried`: those rows last
    /// changed in the previous backward sweep, which computed exactly this sum after
    /// them. It computes `lower_i` over the rows it has just updated and leaves it in
    /// `carried`, where the backward sweep finds it unchanged: rows `j < i` are updated
    /// only after row `i` going backward. The backward sweep mirrors this, so each
    /// iteration touches every stored entry once and each value equals a fresh product.
    fn sweep(
        &self,
        direction: Sweep,
        rhs: &[f64],
        x: &mut [f64],
        carried: &mut [f64],
        active: Option<&[bool]>,
    ) {
        let mut visit = |row: usize| {
            if inactive(active, row) {
                return;
            }
            let (fresh, value) = self.update(direction, row, rhs, carried[row], |j| x[j]);
            carried[row] = fresh;
            x[row] = value;
        };
        match direction {
            Sweep::Forward => (0..self.n()).for_each(&mut visit),
            Sweep::Backward => (0..self.n()).rev().for_each(&mut visit),
        }
    }

    /// [`Self::smooth_into`] on a row-major `(n, k)` block without an `active` mask: each
    /// row's stored entries are read once for all `k` columns, and column `j` of the
    /// result is bitwise the one-column smooth of `rhs[:, j]`, since every column keeps
    /// its own per-row expression, operand order and row order.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs`, `x` or `carried` do not have `n * k` entries.
    pub fn smooth_block_into(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
        start: Start,
        steps: usize,
        carried: &mut [f64],
    ) -> Result<(), NativeError> {
        let len = self.n().saturating_mul(k);
        check("rhs", len, rhs.len())?;
        check("x", len, x.len())?;
        check("carried", len, carried.len())?;
        if k == 0 {
            return Ok(());
        }
        if levels::parallel()
            && let Some(levels) = self.levels()
        {
            self.smooth_block_levels(levels, rhs, x, k, start, steps);
            return Ok(());
        }
        match start {
            Start::Current => self.upper_block_into(x, k, carried),
            Start::Zero => {
                x.fill(0.0);
                carried.fill(0.0);
            }
        }
        for _ in 0..steps {
            for direction in [Sweep::Forward, Sweep::Backward] {
                let mut visit = |row: usize| {
                    for (s, w) in groups(k) {
                        with_width!(w, W => {
                            let at = row * k + s;
                            let (fresh, value) = self.update_group::<W>(
                                direction,
                                row,
                                entries(rhs, at),
                                entries(carried, at),
                                |c| entries(x, c * k + s),
                            );
                            carried[at..at + W].copy_from_slice(&fresh);
                            x[at..at + W].copy_from_slice(&value);
                        });
                    }
                };
                match direction {
                    Sweep::Forward => (0..self.n()).for_each(&mut visit),
                    Sweep::Backward => (0..self.n()).rev().for_each(&mut visit),
                }
            }
        }
        Ok(())
    }

    /// [`Self::smooth_block_into`] level by level on atomic copies, as
    /// [`Self::smooth_levels`]; lengths are checked by the caller.
    fn smooth_block_levels(
        &self,
        levels: &Levels,
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
        start: Start,
        steps: usize,
    ) {
        let shared = |v: f64| AtomicU64::new(v.to_bits());
        let load = |v: &AtomicU64| f64::from_bits(v.load(Ordering::Relaxed));
        let mut upper = vec![0.0; x.len()];
        if start == Start::Current {
            self.upper_block_into(x, k, &mut upper);
        } else {
            x.fill(0.0);
        }
        let atomic = |v: &[f64]| -> Vec<AtomicU64> {
            v.par_iter()
                .with_min_len(ROW_MIN)
                .map(|&e| shared(e))
                .collect()
        };
        let (xs, carried) = (atomic(x), atomic(&upper));
        for _ in 0..steps {
            for (direction, schedule) in [
                (Sweep::Forward, &levels.forward),
                (Sweep::Backward, &levels.backward),
            ] {
                schedule.for_each_row(|row| {
                    for (s, w) in groups(k) {
                        with_width!(w, W => {
                            let at = row * k + s;
                            let first = std::array::from_fn(|j| load(&carried[at + j]));
                            let target = entries(rhs, at);
                            let (fresh, value) = self.update_group::<W>(
                                direction,
                                row,
                                target,
                                first,
                                |c| std::array::from_fn(|j| load(&xs[c * k + s + j])),
                            );
                            for j in 0..W {
                                carried[at + j].store(fresh[j].to_bits(), Ordering::Relaxed);
                                xs[at + j].store(value[j].to_bits(), Ordering::Relaxed);
                            }
                        });
                    }
                });
            }
        }
        x.par_iter_mut()
            .zip(&xs)
            .with_min_len(ROW_MIN)
            .for_each(|(v, s)| *v = load(s));
    }

    /// `carried = U x` per column of the row-major `(n, k)` block `x`, rows in parallel:
    /// the product a forward sweep from [`Start::Current`] reads.
    fn upper_block_into(&self, x: &[f64], k: usize, carried: &mut [f64]) {
        carried
            .par_chunks_mut(k)
            .enumerate()
            .with_min_len(block_row_min(k))
            .for_each(|(row, out)| {
                for (s, w) in groups(k) {
                    with_width!(w, W => {
                        let upper = self.part_group::<W>(self.upper(row), |c| entries(x, c * k + s));
                        out[s..s + W].copy_from_slice(&upper);
                    });
                }
            });
    }

    /// [`Self::update`] for `W` columns at once: the fresh half-row products and new
    /// values of row `row`, given its targets, carried products and the block read
    /// through `x` (column index to that row's `W` entries).
    fn update_group<const W: usize>(
        &self,
        direction: Sweep,
        row: usize,
        rhs: [f64; W],
        first: [f64; W],
        x: impl Fn(usize) -> [f64; W],
    ) -> ([f64; W], [f64; W]) {
        let fresh_range = match direction {
            Sweep::Forward => self.lower(row),
            Sweep::Backward => self.upper(row),
        };
        let fresh = self.part_group::<W>(fresh_range, x);
        let value = match self.pivots[row] {
            Pivot::Frozen => std::array::from_fn(|j| rhs[j] - first[j]),
            Pivot::Divide(diagonal) => {
                std::array::from_fn(|j| ((rhs[j] - first[j]) - fresh[j]) / diagonal)
            }
        };
        (fresh, value)
    }

    /// [`Self::part`] for `W` columns at once, each column bitwise its own [`Self::part`].
    fn part_group<const W: usize>(
        &self,
        range: Range<usize>,
        x: impl Fn(usize) -> [f64; W],
    ) -> [f64; W] {
        let a = self.a.as_ref();
        let col = &a.structure().col()[range.clone()];
        dot_group(&a.values()[range], |m| x(col[m].zx()))
    }
}

/// Where [`SymmetricGaussSeidel::smooth_into`] starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// From zero, which skips the first `U x` product.
    Zero,
    /// From the values already in `x`.
    Current,
}

/// Which way a sweep runs through the rows.
#[derive(Clone, Copy)]
enum Sweep {
    Forward,
    Backward,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{bits, each_pool, grid, seeded};

    const TOL: f64 = 1e-14;

    // A = [[4, -1, 0], [-1, 4, -1], [0, -1, 4]].
    fn tridiagonal() -> SymmetricGaussSeidel<u32> {
        SymmetricGaussSeidel::new(
            3,
            &[0, 2, 5, 7],
            &[0, 1, 0, 1, 2, 1, 2],
            &[4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0],
            TOL,
        )
        .unwrap()
    }

    fn assert_close(got: &[f64], want: &[f64]) {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < 1e-14, "{i}: {g} != {w}");
        }
    }

    #[test]
    fn one_iteration_from_zero_matches_hand_sweep() {
        // Forward: x0 = 1/4, x1 = (1 + 1/4)/4 = 5/16, x2 = (1 + 5/16)/4 = 21/64.
        // Backward: x2 = (1 + 5/16)/4 = 21/64, x1 = (1 + 1/4 + 21/64)/4 = 101/256,
        // x0 = (1 + 101/256)/4 = 357/1024.
        let gs = tridiagonal();
        let x = gs.smooth(&[1.0; 3], None, 1, None).unwrap();
        assert_close(&x, &[357.0 / 1024.0, 101.0 / 256.0, 21.0 / 64.0]);
    }

    #[test]
    fn inactive_rows_keep_their_value() {
        let gs = tridiagonal();
        let x = gs
            .smooth(
                &[1.0; 3],
                Some(&[7.0, 0.0, 0.0]),
                3,
                Some(&[false, true, true]),
            )
            .unwrap();
        assert!((x[0] - 7.0).abs() < f64::EPSILON);
        // Rows 1 and 2 converge on the system with x0 = 7 fixed.
        assert!((4.0 * x[1] - x[2] - 8.0).abs() < 1e-2);
    }

    #[test]
    fn zero_pivot_row_freezes_to_its_target() {
        // Row 1's diagonal is zero: forward x1 = b1 - upper = 1 - (-1)(0) = 1.
        let gs = SymmetricGaussSeidel::<u32>::new(
            3,
            &[0, 2, 5, 7],
            &[0, 1, 0, 1, 2, 1, 2],
            &[4.0, -1.0, -1.0, 0.0, -1.0, -1.0, 4.0],
            TOL,
        )
        .unwrap();
        assert!(gs.pivots.contains(&Pivot::Frozen));
        let x = gs.smooth(&[1.0; 3], None, 1, None).unwrap();
        // Forward: x0 = 1/4, x1 = 1, x2 = 2/4. Backward: x2 = 2/4,
        // x1 = b1 - lower = 1 + 1/4, x0 = (1 + 5/4)/4.
        assert_close(&x, &[9.0 / 16.0, 1.25, 0.5]);
    }

    #[test]
    fn missing_diagonal_is_a_zero_pivot() {
        let gs =
            SymmetricGaussSeidel::<u32>::new(2, &[0, 1, 2], &[1, 1], &[1.0, 2.0], TOL).unwrap();
        assert!(gs.pivots.contains(&Pivot::Frozen));
    }

    /// The textbook sweep: both half-row products computed fresh for every row.
    fn naive(
        gs: &SymmetricGaussSeidel<u32>,
        rhs: &[f64],
        x: &mut [f64],
        steps: usize,
        active: &[bool],
    ) {
        for _ in 0..steps {
            for backward in [false, true] {
                let rows: Vec<usize> = if backward {
                    (0..gs.n()).rev().collect()
                } else {
                    (0..gs.n()).collect()
                };
                for row in rows.into_iter().filter(|&r| active[r]) {
                    let lower = gs.part(gs.lower(row), |j| x[j]);
                    let upper = gs.part(gs.upper(row), |j| x[j]);
                    let (first, second) = if backward {
                        (lower, upper)
                    } else {
                        (upper, lower)
                    };
                    x[row] = match gs.pivots[row] {
                        Pivot::Frozen => rhs[row] - first,
                        Pivot::Divide(diagonal) => ((rhs[row] - first) - second) / diagonal,
                    };
                }
            }
        }
    }

    #[test]
    fn carried_products_equal_fresh_products_bitwise() {
        // Nonsymmetric 5 x 5 with a zero pivot on row 2 and an inactive row 3.
        let crow = [0, 3, 6, 9, 12, 14];
        let col = [0, 1, 4, 0, 1, 2, 1, 2, 3, 0, 3, 4, 3, 4];
        let values = [
            5.1, -1.3, 0.7, -0.9, 4.3, -1.1, 0.6, 0.0, -2.2, 0.4, 3.9, -0.8, -1.7, 6.2,
        ];
        let gs = SymmetricGaussSeidel::<u32>::new(5, &crow, &col, &values, TOL).unwrap();
        let rhs = [1.0, -2.0, 0.5, 3.0, -1.5];
        let start = [0.3, -0.7, 1.1, 0.2, -0.4];
        let active = [true, true, true, false, true];
        let mut want = start;
        naive(&gs, &rhs, &mut want, 4, &active);
        let got = gs.smooth(&rhs, Some(&start), 4, Some(&active)).unwrap();
        assert_eq!(got, want);
        let mut from_zero = [0.0; 5];
        naive(&gs, &rhs, &mut from_zero, 4, &[true; 5]);
        assert_eq!(gs.smooth(&rhs, None, 4, None).unwrap(), from_zero);
    }

    /// The seeded 40 x 30 grid, its row 17 a zero pivot, every level schedule kept.
    fn gated_grid() -> SymmetricGaussSeidel<u32> {
        let (crow, col, mut values) = grid(40, 30, 3);
        let diagonal = (crow[17]..crow[18])
            .find(|&p| col[p as usize] == 17)
            .unwrap();
        values[diagonal as usize] = 0.0;
        let mut gs = SymmetricGaussSeidel::new(1200, &crow, &col, &values, TOL).unwrap();
        gs.level_width_min = 0;
        gs
    }

    #[test]
    fn level_sweeps_equal_the_row_sweep_bitwise() {
        let gs = gated_grid();
        let levels = gs.levels().expect("gate forced on");
        let (rhs, start) = (seeded(1200, 4), seeded(1200, 5));
        let active: Vec<bool> = (0..1200).map(|row| row % 7 != 3).collect();
        for (from, mask) in [(Start::Zero, None), (Start::Current, Some(&active[..]))] {
            // Outside any pool `smooth_into` sweeps row by row.
            let mut want = start.clone();
            gs.smooth_into(&rhs, &mut want, from, 3, mask, &mut vec![0.0; 1200])
                .unwrap();
            each_pool(&[1, 3, 7], |threads| {
                let mut got = start.clone();
                gs.smooth_levels(levels, &rhs, &mut got, from, 3, mask);
                assert_eq!(bits(&got), bits(&want), "{from:?}, {threads} threads");
            });
        }
    }

    /// Column `j` of a row-major `(n, k)` block.
    fn column(block: &[f64], k: usize, j: usize) -> Vec<f64> {
        block.iter().skip(j).step_by(k).copied().collect()
    }

    #[test]
    fn block_sweeps_equal_one_column_sweeps_bitwise() {
        // The gated grid takes the level path on pools of more than one thread.
        let gs = gated_grid();
        let n = gs.n();
        for k in [1, 3, 8, 11] {
            let (rhs, start) = (seeded(n * k, 6), seeded(n * k, 7));
            for from in [Start::Zero, Start::Current] {
                let want: Vec<Vec<u64>> = (0..k)
                    .map(|j| {
                        let mut x = column(&start, k, j);
                        let b = column(&rhs, k, j);
                        gs.smooth_into(&b, &mut x, from, 3, None, &mut vec![0.0; n])
                            .unwrap();
                        bits(&x)
                    })
                    .collect();
                each_pool(&[1, 3, 7], |threads| {
                    let mut x = start.clone();
                    let mut carried = vec![f64::NAN; n * k];
                    gs.smooth_block_into(&rhs, &mut x, k, from, 3, &mut carried)
                        .unwrap();
                    for (j, want) in want.iter().enumerate() {
                        let got = bits(&column(&x, k, j));
                        assert_eq!(&got, want, "k {k}, {from:?}, column {j}, {threads} threads");
                    }
                });
            }
        }
    }

    #[test]
    fn block_sweeps_reject_a_short_block() {
        let mut x = [0.0; 5];
        assert_eq!(
            tridiagonal().smooth_block_into(&[1.0; 6], &mut x, 2, Start::Zero, 1, &mut [0.0; 6]),
            Err(NativeError::Length {
                what: "x",
                expected: 6,
                got: 5
            })
        );
    }

    #[test]
    fn narrow_levels_keep_the_row_sweep() {
        let (crow, col, values) = grid(40, 30, 3);
        let gs = SymmetricGaussSeidel::new(1200, &crow, &col, &values, TOL).unwrap();
        assert!(gs.levels().is_none());
    }

    #[test]
    fn rejects_mismatched_lengths() {
        assert_eq!(
            tridiagonal().smooth(&[1.0; 3], Some(&[0.0; 2]), 1, None),
            Err(NativeError::Length {
                what: "x",
                expected: 3,
                got: 2
            })
        );
    }
}
