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
//! The same prepared matrix also sweeps in one direction only
//! ([`SymmetricGaussSeidel::sweep_into`]): each step is one forward or one backward sweep,
//! `x = (D + L)^{-1} (b - U x)` or `x = (D + U)^{-1} (b - L x)`, the torch
//! `PreparedForwardBackwardGaussSeidel`'s triangular solves row by row. A sweep leaves its
//! own half-row product behind, not the one the next sweep in the same direction reads, so
//! each step after the first computes that product afresh.
//!
//! When both sweeps' dependency levels are wide (mean width at least
//! [`LEVEL_WIDTH_MIN`]) and a pool of more than one thread runs the call, each sweep
//! runs level by level, the rows of one level in parallel. A row's update is the same
//! expression in the same operand order either way, so the result is bitwise the same;
//! `x` and the carried products then live in relaxed `AtomicU64` bits, since `unsafe` is
//! denied and one level's rows are not contiguous.
//!
//! [`SweepOrder::Multicolor`] sweeps the rows by colour class instead
//! ([`crate::coloring::greedy`]): forward through the classes in ascending colour, rows
//! ascending within a class, and backward in exactly the reverse row order. "Lower" and
//! "upper" then mean the neighbours of an earlier and of a later colour; each row stores
//! its entries in that order (earlier colours, diagonal, later colours, each part in sweep
//! order), so the same carried-product sweep applies. No row of a class reads
//! another row of it, so on a pool of more than one thread each class is one level whose
//! rows update in parallel, however narrow: the colour count, not the dependency chain,
//! bounds the depth. The update order differs from the natural one, so the smoother is a
//! different linear operator from the natural sweep, with its own iteration counts.
//!
//! # References
//!
//! - Adams, M. F. (2001). A distributed memory unstructured Gauss-Seidel algorithm for
//!   multigrid smoothers. In *Proceedings of the 2001 ACM/IEEE Conference on
//!   Supercomputing (SC '01)*. doi:10.1145/582034.582038. Parallel Gauss-Seidel
//!   smoothing over independent sets of rows.
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
//!   §12.4: multicolour orderings, each colour relaxed as one parallel step.
#![forbid(unsafe_code)]

use crate::coloring;
use crate::csr::{Csr, CsrRef, LANED_ROW, Order, accumulate, check};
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
    /// Multiply by the reciprocal of the stored diagonal, taken once at construction: a
    /// division on the row recurrence's critical path cost about a quarter of a lap2d
    /// sweep. It rounds once more than a division, which the torch path matches only to
    /// rounding anyway.
    Scale(f64),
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
    /// The row order of both sweeps and their parallel schedules.
    sequence: Sequence,
    /// A test override of [`LEVEL_WIDTH_MIN`].
    #[cfg(test)]
    level_width_min: usize,
}

/// The level schedules of the forward (strict lower) and backward (strict upper) sweeps.
struct Levels {
    forward: Schedule,
    backward: Schedule,
}

impl Levels {
    /// The schedule of a sweep in `direction`.
    fn of(&self, direction: Sweep) -> &Schedule {
        match direction {
            Sweep::Forward => &self.forward,
            Sweep::Backward => &self.backward,
        }
    }
}

/// The order in which a symmetric iteration visits the rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SweepOrder {
    /// Ascending forward, descending backward.
    Natural,
    /// By greedy colour class, ascending forward and in reverse backward.
    Multicolor,
}

/// A [`SweepOrder`] with the schedules it sweeps by.
enum Sequence {
    /// Both sweeps' dependency levels, built by the first call that could split them and
    /// kept only when both reach a mean width of `level_width_min` rows.
    Natural(OnceLock<Option<Levels>>),
    /// The colour classes, ascending (`forward`) and descending (`backward`); always kept.
    Colors(Levels),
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
    /// Validates and copies the square matrix in the natural order; its rows must ascend.
    ///
    /// # Errors
    /// As [`Self::with_order`].
    pub fn new<'a>(
        n: usize,
        crow: impl Into<Cow<'a, [I]>>,
        col: impl Into<Cow<'a, [I]>>,
        values: &[f64],
        zero_pivot_tol: f64,
    ) -> Result<Self, NativeError> {
        Self::with_order(n, crow, col, values, zero_pivot_tol, SweepOrder::Natural)
    }

    /// Validates and copies the square matrix to sweep in `order`; its rows must ascend.
    ///
    /// # Errors
    /// As [`CsrRef::new`] with [`Order::Sorted`]: the first violated CSR invariant, an
    /// unsorted row, or a values array of the wrong length.
    pub fn with_order<'a>(
        n: usize,
        crow: impl Into<Cow<'a, [I]>>,
        col: impl Into<Cow<'a, [I]>>,
        values: &[f64],
        zero_pivot_tol: f64,
        order: SweepOrder,
    ) -> Result<Self, NativeError> {
        let owned = Csr::from_cow((n, n), crow.into(), col.into(), values, Order::Sorted)?;
        let (a, sequence, rank) = match order {
            SweepOrder::Natural => (owned, Sequence::Natural(OnceLock::new()), (0..n).collect()),
            SweepOrder::Multicolor => colored(&owned),
        };
        let mut lower_end = Vec::with_capacity(n);
        let mut upper_start = Vec::with_capacity(n);
        let mut pivots = Vec::with_capacity(n);
        let view = a.as_ref();
        for row in 0..n {
            // Both orders store a row as [before, diagonal, after]; the diagonal is the
            // one entry of the row's own position in the order.
            let range = view.structure().range(row);
            let cols = view.structure().row(row);
            let before = cols.partition_point(|c| rank[c.zx()] < rank[row]);
            let diagonal = cols
                .get(before)
                .filter(|c| c.zx() == row)
                .map(|_| range.start + before);
            let after = range.start + before + usize::from(diagonal.is_some());
            let value = diagonal.map_or(0.0, |p| view.values()[p]);
            lower_end.push(I::truncate(range.start + before));
            upper_start.push(I::truncate(after));
            pivots.push(if value.abs() <= zero_pivot_tol {
                Pivot::Frozen
            } else {
                Pivot::Scale(1.0 / value)
            });
        }
        Ok(Self {
            a,
            lower_end,
            upper_start,
            pivots,
            sequence,
            #[cfg(test)]
            level_width_min: LEVEL_WIDTH_MIN,
        })
    }

    /// The level schedules when both sweeps are wide, built once on first use, so setup
    /// and single-thread calls never pay their `O(nnz)` recurrence (measured +50 % on
    /// construction at lap2d n = 40 000). An allocation failure keeps the row sweep.
    fn levels(&self) -> Option<&Levels> {
        let lock = match &self.sequence {
            Sequence::Natural(lock) => lock,
            // Classes too narrow to split keep the row sweep in the same order, without
            // the atomic copies (measured 8x slower on 30-70 colour coarse levels).
            Sequence::Colors(levels) => return levels.forward.splits().then_some(levels),
        };
        lock.get_or_init(|| {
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

    /// The owned matrix; under [`SweepOrder::Multicolor`] each row stores its entries in
    /// sweep order, which a product reads in storage order.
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
        self.check_column(rhs, x, active)?;
        check("carried", self.n(), carried.len())?;
        if levels::parallel()
            && let Some(levels) = self.levels()
        {
            self.iterate_levels(levels, Iteration::Symmetric, rhs, x, start, steps, active);
            return Ok(());
        }
        // `carried[i]` holds the half-row product the next sweep reuses: `upper_i` before a
        // forward sweep, `lower_i` before a backward one (see `sweep`).
        match start {
            Start::Current => self.carried_into(Sweep::Forward, x, carried),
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

    /// `steps` sweeps in `direction` in place on the column `x`: [`Self::smooth_into`]
    /// with one sweep per step instead of a symmetric pair, and no scratch (see
    /// [`Self::sweep_fresh`]).
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` or `x` do not have one entry per row.
    pub fn sweep_into(
        &self,
        direction: Sweep,
        rhs: &[f64],
        x: &mut [f64],
        start: Start,
        steps: usize,
    ) -> Result<(), NativeError> {
        self.check_column(rhs, x, None)?;
        if levels::parallel()
            && let Some(levels) = self.levels()
        {
            let iteration = Iteration::Directional(direction);
            self.iterate_levels(levels, iteration, rhs, x, start, steps, None);
            return Ok(());
        }
        if start == Start::Zero {
            x.fill(0.0);
        }
        for _ in 0..steps {
            self.sweep_fresh(direction, rhs, x, None);
        }
        Ok(())
    }

    /// Checks that `rhs`, `x` and `active` have one entry per row.
    fn check_column(
        &self,
        rhs: &[f64],
        x: &[f64],
        active: Option<&[bool]>,
    ) -> Result<(), NativeError> {
        check("rhs", self.n(), rhs.len())?;
        if let Some(mask) = active {
            check("active", self.n(), mask.len())?;
        }
        check("x", self.n(), x.len())
    }

    /// `carried[i]` = the half-row product of row `i` a sweep in `direction` reads before
    /// updating it: `upper_i` forward, `lower_i` backward. Rows in parallel: a product,
    /// not a recurrence.
    fn carried_into(&self, direction: Sweep, x: &[f64], carried: &mut [f64]) {
        carried
            .par_iter_mut()
            .enumerate()
            .with_min_len(ROW_MIN)
            .for_each(|(row, c)| *c = self.part(direction.carried(), row, |j| x[j]));
    }

    /// [`Self::iterate`] level by level on atomic copies of `x` and the carried products;
    /// lengths are checked by the caller.
    #[allow(clippy::too_many_arguments)] // `iterate`'s operands plus its schedules
    fn iterate_levels(
        &self,
        levels: &Levels,
        iteration: Iteration,
        rhs: &[f64],
        x: &mut [f64],
        start: Start,
        steps: usize,
        active: Option<&[bool]>,
    ) {
        let shared = |v: f64| AtomicU64::new(v.to_bits());
        let load = |v: &AtomicU64| f64::from_bits(v.load(Ordering::Relaxed));
        let first = iteration.first();
        let rows = (0..self.n()).into_par_iter().with_min_len(ROW_MIN);
        let (xs, carried): (Vec<_>, Vec<_>) = match start {
            Start::Current => rows
                .map(|row| {
                    let product = self.part(first.carried(), row, |j| x[j]);
                    (shared(x[row]), shared(product))
                })
                .unzip(),
            Start::Zero => rows.map(|_| (shared(0.0), shared(0.0))).unzip(),
        };
        for step in 0..steps {
            if step > 0 && iteration.refreshes() {
                carried
                    .par_iter()
                    .enumerate()
                    .with_min_len(ROW_MIN)
                    .for_each(|(row, c)| {
                        let product = self.part(first.carried(), row, |j| load(&xs[j]));
                        c.store(product.to_bits(), Ordering::Relaxed);
                    });
            }
            for &direction in iteration.sweeps() {
                levels.of(direction).for_each_row(|row| {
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
        let fresh = self.part(direction.fresh(), row, x);
        let value = match self.pivots[row] {
            Pivot::Frozen => rhs[row] - first,
            Pivot::Scale(inverse) => ((rhs[row] - first) - fresh) * inverse,
        };
        (fresh, value)
    }

    /// The stored positions of row `row`'s entries on `side` of the diagonal.
    fn range(&self, side: Side, row: usize) -> Range<usize> {
        let crow = self.a.as_ref().structure().crow();
        match side {
            Side::Lower => crow[row].zx()..self.lower_end[row].zx(),
            Side::Upper => self.upper_start[row].zx()..crow[row + 1].zx(),
        }
    }

    /// `sum_j a_ij x_j` over row `row`'s entries on `side`. A half shorter than
    /// [`LANED_ROW`] keeps one running sum toward the diagonal, the lower half ascending and
    /// the upper half descending, so the neighbour a sweep updated last enters the last add
    /// and the row recurrence waits on one add, not on [`dot`]'s lane combine (lap2d n =
    /// 50 176, 4 threads: 285 against 420 us per sweep, MKL's substitution 250). A longer
    /// half sums over [`LANES`] partial sums in storage order ([`dot`]).
    fn part(&self, side: Side, row: usize, x: impl Fn(usize) -> f64) -> f64 {
        let a = self.a.as_ref();
        let range = self.range(side, row);
        let (col, values) = (&a.structure().col()[range.clone()], &a.values()[range]);
        if col.len() >= LANED_ROW {
            return dot(col, values, x);
        }
        let entries = col.iter().zip(values);
        let add = |s: f64, (c, v): (&I, &f64)| s + v * x(c.zx());
        match side {
            Side::Lower => entries.fold(0.0, add),
            Side::Upper => entries.rev().fold(0.0, add),
        }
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
        let visit = |row: usize| {
            if inactive(active, row) {
                return;
            }
            let (fresh, value) = self.update(direction, row, rhs, carried[row], |j| x[j]);
            carried[row] = fresh;
            x[row] = value;
        };
        self.for_each_row(direction, visit);
    }

    /// One sweep computing both half-row products of each row as it visits it. The rows of
    /// the carried half come later in the sweep order, so they still hold the sweep's start:
    /// each value equals [`Self::sweep`] after a separate product pass, whose work here
    /// fills the issue slots the row recurrence leaves idle.
    fn sweep_fresh(&self, direction: Sweep, rhs: &[f64], x: &mut [f64], active: Option<&[bool]>) {
        let visit = |row: usize| {
            if inactive(active, row) {
                return;
            }
            let first = self.part(direction.carried(), row, |j| x[j]);
            x[row] = self.update(direction, row, rhs, first, |j| x[j]).1;
        };
        self.for_each_row(direction, visit);
    }

    /// Calls `visit` on every row in `direction`'s order, one at a time.
    fn for_each_row(&self, direction: Sweep, visit: impl FnMut(usize)) {
        match (&self.sequence, direction) {
            (Sequence::Natural(_), Sweep::Forward) => (0..self.n()).for_each(visit),
            (Sequence::Natural(_), Sweep::Backward) => (0..self.n()).rev().for_each(visit),
            (Sequence::Colors(levels), Sweep::Forward) => {
                levels.forward.rows().iter().copied().for_each(visit);
            }
            (Sequence::Colors(levels), Sweep::Backward) => {
                levels.backward.rows().iter().copied().for_each(visit);
            }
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
        self.check_block(rhs, x, k)?;
        check("carried", self.n().saturating_mul(k), carried.len())?;
        if k == 0 {
            return Ok(());
        }
        if levels::parallel()
            && let Some(levels) = self.levels()
        {
            self.iterate_block_levels(levels, Iteration::Symmetric, rhs, x, k, start, steps);
            return Ok(());
        }
        match start {
            Start::Current => self.carried_block_into(Sweep::Forward, x, k, carried),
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
                self.for_each_row(direction, &mut visit);
            }
        }
        Ok(())
    }

    /// [`Self::sweep_into`] on a row-major `(n, k)` block, as [`Self::smooth_block_into`]:
    /// column `j` is bitwise the one-column sweep of `rhs[:, j]`.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` or `x` do not have `n * k` entries.
    pub fn sweep_block_into(
        &self,
        direction: Sweep,
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
        start: Start,
        steps: usize,
    ) -> Result<(), NativeError> {
        self.check_block(rhs, x, k)?;
        if k == 0 {
            return Ok(());
        }
        if levels::parallel()
            && let Some(levels) = self.levels()
        {
            let iteration = Iteration::Directional(direction);
            self.iterate_block_levels(levels, iteration, rhs, x, k, start, steps);
            return Ok(());
        }
        if start == Start::Zero {
            x.fill(0.0);
        }
        for _ in 0..steps {
            self.sweep_block_fresh(direction, rhs, x, k);
        }
        Ok(())
    }

    /// Checks that `rhs` and `x` have `n * k` entries.
    fn check_block(&self, rhs: &[f64], x: &[f64], k: usize) -> Result<(), NativeError> {
        let len = self.n().saturating_mul(k);
        check("rhs", len, rhs.len())?;
        check("x", len, x.len())
    }

    /// [`Self::sweep_fresh`] on a row-major `(n, k)` block.
    fn sweep_block_fresh(&self, direction: Sweep, rhs: &[f64], x: &mut [f64], k: usize) {
        let visit = |row: usize| {
            for (s, w) in groups(k) {
                with_width!(w, W => {
                    let at = row * k + s;
                    let first = self.part_group::<W>(direction.carried(), row, |c| entries(x, c * k + s));
                    let (_, value) = self.update_group::<W>(
                        direction,
                        row,
                        entries(rhs, at),
                        first,
                        |c| entries(x, c * k + s),
                    );
                    x[at..at + W].copy_from_slice(&value);
                });
            }
        };
        self.for_each_row(direction, visit);
    }

    /// [`Self::iterate_block`] level by level on atomic copies, as
    /// [`Self::iterate_levels`]; lengths are checked by the caller.
    #[allow(clippy::too_many_arguments)] // `iterate_block`'s operands plus its schedules
    fn iterate_block_levels(
        &self,
        levels: &Levels,
        iteration: Iteration,
        rhs: &[f64],
        x: &mut [f64],
        k: usize,
        start: Start,
        steps: usize,
    ) {
        let shared = |v: f64| AtomicU64::new(v.to_bits());
        let load = |v: &AtomicU64| f64::from_bits(v.load(Ordering::Relaxed));
        let first = iteration.first();
        let mut upper = vec![0.0; x.len()];
        if start == Start::Current {
            self.carried_block_into(first, x, k, &mut upper);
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
        for step in 0..steps {
            if step > 0 && iteration.refreshes() {
                carried
                    .par_chunks(k)
                    .enumerate()
                    .with_min_len(block_row_min(k))
                    .for_each(|(row, out)| {
                        for (s, w) in groups(k) {
                            with_width!(w, W => {
                                let product = self.part_group::<W>(
                                    first.carried(),
                                    row,
                                    |c| std::array::from_fn(|j| load(&xs[c * k + s + j])),
                                );
                                for j in 0..W {
                                    out[s + j].store(product[j].to_bits(), Ordering::Relaxed);
                                }
                            });
                        }
                    });
            }
            for &direction in iteration.sweeps() {
                levels.of(direction).for_each_row(|row| {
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

    /// [`Self::carried_into`] per column of the row-major `(n, k)` block `x`, rows in
    /// parallel.
    fn carried_block_into(&self, direction: Sweep, x: &[f64], k: usize, carried: &mut [f64]) {
        carried
            .par_chunks_mut(k)
            .enumerate()
            .with_min_len(block_row_min(k))
            .for_each(|(row, out)| {
                for (s, w) in groups(k) {
                    with_width!(w, W => {
                        let side = direction.carried();
                        let product = self.part_group::<W>(side, row, |c| entries(x, c * k + s));
                        out[s..s + W].copy_from_slice(&product);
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
        let fresh = self.part_group::<W>(direction.fresh(), row, x);
        let value = match self.pivots[row] {
            Pivot::Frozen => std::array::from_fn(|j| rhs[j] - first[j]),
            Pivot::Scale(inverse) => {
                std::array::from_fn(|j| ((rhs[j] - first[j]) - fresh[j]) * inverse)
            }
        };
        (fresh, value)
    }

    /// [`Self::part`] for `W` columns at once, each column bitwise its own [`Self::part`].
    fn part_group<const W: usize>(
        &self,
        side: Side,
        row: usize,
        x: impl Fn(usize) -> [f64; W],
    ) -> [f64; W] {
        let a = self.a.as_ref();
        let range = self.range(side, row);
        let (col, values) = (&a.structure().col()[range.clone()], &a.values()[range]);
        if col.len() >= LANED_ROW {
            return dot_group(values, |m| x(col[m].zx()));
        }
        let mut sums = [0.0; W];
        let mut add = |m: usize| {
            let xr = x(col[m].zx());
            for j in 0..W {
                sums[j] += values[m] * xr[j];
            }
        };
        match side {
            Side::Lower => (0..col.len()).for_each(&mut add),
            Side::Upper => (0..col.len()).rev().for_each(&mut add),
        }
        sums
    }
}

/// `a` sorted for the multicolour sweep: each row's entries by the sweep position of their
/// column, the colour classes as forward and backward schedules, and each row's position.
fn colored<I: Index>(a: &Csr<I>) -> (Csr<I>, Sequence, Vec<usize>) {
    let view = a.as_ref();
    let structure = view.structure();
    let n = structure.n_rows();
    let color = coloring::greedy(structure);
    let mut sizes = vec![0; color.iter().max().map_or(0, |&c| c + 1)];
    for &c in &color {
        sizes[c] += 1;
    }
    // Counting sort by colour, stable, so rows ascend within a class.
    let mut next = vec![0; sizes.len() + 1];
    next[1..].copy_from_slice(&sizes);
    accumulate(&mut next);
    let (mut order, mut rank) = (vec![0; n], vec![0; n]);
    for (row, &c) in color.iter().enumerate() {
        order[next[c]] = row;
        rank[row] = next[c];
        next[c] += 1;
    }
    // Each row's entries by colour, then column: its columns ascend, so a stable counting
    // sort by colour gives the rank order in O(row length + colours) per row.
    let nnz = structure.col().len();
    let (mut col, mut values) = (structure.col().to_vec(), vec![0.0; nnz]);
    let mut slot = vec![0; sizes.len()];
    for row in 0..n {
        let range = structure.range(row);
        let cols = structure.row(row);
        slot.fill(0);
        for c in cols {
            slot[color[c.zx()]] += 1;
        }
        let mut start = range.start;
        for s in &mut slot {
            (*s, start) = (start, start + *s);
        }
        for (&c, &v) in cols.iter().zip(&view.values()[range]) {
            let s = &mut slot[color[c.zx()]];
            (col[*s], values[*s]) = (c, v);
            *s += 1;
        }
    }
    let sorted = Csr::trusted(n, structure.crow().to_vec(), col, values);
    let backward = Schedule::from_parts(
        order.iter().rev().copied().collect(),
        sizes.iter().rev().copied().collect(),
    );
    let forward = Schedule::from_parts(order, sizes);
    (sorted, Sequence::Colors(Levels { forward, backward }), rank)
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sweep {
    /// Ascending (in the sweep order): `(D + L) x = b - U x`.
    Forward,
    /// Descending: `(D + U) x = b - L x`.
    Backward,
}

impl Sweep {
    /// The side of a row a sweep sums over the rows it has just updated.
    fn fresh(self) -> Side {
        match self {
            Sweep::Forward => Side::Lower,
            Sweep::Backward => Side::Upper,
        }
    }

    /// The other side: the product a sweep reads as carried.
    fn carried(self) -> Side {
        match self {
            Sweep::Forward => Side::Upper,
            Sweep::Backward => Side::Lower,
        }
    }
}

/// One side of a row's diagonal: the neighbours earlier or later in the sweep order.
#[derive(Clone, Copy)]
enum Side {
    Lower,
    Upper,
}

/// The sweeps of one smoothing step.
#[derive(Clone, Copy, Debug)]
enum Iteration {
    /// Forward then backward; the backward sweep leaves exactly the products the next
    /// forward sweep reads.
    Symmetric,
    /// One sweep, whose carried products the next step computes afresh.
    Directional(Sweep),
}

impl Iteration {
    /// The step's sweeps in order.
    fn sweeps(self) -> &'static [Sweep] {
        match self {
            Self::Symmetric => &[Sweep::Forward, Sweep::Backward],
            Self::Directional(Sweep::Forward) => &[Sweep::Forward],
            Self::Directional(Sweep::Backward) => &[Sweep::Backward],
        }
    }

    /// The step's first sweep, whose carried products must be in place before it.
    fn first(self) -> Sweep {
        self.sweeps()[0]
    }

    /// Whether a step after the first recomputes the carried products.
    fn refreshes(self) -> bool {
        matches!(self, Self::Directional(_))
    }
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

    /// The textbook sweeps of `iteration`: both half-row products computed fresh for every
    /// row.
    fn naive(
        gs: &SymmetricGaussSeidel<u32>,
        iteration: Iteration,
        rhs: &[f64],
        x: &mut [f64],
        steps: usize,
        active: &[bool],
    ) {
        for _ in 0..steps {
            for &direction in iteration.sweeps() {
                let backward = direction == Sweep::Backward;
                let rows: Vec<usize> = if backward {
                    (0..gs.n()).rev().collect()
                } else {
                    (0..gs.n()).collect()
                };
                for row in rows.into_iter().filter(|&r| active[r]) {
                    let lower = gs.part(Side::Lower, row, |j| x[j]);
                    let upper = gs.part(Side::Upper, row, |j| x[j]);
                    let (first, second) = if backward {
                        (lower, upper)
                    } else {
                        (upper, lower)
                    };
                    x[row] = match gs.pivots[row] {
                        Pivot::Frozen => rhs[row] - first,
                        Pivot::Scale(inverse) => ((rhs[row] - first) - second) * inverse,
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
        naive(&gs, Iteration::Symmetric, &rhs, &mut want, 4, &active);
        let got = gs.smooth(&rhs, Some(&start), 4, Some(&active)).unwrap();
        assert_eq!(got, want);
        let mut from_zero = [0.0; 5];
        naive(
            &gs,
            Iteration::Symmetric,
            &rhs,
            &mut from_zero,
            4,
            &[true; 5],
        );
        assert_eq!(gs.smooth(&rhs, None, 4, None).unwrap(), from_zero);
    }

    /// The four starts and directions of the directional sweeps.
    const DIRECTIONAL: [(Sweep, Start); 4] = [
        (Sweep::Forward, Start::Zero),
        (Sweep::Forward, Start::Current),
        (Sweep::Backward, Start::Zero),
        (Sweep::Backward, Start::Current),
    ];

    #[test]
    fn one_directional_sweep_from_zero_matches_hand_sweep() {
        // Forward: x0 = 1/4, x1 = (1 + 1/4)/4, x2 = (1 + 5/16)/4; backward mirrors it.
        let gs = tridiagonal();
        for (direction, want) in [
            (Sweep::Forward, [1.0 / 4.0, 5.0 / 16.0, 21.0 / 64.0]),
            (Sweep::Backward, [21.0 / 64.0, 5.0 / 16.0, 1.0 / 4.0]),
        ] {
            let mut x = [f64::NAN; 3];
            gs.sweep_into(direction, &[1.0; 3], &mut x, Start::Zero, 1)
                .unwrap();
            assert_close(&x, &want);
        }
    }

    #[test]
    fn directional_sweeps_equal_fresh_products_bitwise() {
        // The nonsymmetric 5 x 5 of `carried_products_equal_fresh_products_bitwise`.
        let crow = [0, 3, 6, 9, 12, 14];
        let col = [0, 1, 4, 0, 1, 2, 1, 2, 3, 0, 3, 4, 3, 4];
        let values = [
            5.1, -1.3, 0.7, -0.9, 4.3, -1.1, 0.6, 0.0, -2.2, 0.4, 3.9, -0.8, -1.7, 6.2,
        ];
        let gs = SymmetricGaussSeidel::<u32>::new(5, &crow, &col, &values, TOL).unwrap();
        let rhs = [1.0, -2.0, 0.5, 3.0, -1.5];
        let start = [0.3, -0.7, 1.1, 0.2, -0.4];
        for (direction, from) in DIRECTIONAL {
            let mut want = if from == Start::Zero { [0.0; 5] } else { start };
            let iteration = Iteration::Directional(direction);
            naive(&gs, iteration, &rhs, &mut want, 3, &[true; 5]);
            let mut got = start;
            gs.sweep_into(direction, &rhs, &mut got, from, 3).unwrap();
            assert_eq!(got, want, "{direction:?}, {from:?}");
        }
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
        let symmetric = [(Start::Zero, None), (Start::Current, Some(&active[..]))]
            .map(|(from, mask)| (Iteration::Symmetric, from, mask));
        let directional = DIRECTIONAL.map(|(d, from)| (Iteration::Directional(d), from, None));
        for (iteration, from, mask) in symmetric.into_iter().chain(directional) {
            // Outside any pool `iterate` sweeps row by row.
            let mut want = start.clone();
            iterate(&gs, iteration, &rhs, &mut want, from, mask);
            each_pool(&[1, 3, 7], |threads| {
                let mut got = start.clone();
                gs.iterate_levels(levels, iteration, &rhs, &mut got, from, 3, mask);
                let case = format!("{iteration:?}, {from:?}, {threads} threads");
                assert_eq!(bits(&got), bits(&want), "{case}");
            });
        }
    }

    /// Three steps of `iteration` on the column `x` through its public entry point.
    fn iterate(
        gs: &SymmetricGaussSeidel<u32>,
        iteration: Iteration,
        rhs: &[f64],
        x: &mut [f64],
        from: Start,
        active: Option<&[bool]>,
    ) {
        match iteration {
            Iteration::Symmetric => gs.smooth_into(rhs, x, from, 3, active, &mut vec![0.0; gs.n()]),
            Iteration::Directional(direction) => {
                assert!(active.is_none(), "directional sweeps take no mask");
                gs.sweep_into(direction, rhs, x, from, 3)
            }
        }
        .unwrap();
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
        let symmetric = [Start::Zero, Start::Current].map(|from| (Iteration::Symmetric, from));
        let directional = DIRECTIONAL.map(|(d, from)| (Iteration::Directional(d), from));
        for k in [1, 3, 8, 11] {
            let (rhs, start) = (seeded(n * k, 6), seeded(n * k, 7));
            for (iteration, from) in symmetric.into_iter().chain(directional) {
                let want: Vec<Vec<u64>> = (0..k)
                    .map(|j| {
                        let mut x = column(&start, k, j);
                        let b = column(&rhs, k, j);
                        iterate(&gs, iteration, &b, &mut x, from, None);
                        bits(&x)
                    })
                    .collect();
                each_pool(&[1, 3, 7], |threads| {
                    let mut x = start.clone();
                    let mut carried = vec![f64::NAN; n * k];
                    match iteration {
                        Iteration::Symmetric => {
                            gs.smooth_block_into(&rhs, &mut x, k, from, 3, &mut carried)
                        }
                        Iteration::Directional(d) => {
                            gs.sweep_block_into(d, &rhs, &mut x, k, from, 3)
                        }
                    }
                    .unwrap();
                    for (j, want) in want.iter().enumerate() {
                        let got = bits(&column(&x, k, j));
                        let case = format!("k {k}, {iteration:?}, {from:?}, {threads} threads");
                        assert_eq!(&got, want, "{case}, column {j}");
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

    /// The seeded nonsymmetric 40 x 30 grid, swept by colour.
    fn multicolor_grid() -> (SymmetricGaussSeidel<u32>, Csr) {
        let (crow, col, values) = grid(40, 30, 3);
        let gs = SymmetricGaussSeidel::with_order(
            1200,
            &crow,
            &col,
            &values,
            TOL,
            SweepOrder::Multicolor,
        )
        .unwrap();
        let a = Csr::new((1200, 1200), &crow, &col, &values, Order::Sorted).unwrap();
        (gs, a)
    }

    /// The textbook sweep in colour order on the sorted matrix: whole row products, rows
    /// ascending within a colour forward and in exact reverse backward.
    fn scalar_multicolor(a: &Csr, rhs: &[f64], x: &mut [f64], steps: usize) {
        let a = a.as_ref();
        let color = coloring::greedy(a.structure());
        let mut order: Vec<usize> = (0..a.n_rows()).collect();
        order.sort_by_key(|&row| (color[row], row));
        for _ in 0..steps {
            for rows in [order.clone(), order.iter().rev().copied().collect()] {
                for row in rows {
                    let (mut off, mut diagonal) = (0.0, 0.0);
                    for p in a.structure().range(row) {
                        let j = a.structure().col()[p] as usize;
                        if j == row {
                            diagonal = a.values()[p];
                        } else {
                            off += a.values()[p] * x[j];
                        }
                    }
                    x[row] = (rhs[row] - off) / diagonal;
                }
            }
        }
    }

    #[test]
    fn multicolor_matches_the_scalar_colour_order_sweep() {
        let (gs, a) = multicolor_grid();
        let (rhs, start) = (seeded(1200, 4), seeded(1200, 5));
        let mut want = start.clone();
        scalar_multicolor(&a, &rhs, &mut want, 3);
        let got = gs.smooth(&rhs, Some(&start), 3, None).unwrap();
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-13 * w.abs().max(1.0), "{i}: {g} != {w}");
        }
        // Red-black on the grid: a different operator from the natural sweep.
        let natural = gated_grid_values()
            .smooth(&rhs, Some(&start), 3, None)
            .unwrap();
        assert!(natural.iter().zip(&got).any(|(n, m)| (n - m).abs() > 1e-6));
    }

    /// The seeded grid in the natural order, every pivot nonzero.
    fn gated_grid_values() -> SymmetricGaussSeidel<u32> {
        let (crow, col, values) = grid(40, 30, 3);
        SymmetricGaussSeidel::new(1200, &crow, &col, &values, TOL).unwrap()
    }

    #[test]
    fn multicolor_parallel_sweeps_equal_the_serial_colour_sweep_bitwise() {
        let (gs, _) = multicolor_grid();
        let (rhs, start) = (seeded(1200, 4), seeded(1200, 5));
        let active: Vec<bool> = (0..1200).map(|row| row % 7 != 3).collect();
        for (from, mask) in [(Start::Zero, None), (Start::Current, Some(&active[..]))] {
            let mut want = start.clone();
            gs.smooth_into(&rhs, &mut want, from, 3, mask, &mut vec![0.0; 1200])
                .unwrap();
            each_pool(&[1, 3, 7], |threads| {
                let mut got = start.clone();
                gs.smooth_into(&rhs, &mut got, from, 3, mask, &mut vec![0.0; 1200])
                    .unwrap();
                assert_eq!(bits(&got), bits(&want), "{from:?}, {threads} threads");
            });
        }
        let k = 3;
        let (rhs, start) = (seeded(1200 * k, 6), seeded(1200 * k, 7));
        let want: Vec<Vec<u64>> = (0..k)
            .map(|j| {
                let mut x = column(&start, k, j);
                gs.smooth_into(
                    &column(&rhs, k, j),
                    &mut x,
                    Start::Current,
                    2,
                    None,
                    &mut vec![0.0; 1200],
                )
                .unwrap();
                bits(&x)
            })
            .collect();
        each_pool(&[1, 3], |threads| {
            let mut x = start.clone();
            gs.smooth_block_into(&rhs, &mut x, k, Start::Current, 2, &mut vec![0.0; 1200 * k])
                .unwrap();
            for (j, want) in want.iter().enumerate() {
                assert_eq!(
                    &bits(&column(&x, k, j)),
                    want,
                    "column {j}, {threads} threads"
                );
            }
        });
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
