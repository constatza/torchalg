//! Triangular level schedule: the CPU dependency-level recurrence.
//!
//! # References
//!
//! - Anderson, E., and Saad, Y. (1989). Solving sparse triangular linear systems on
//!   parallel computers. *International Journal of High Speed Computing*, 1(1), 73-95.
//!   Level scheduling.
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
//!   §11.6.3: the depth recurrence `depth(i) = 1 + max depth(j)` over the row's
//!   dependencies.
#![forbid(unsafe_code)]

use crate::csr::{Structure, accumulate, check};
use crate::error::{NativeError, zeros};
use crate::trsv::Triangle;
use faer::Index;
use rayon::prelude::*;

/// Rows one task takes within a level; a level of at most twice this runs inline.
pub const GRAIN: usize = 256;

/// Rows by ascending level, ties by row: equals `argsort(level, stable=True)`.
#[derive(Debug, PartialEq, Eq)]
pub struct Schedule {
    /// Rows sorted by level, stable within a level.
    row_order: Vec<usize>,
    /// Number of rows per level.
    level_sizes: Vec<usize>,
}

impl Schedule {
    /// The rows sorted by level and the number of rows per level, moved out.
    #[must_use]
    pub fn into_parts(self) -> (Vec<usize>, Vec<usize>) {
        (self.row_order, self.level_sizes)
    }

    /// A schedule from rows already grouped by level and the size of each group; the
    /// sizes sum to the row count, and no row may depend on another of its group.
    #[must_use]
    pub fn from_parts(row_order: Vec<usize>, level_sizes: Vec<usize>) -> Self {
        debug_assert_eq!(level_sizes.iter().sum::<usize>(), row_order.len());
        Self {
            row_order,
            level_sizes,
        }
    }

    /// Whether [`Self::for_each_row`] runs any level in parallel.
    #[must_use]
    pub fn splits(&self) -> bool {
        self.level_sizes.iter().any(|&size| splits(size))
    }

    /// The rows in schedule order.
    #[must_use]
    pub fn rows(&self) -> &[usize] {
        &self.row_order
    }

    /// The schedule of the strict `triangle` entries of `a`, kept only when its mean level
    /// width (rows over levels) reaches `min_width`.
    ///
    /// # Errors
    /// An `n` too large to allocate.
    pub fn of_csr<I: Index>(
        a: Structure<'_, I>,
        triangle: Triangle,
        min_width: usize,
    ) -> Result<Option<Self>, NativeError> {
        // Rejects most narrow schedules without allocating: allocating the recurrence's
        // `n`-entry buffer once moved later PCG buffers off fresh pages and cost 7 % at
        // 6 threads, box3d n = 27 000.
        if a.n_rows() < min_width.saturating_mul(chain_levels(a, triangle)) {
            return Ok(None);
        }
        let level = levels(a.n_rows(), triangle, |row| {
            a.row(row)
                .iter()
                .map(|c| c.zx())
                .filter(move |&c| triangle.strict(row, c))
        })?;
        // Levels are counted before sorting, so a narrow schedule costs one pass.
        if a.n_rows() < min_width.saturating_mul(num_levels(&level)) {
            return Ok(None);
        }
        sorted(&level).map(Some)
    }

    /// Calls `visit` once per row, level by level, so a row runs after every row of an
    /// earlier level; rows within one level run in parallel and must not depend on each
    /// other. rayon's join orders each level's writes before the next level's reads.
    pub fn for_each_row(&self, visit: impl Fn(usize) + Sync) {
        let mut start = 0;
        for &size in &self.level_sizes {
            let rows = &self.row_order[start..start + size];
            start += size;
            if splits(size) {
                rows.par_iter()
                    .with_min_len(GRAIN)
                    .for_each(|&row| visit(row));
            } else {
                for &row in rows {
                    visit(row);
                }
            }
        }
    }
}

/// Whether a level of `size` rows is worth splitting over threads: one thread's share
/// must reach [`GRAIN`] rows on two threads.
fn splits(size: usize) -> bool {
    size > 2 * GRAIN
}

/// A lower bound on the level count: one more than the longest run of consecutive rows
/// that each depend on the row resolved just before them (`row - 1` for a lower triangle,
/// `row + 1` for an upper one), since every link of such a run adds a level.
fn chain_levels<I: Index>(a: Structure<'_, I>, triangle: Triangle) -> usize {
    let linked = |row: usize| {
        a.row(row).iter().any(|c| match triangle {
            Triangle::Lower => c.zx() + 1 == row,
            Triangle::Upper => c.zx() == row + 1,
        })
    };
    let (mut run, mut longest) = (0, 0);
    for row in 0..a.n_rows() {
        run = if linked(row) { run + 1 } else { 0 };
        longest = longest.max(run);
    }
    longest + 1
}

/// Whether a level-scheduled sweep can split rows here: inside an installed pool of more
/// than one thread. Outside any pool (a standalone Python call) rows stay on the caller's
/// thread rather than wake rayon's global pool beside torch's.
#[must_use]
pub fn parallel() -> bool {
    rayon::current_thread_index().is_some() && rayon::current_num_threads() > 1
}

/// Builds the level schedule of the strict dependency edges `(dep_row, dep_col)`.
///
/// `dep_row` is non-decreasing (CSR row order) and every edge is strict for
/// `triangle`. A row's level is one more than the largest level it depends on.
///
/// # Errors
/// A length mismatch, an edge that is out of range, out of row order or not strict for
/// `triangle`, or an `n` too large to allocate.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.level_schedule`.
pub fn schedule<I: Index>(
    dep_row: &[I],
    dep_col: &[I],
    n: usize,
    triangle: Triangle,
) -> Result<Schedule, NativeError> {
    check("dep_col", dep_row.len(), dep_col.len())?;
    let mut bounds: Vec<usize> = zeros("level bounds", n.checked_add(1))?;
    let mut previous = 0;
    for (position, (&r, &c)) in dep_row.iter().zip(dep_col).enumerate() {
        let (r, c) = (r.zx(), c.zx());
        if !((previous..n).contains(&r) && c < n && triangle.strict(r, c)) {
            return Err(NativeError::Edge { position });
        }
        previous = r;
        bounds[r + 1] += 1;
    }
    accumulate(&mut bounds);
    let level = levels(n, triangle, |row| {
        dep_col[bounds[row]..bounds[row + 1]].iter().map(|c| c.zx())
    })?;
    sorted(&level)
}

/// Each row's level: one more than the largest level among `deps(row)`, rows visited in
/// `triangle`'s resolve order.
fn levels<D: Iterator<Item = usize>>(
    n: usize,
    triangle: Triangle,
    deps: impl Fn(usize) -> D,
) -> Result<Vec<usize>, NativeError> {
    let mut level: Vec<usize> = zeros("levels", Some(n))?;
    let mut visit = |row: usize| {
        if let Some(d) = deps(row).map(|c| level[c]).max() {
            level[row] = d + 1;
        }
    };
    match triangle {
        Triangle::Lower => (0..n).for_each(&mut visit),
        Triangle::Upper => (0..n).rev().for_each(&mut visit),
    }
    Ok(level)
}

/// The number of levels: one more than the largest, zero for no rows.
fn num_levels(level: &[usize]) -> usize {
    level.iter().max().map_or(0, |&m| m + 1)
}

/// The rows sorted by `level`, ties by row.
fn sorted(level: &[usize]) -> Result<Schedule, NativeError> {
    let n = level.len();
    let mut level_sizes = vec![0usize; num_levels(level)];
    for &l in level {
        level_sizes[l] += 1;
    }
    // Counting sort by level: stable, so ties keep ascending row order.
    let mut next = vec![0usize; level_sizes.len() + 1];
    next[1..].copy_from_slice(&level_sizes);
    accumulate(&mut next);
    let mut row_order: Vec<usize> = zeros("row order", Some(n))?;
    for (row, &l) in level.iter().enumerate() {
        row_order[next[l]] = row;
        next[l] += 1;
    }
    Ok(Schedule {
        row_order,
        level_sizes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::{Order, validate};
    use crate::testing::{grid, on_pool};
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn grid_levels_are_its_antidiagonals() {
        let (crow, col, _) = grid(5, 3, 1);
        let a = validate((15, 15), &crow, &col, Order::Sorted).unwrap();
        for triangle in [Triangle::Lower, Triangle::Upper] {
            let s = Schedule::of_csr(a, triangle, 0).unwrap().unwrap();
            assert_eq!(s.level_sizes, vec![1, 2, 3, 3, 3, 2, 1], "{triangle}");
        }
    }

    #[test]
    fn chain_bound_is_a_grid_row() {
        // Each grid row of 5 links 4 times: at least 5 of the 7 levels.
        let (crow, col, _) = grid(5, 3, 1);
        let a = validate((15, 15), &crow, &col, Order::Sorted).unwrap();
        for triangle in [Triangle::Lower, Triangle::Upper] {
            assert_eq!(chain_levels(a, triangle), 5, "{triangle}");
        }
    }

    #[test]
    fn narrow_levels_are_not_kept() {
        let (crow, col, _) = grid(5, 3, 1);
        let a = validate((15, 15), &crow, &col, Order::Sorted).unwrap();
        // 15 rows over 7 levels: a mean width of 2.
        assert!(Schedule::of_csr(a, Triangle::Lower, 2).unwrap().is_some());
        assert!(Schedule::of_csr(a, Triangle::Lower, 3).unwrap().is_none());
    }

    #[test]
    fn rows_run_after_their_level() {
        let (crow, col, _) = grid(40, 30, 2);
        let a = validate((1200, 1200), &crow, &col, Order::Sorted).unwrap();
        let s = Schedule::of_csr(a, Triangle::Lower, 0).unwrap().unwrap();
        let done: Vec<AtomicBool> = (0..1200).map(|_| AtomicBool::new(false)).collect();
        on_pool(3, || {
            s.for_each_row(|row| {
                for &c in a.row(row) {
                    let c = c as usize;
                    assert!(
                        c >= row || done[c].load(Ordering::Relaxed),
                        "{row} before {c}"
                    );
                }
                done[row].store(true, Ordering::Relaxed);
            });
        });
        assert!(done.iter().all(|d| d.load(Ordering::Relaxed)));
    }

    #[test]
    fn chain_puts_one_row_per_level() {
        let s = schedule::<u32>(&[1, 2], &[0, 1], 3, Triangle::Lower).unwrap();
        assert_eq!(
            s,
            Schedule {
                row_order: vec![0, 1, 2],
                level_sizes: vec![1, 1, 1]
            }
        );
    }

    #[test]
    fn backward_runs_from_the_last_row() {
        let s = schedule::<u32>(&[0, 1], &[1, 2], 3, Triangle::Upper).unwrap();
        assert_eq!(
            s,
            Schedule {
                row_order: vec![2, 1, 0],
                level_sizes: vec![1, 1, 1]
            }
        );
    }

    #[test]
    fn independent_rows_share_level_zero() {
        let s = schedule::<u32>(&[], &[], 3, Triangle::Lower).unwrap();
        assert_eq!(
            s,
            Schedule {
                row_order: vec![0, 1, 2],
                level_sizes: vec![3]
            }
        );
    }

    #[test]
    fn rejects_a_non_strict_edge() {
        assert_eq!(
            schedule::<u32>(&[1], &[1], 3, Triangle::Lower),
            Err(NativeError::Edge { position: 0 })
        );
    }

    #[test]
    fn rejects_an_unallocatable_size() {
        for n in [usize::MAX, usize::MAX / 4] {
            assert_eq!(
                schedule::<u32>(&[], &[], n, Triangle::Lower),
                Err(NativeError::Allocation {
                    what: "level bounds"
                })
            );
        }
    }
}
