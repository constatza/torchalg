//! Triangular level schedule: the CPU dependency-level recurrence.
#![forbid(unsafe_code)]

use crate::csr::Structure;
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
    pub row_order: Vec<usize>,
    /// Number of rows per level.
    pub level_sizes: Vec<usize>,
}

impl Schedule {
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
                .filter(move |&c| match triangle {
                    Triangle::Lower => c < row,
                    Triangle::Upper => c > row,
                })
        })?;
        // Levels are counted before sorting, so a narrow schedule costs one pass.
        let num_levels = level.iter().max().map_or(0, |&m| m + 1);
        if a.n_rows() < min_width.saturating_mul(num_levels) {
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
            if size <= 2 * GRAIN {
                for &row in rows {
                    visit(row);
                }
            } else {
                rows.par_iter()
                    .with_min_len(GRAIN)
                    .for_each(|&row| visit(row));
            }
        }
    }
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
pub fn schedule<I: Index>(
    dep_row: &[I],
    dep_col: &[I],
    n: usize,
    triangle: Triangle,
) -> Result<Schedule, NativeError> {
    if dep_col.len() != dep_row.len() {
        return Err(NativeError::Length {
            what: "dep_col",
            expected: dep_row.len(),
            got: dep_col.len(),
        });
    }
    let mut bounds: Vec<usize> = zeros("level bounds", n.checked_add(1))?;
    let mut previous = 0;
    for (position, (&r, &c)) in dep_row.iter().zip(dep_col).enumerate() {
        let (r, c) = (r.zx(), c.zx());
        let strict = match triangle {
            Triangle::Lower => c < r,
            Triangle::Upper => c > r,
        };
        if r < previous || r >= n || c >= n || !strict {
            return Err(NativeError::Edge { position });
        }
        previous = r;
        bounds[r + 1] += 1;
    }
    for r in 0..n {
        bounds[r + 1] += bounds[r];
    }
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

/// The rows sorted by `level`, ties by row.
fn sorted(level: &[usize]) -> Result<Schedule, NativeError> {
    let n = level.len();
    let num_levels = level.iter().max().map_or(0, |&m| m + 1);
    let mut level_sizes = vec![0usize; num_levels];
    for &l in level {
        level_sizes[l] += 1;
    }
    // Counting sort by level: stable, so ties keep ascending row order.
    let mut next: Vec<usize> = level_sizes
        .iter()
        .scan(0, |at, &size| {
            let start = *at;
            *at += size;
            Some(start)
        })
        .collect();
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

/// Seeded matrices for the level-scheduled sweep tests across the crate.
#[cfg(test)]
pub(crate) mod testing {
    /// `n` seeded values in `[-0.5, 0.5)`.
    pub(crate) fn seeded(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                #[allow(clippy::cast_precision_loss)]
                let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
                unit - 0.5
            })
            .collect()
    }

    /// CSR `(crow, col, values)` of a nonsymmetric, diagonally dominant 5-point matrix on
    /// an `nx x ny` grid, row-major, with seeded values.
    pub(crate) fn grid(nx: usize, ny: usize, seed: u64) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
        let n = nx * ny;
        let noise = seeded(5 * n, seed);
        let (mut crow, mut col, mut values) = (vec![0_u32], Vec::new(), Vec::new());
        for row in 0..n {
            let (i, j) = (row % nx, row / nx);
            let neighbours = [
                (j > 0).then(|| row - nx),
                (i > 0).then(|| row - 1),
                Some(row),
                (i + 1 < nx).then_some(row + 1),
                (j + 1 < ny).then_some(row + nx),
            ];
            for c in neighbours.into_iter().flatten() {
                col.push(u32::try_from(c).unwrap());
                let v = noise[values.len()];
                values.push(if c == row { 4.0 + v } else { v - 1.0 });
            }
            crow.push(u32::try_from(col.len()).unwrap());
        }
        (crow, col, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::{Order, validate};
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn grid_levels_are_its_antidiagonals() {
        let (crow, col, _) = testing::grid(5, 3, 1);
        let a = validate((15, 15), &crow, &col, Order::Sorted).unwrap();
        for triangle in [Triangle::Lower, Triangle::Upper] {
            let s = Schedule::of_csr(a, triangle, 0).unwrap().unwrap();
            assert_eq!(s.level_sizes, vec![1, 2, 3, 3, 3, 2, 1], "{triangle}");
        }
    }

    #[test]
    fn chain_bound_is_a_grid_row() {
        // Each grid row of 5 links 4 times: at least 5 of the 7 levels.
        let (crow, col, _) = testing::grid(5, 3, 1);
        let a = validate((15, 15), &crow, &col, Order::Sorted).unwrap();
        for triangle in [Triangle::Lower, Triangle::Upper] {
            assert_eq!(chain_levels(a, triangle), 5, "{triangle}");
        }
    }

    #[test]
    fn narrow_levels_are_not_kept() {
        let (crow, col, _) = testing::grid(5, 3, 1);
        let a = validate((15, 15), &crow, &col, Order::Sorted).unwrap();
        // 15 rows over 7 levels: a mean width of 2.
        assert!(Schedule::of_csr(a, Triangle::Lower, 2).unwrap().is_some());
        assert!(Schedule::of_csr(a, Triangle::Lower, 3).unwrap().is_none());
    }

    #[test]
    fn rows_run_after_their_level() {
        let (crow, col, _) = testing::grid(40, 30, 2);
        let a = validate((1200, 1200), &crow, &col, Order::Sorted).unwrap();
        let s = Schedule::of_csr(a, Triangle::Lower, 0).unwrap().unwrap();
        let done: Vec<AtomicBool> = (0..1200).map(|_| AtomicBool::new(false)).collect();
        crate::par::install(crate::par::Threads::new(3).unwrap(), || {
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
            Ok(())
        })
        .unwrap();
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
