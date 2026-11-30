//! Triangular level schedule: the CPU dependency-level recurrence.
#![forbid(unsafe_code)]

use crate::error::{NativeError, zeros};
use crate::trsv::Triangle;
use faer::Index;

/// Rows by ascending level, ties by row: equals `argsort(level, stable=True)`.
#[derive(Debug, PartialEq, Eq)]
pub struct Schedule {
    /// Rows sorted by level, stable within a level.
    pub row_order: Vec<usize>,
    /// Number of rows per level.
    pub level_sizes: Vec<usize>,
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
    let mut level: Vec<usize> = zeros("levels", Some(n))?;
    let mut visit = |row: usize| {
        if let Some(d) = dep_col[bounds[row]..bounds[row + 1]]
            .iter()
            .map(|c| level[c.zx()])
            .max()
        {
            level[row] = d + 1;
        }
    };
    match triangle {
        Triangle::Lower => (0..n).for_each(&mut visit),
        Triangle::Upper => (0..n).rev().for_each(&mut visit),
    }
    let num_levels = level.iter().max().map_or(0, |&m| m + 1);
    let mut level_sizes = vec![0usize; num_levels];
    for &l in &level {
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

#[cfg(test)]
mod tests {
    use super::*;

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
