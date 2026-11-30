//! Triangular level schedule: the CPU dependency-level recurrence.
#![forbid(unsafe_code)]

use crate::error::NativeError;
use faer::Index;

/// Which triangle's strict dependencies are scheduled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Lower triangle: row `r` depends on columns `c < r`.
    Forward,
    /// Upper triangle: row `r` depends on columns `c > r`.
    Backward,
}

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
/// `direction`. A row's level is one more than the largest level it depends on.
///
/// # Errors
/// A length mismatch, or an edge that is out of range, out of row order or not
/// strict for `direction`.
pub fn schedule<I: Index>(
    dep_row: &[I],
    dep_col: &[I],
    n: usize,
    direction: Direction,
) -> Result<Schedule, NativeError> {
    if dep_col.len() != dep_row.len() {
        return Err(NativeError::Length {
            what: "dep_col",
            expected: dep_row.len(),
            got: dep_col.len(),
        });
    }
    let mut bounds = vec![0usize; n + 1];
    let mut previous = 0;
    for (position, (&r, &c)) in dep_row.iter().zip(dep_col).enumerate() {
        let (r, c) = (r.zx(), c.zx());
        let strict = match direction {
            Direction::Forward => c < r,
            Direction::Backward => c > r,
        };
        if r < previous || r >= n || c >= n || !strict {
            return Err(NativeError::Column { position });
        }
        previous = r;
        bounds[r + 1] += 1;
    }
    for r in 0..n {
        bounds[r + 1] += bounds[r];
    }
    let mut level = vec![0usize; n];
    let mut visit = |row: usize| {
        if let Some(d) = dep_col[bounds[row]..bounds[row + 1]]
            .iter()
            .map(|c| level[c.zx()])
            .max()
        {
            level[row] = d + 1;
        }
    };
    match direction {
        Direction::Forward => (0..n).for_each(&mut visit),
        Direction::Backward => (0..n).rev().for_each(&mut visit),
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
    let mut row_order = vec![0usize; n];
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
        let s = schedule::<u32>(&[1, 2], &[0, 1], 3, Direction::Forward).unwrap();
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
        let s = schedule::<u32>(&[0, 1], &[1, 2], 3, Direction::Backward).unwrap();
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
        let s = schedule::<u32>(&[], &[], 3, Direction::Forward).unwrap();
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
            schedule::<u32>(&[1], &[1], 3, Direction::Forward),
            Err(NativeError::Column { position: 0 })
        );
    }
}
