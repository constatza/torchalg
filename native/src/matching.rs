//! `BootCMatch` locally-dominant-edge matching: the torch round loop, sequentially.
#![forbid(unsafe_code)]

use crate::error::NativeError;
use faer::Index;

/// `match_of` entry of a vertex that stays unmatched.
pub const UNMATCHED: i64 = -1;

/// Round-based matching over the stored entries of a CSR weight matrix.
///
/// Each round every active vertex `v` points at the lowest column among its heaviest
/// edges to active vertices (self-loops ignored); mutual pointers are matched. A vertex
/// whose heaviest weight is not finite (no candidate, an infinite weight, or a NaN) is
/// deactivated, exactly as the torch loop's `isfinite(row_max)` does.
///
/// # Errors
/// A length mismatch, a non-monotone row pointer, or a column out of range.
pub fn matching<I: Index>(
    crow: &[I],
    col: &[I],
    values: &[f64],
    fine_only: &[bool],
) -> Result<Vec<i64>, NativeError> {
    let n = fine_only.len();
    check(crow, col, values, n)?;
    let mut active: Vec<bool> = fine_only.iter().map(|&f| !f).collect();
    let mut match_of = vec![UNMATCHED; n];
    let mut candidate: Vec<Option<usize>> = vec![None; n];
    while active.iter().any(|&a| a) {
        for v in 0..n {
            candidate[v] = if active[v] {
                heaviest(v, crow, col, values, &active)
            } else {
                None
            };
        }
        // Every pointer of the round is fixed above, so deactivation order is irrelevant.
        for v in 0..n {
            if let Some(c) = candidate[v].filter(|&c| candidate[c] == Some(v)) {
                match_of[v] = i64::try_from(c).map_err(|_| NativeError::IndexOverflow)?;
            }
        }
        for v in 0..n {
            active[v] = active[v] && candidate[v].is_some() && match_of[v] == UNMATCHED;
        }
    }
    Ok(match_of)
}

/// Lowest column among the heaviest edges of `v` to active vertices, or `None` when
/// that heaviest weight is not finite.
fn heaviest<I: Index>(
    v: usize,
    crow: &[I],
    col: &[I],
    values: &[f64],
    active: &[bool],
) -> Option<usize> {
    let range = crow[v].zx()..crow[v + 1].zx();
    let valid = |e: usize| {
        let c = col[e].zx();
        c != v && active[c]
    };
    let mut best = f64::NEG_INFINITY;
    let mut nan = false;
    for e in range.clone().filter(|&e| valid(e)) {
        nan |= values[e].is_nan();
        best = best.max(values[e]);
    }
    if nan || !best.is_finite() {
        return None;
    }
    // Exact equality: `best` is one of the stored values, and ties are bitwise ties.
    #[allow(clippy::float_cmp)]
    let achiever = |e: usize| valid(e) && values[e] == best;
    range.filter(|&e| achiever(e)).map(|e| col[e].zx()).min()
}

fn check<I: Index>(crow: &[I], col: &[I], values: &[f64], n: usize) -> Result<(), NativeError> {
    if crow.len() != n.saturating_add(1) {
        return Err(NativeError::Length {
            what: "crow",
            expected: n.saturating_add(1),
            got: crow.len(),
        });
    }
    if values.len() != col.len() {
        return Err(NativeError::Length {
            what: "values",
            expected: col.len(),
            got: values.len(),
        });
    }
    if crow[0].zx() != 0 {
        return Err(NativeError::RowPointer { row: 0 });
    }
    for row in 0..n {
        let (start, end) = (crow[row].zx(), crow[row + 1].zx());
        if end < start || end > col.len() {
            return Err(NativeError::RowPointer { row });
        }
    }
    match col.iter().position(|c| c.zx() >= n) {
        Some(position) => Err(NativeError::Column { position }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Path 0-1-2-3 with weights 5, 1, 10 (stored symmetrically).
    fn path() -> (Vec<u32>, Vec<u32>, Vec<f64>) {
        (
            vec![0, 1, 3, 5, 6],
            vec![1, 0, 2, 1, 3, 2],
            vec![5.0, 5.0, 1.0, 1.0, 10.0, 10.0],
        )
    }

    #[test]
    fn matches_the_heavy_edges() {
        let (crow, col, values) = path();
        let m = matching(&crow, &col, &values, &[false; 4]).unwrap();
        assert_eq!(m, vec![1, 0, 3, 2]);
    }

    #[test]
    fn fine_only_vertices_stay_unmatched() {
        let (crow, col, values) = path();
        let m = matching(&crow, &col, &values, &[false, false, false, true]).unwrap();
        assert_eq!(m, vec![1, 0, -1, -1]);
    }

    #[test]
    fn infinite_weight_deactivates_its_row() {
        let (crow, col, mut values) = path();
        values[4] = f64::INFINITY;
        let m = matching(&crow, &col, &values, &[false; 4]).unwrap();
        assert_eq!(m[2], UNMATCHED);
    }

    #[test]
    fn rejects_out_of_range_columns() {
        let r = matching(&[0_u32, 1], &[3_u32], &[1.0], &[false]);
        assert_eq!(r, Err(NativeError::Column { position: 0 }));
    }
}
