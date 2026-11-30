//! Zero-fill incomplete Cholesky, analysis and numeric factorization in one pass.
#![forbid(unsafe_code)]

use crate::csr;
use crate::error::NativeError;
use faer::Index;
use faer::sparse::SparseRowMatRef;

/// The lower factor `L`, its transpose's structure and the permutation relating them.
#[derive(Debug, PartialEq)]
pub struct Ic0 {
    /// Row pointer of `L`.
    pub crow: Vec<usize>,
    /// Column indices of `L`, ascending per row, diagonal last.
    pub col: Vec<usize>,
    /// Values of `L` in storage order.
    pub values: Vec<f64>,
    /// Row pointer of `L.T`.
    pub upper_crow: Vec<usize>,
    /// Column indices of `L.T`.
    pub upper_col: Vec<usize>,
    /// `L.T.values() == L.values()[transpose_perm]`.
    pub transpose_perm: Vec<usize>,
}

/// The lower pattern: stored entries with `col <= row` and `|value| > 0`.
struct Lower {
    crow: Vec<usize>,
    col: Vec<usize>,
    values: Vec<f64>,
}

impl Lower {
    /// The stored diagonal of `row`, if its last entry is on the diagonal.
    fn diagonal(&self, row: usize) -> Option<f64> {
        let end = self.crow[row + 1];
        (end > self.crow[row] && self.col[end - 1] == row).then(|| self.values[end - 1])
    }
}

/// `sum_k l_ik l_jk` over the ascending columns `k` common to row `i`'s entries in
/// `span` (its positions before the one being computed) and row `j`.
fn common_dot(lower: &Lower, span: (usize, usize), j: usize) -> f64 {
    let (mut left, end) = span;
    let (mut right, right_end) = (lower.crow[j], lower.crow[j + 1]);
    let mut dot = 0.0;
    while left < end && right < right_end {
        match lower.col[left].cmp(&lower.col[right]) {
            std::cmp::Ordering::Less => left += 1,
            std::cmp::Ordering::Greater => right += 1,
            std::cmp::Ordering::Equal => {
                dot += lower.values[left] * lower.values[right];
                left += 1;
                right += 1;
            }
        }
    }
    dot
}

fn lower_pattern<I: Index>(matrix: SparseRowMatRef<'_, I, f64>) -> Lower {
    let n = matrix.nrows();
    let mut lower = Lower {
        crow: Vec::with_capacity(n + 1),
        col: Vec::new(),
        values: Vec::new(),
    };
    lower.crow.push(0);
    for row in 0..n {
        for (c, &v) in matrix.col_idx_of_row(row).zip(matrix.val_of_row(row)) {
            // `abs() > 0` is false for NaN, so NaN drops out like an explicit zero.
            if c <= row && v.abs() > 0.0 {
                lower.col.push(c);
                lower.values.push(v);
            }
        }
        lower.crow.push(lower.col.len());
    }
    lower
}

/// Lowest `(level, row)` among rows whose pivot is not positive.
struct Flagged {
    level: usize,
    row: usize,
    pivot: f64,
}

/// IC(0) of the lower triangle of `matrix`, rows in ascending order.
///
/// Row `i` of `L` is `l_ij = (a_ij - sum_k l_ik l_jk) / l_jj` over the ascending
/// common earlier columns `k`, then `l_ii = sqrt(a_ii - sum_d l_id^2)` with the
/// squares accumulated sequentially in column order. The pattern is the lower entries
/// with `|value| > 0`. A row without a stored non-zero diagonal is treated as having
/// `a_ii = 0`, which always breaks down.
///
/// # Errors
/// An invalid CSR structure; [`NativeError::Ic0Breakdown`] for the flagged row with
/// the smallest `(level, row)` (a pivot `<= 0.0`; NaN is not flagged), `level` being the
/// row's forward dependency level; [`NativeError::MissingDiagonal`] for a missing
/// diagonal whose NaN pivot escaped the breakdown flag.
pub fn ic0<I: Index>(matrix: SparseRowMatRef<'_, I, f64>) -> Result<Ic0, NativeError> {
    let n = matrix.nrows();
    let mut lower = lower_pattern(matrix);
    let mut level = vec![0_usize; n];
    let mut flagged: Option<Flagged> = None;
    let mut missing: Option<usize> = None;

    for i in 0..n {
        let (start, end) = (lower.crow[i], lower.crow[i + 1]);
        let has_diag = end > start && lower.col[end - 1] == i;
        let off_end = if has_diag { end - 1 } else { end };
        let mut dot_diag = 0.0;
        let mut row_level = 0;
        for p in start..off_end {
            let j = lower.col[p];
            row_level = row_level.max(level[j] + 1);
            let dot = common_dot(&lower, (start, p), j);
            // Row j is flagged or reported missing when it stores no diagonal.
            let diag_j = lower.diagonal(j).unwrap_or(f64::NAN);
            let l_ij = (lower.values[p] - dot) / diag_j;
            lower.values[p] = l_ij;
            dot_diag += l_ij * l_ij;
        }
        level[i] = row_level;
        let a_ii = if has_diag { lower.values[end - 1] } else { 0.0 };
        let pivot = a_ii - dot_diag;
        if has_diag {
            lower.values[end - 1] = pivot.sqrt();
        } else {
            missing.get_or_insert(i);
        }
        if pivot <= 0.0
            && flagged
                .as_ref()
                .is_none_or(|f| (row_level, i) < (f.level, f.row))
        {
            flagged = Some(Flagged {
                level: row_level,
                row: i,
                pivot,
            });
        }
    }
    if let Some(f) = flagged {
        return Err(NativeError::Ic0Breakdown {
            row: f.row,
            pivot: f.pivot,
        });
    }
    if let Some(row) = missing {
        return Err(NativeError::MissingDiagonal { row });
    }
    Ok(with_transpose(lower, n))
}

/// Attaches `L.T`'s structure: a stable counting sort of the entries by column.
fn with_transpose(lower: Lower, n: usize) -> Ic0 {
    let nnz = lower.col.len();
    let mut upper_crow = vec![0_usize; n + 1];
    for &c in &lower.col {
        upper_crow[c + 1] += 1;
    }
    for c in 0..n {
        upper_crow[c + 1] += upper_crow[c];
    }
    let mut next = upper_crow.clone();
    let mut upper_col = vec![0_usize; nnz];
    let mut transpose_perm = vec![0_usize; nnz];
    for row in 0..n {
        for p in lower.crow[row]..lower.crow[row + 1] {
            let slot = &mut next[lower.col[p]];
            upper_col[*slot] = row;
            transpose_perm[*slot] = p;
            *slot += 1;
        }
    }
    Ic0 {
        crow: lower.crow,
        col: lower.col,
        values: lower.values,
        upper_crow,
        upper_col,
        transpose_perm,
    }
}

/// Validated entry point for raw CSR arrays of an `n x n` matrix.
///
/// # Errors
/// As [`csr::csr`] and [`ic0`].
pub fn ic0_from_parts<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
    values: &[f64],
) -> Result<Ic0, NativeError> {
    ic0(csr::csr((n, n), crow, col, values)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1-D Laplacian `tridiag(-1, 2, -1)` of order 3.
    fn laplacian() -> (Vec<u32>, Vec<u32>, Vec<f64>) {
        (
            vec![0, 2, 5, 7],
            vec![0, 1, 0, 1, 2, 1, 2],
            vec![2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0],
        )
    }

    #[test]
    fn tridiagonal_ic0_is_the_exact_cholesky() {
        let (crow, col, v) = laplacian();
        let f = ic0_from_parts(3, &crow, &col, &v).unwrap();
        assert_eq!(f.crow, vec![0, 1, 3, 5]);
        assert_eq!(f.col, vec![0, 0, 1, 1, 2]);
        let l10 = -1.0 / 2.0_f64.sqrt();
        let l11 = (2.0 - l10 * l10).sqrt();
        let l21 = -1.0 / l11;
        let l22 = (2.0 - l21 * l21).sqrt();
        assert_eq!(f.values, vec![2.0_f64.sqrt(), l10, l11, l21, l22]);
        assert_eq!(f.upper_crow, vec![0, 2, 4, 5]);
        assert_eq!(f.upper_col, vec![0, 1, 1, 2, 2]);
        assert_eq!(f.transpose_perm, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn explicit_zero_and_upper_entries_leave_the_pattern() {
        let crow = [0_u32, 2, 4];
        let col = [0_u32, 1, 0, 1];
        let f = ic0_from_parts(2, &crow, &col, &[4.0, 0.0, 0.0, 4.0]).unwrap();
        assert_eq!(f.col, vec![0, 1]);
        assert_eq!(f.values, vec![2.0, 2.0]);
    }

    #[test]
    fn breakdown_names_the_smallest_level_then_row() {
        // Diagonal-only matrix: rows 1 and 2 both break at level 0; row 1 wins.
        let crow = [0_u32, 1, 2, 3];
        let col = [0_u32, 1, 2];
        let err = ic0_from_parts(3, &crow, &col, &[1.0, -2.0, -3.0]).unwrap_err();
        assert_eq!(
            err,
            NativeError::Ic0Breakdown {
                row: 1,
                pivot: -2.0
            }
        );
    }

    #[test]
    fn nan_pivot_is_not_flagged() {
        let inf = f64::INFINITY;
        let f = ic0_from_parts(2, &[0_u32, 1, 3], &[0, 0, 1], &[inf, inf, 1.0]).unwrap();
        assert!(f.values[2].is_nan());
    }

    #[test]
    fn missing_diagonal_breaks_down() {
        let err = ic0_from_parts(1, &[0_u32, 0], &[], &[]).unwrap_err();
        assert_eq!(err, NativeError::Ic0Breakdown { row: 0, pivot: 0.0 });
    }

    #[test]
    fn rejects_unsorted_columns() {
        let err = ic0_from_parts(2, &[0_u32, 1, 3], &[0, 1, 0], &[1.0; 3]).unwrap_err();
        assert_eq!(err, NativeError::UnsortedRow { row: 1 });
    }
}
