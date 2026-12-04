//! Zero-fill incomplete LU on the full stored pattern, analysis and numeric in one pass.
//!
//! # References
//!
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
//!   §10.3.2, Algorithm 10.4 (ILU(0)).
#![forbid(unsafe_code)]

use crate::csr;
use crate::error::NativeError;
use faer::Index;
use faer::sparse::SparseRowMatRef;

/// The combined factor's values and the two solve triangles it splits into.
#[derive(Debug, PartialEq)]
pub struct Ilu0 {
    /// Combined factor values in the matrix's storage order (`L` strictly lower, `U` on and above).
    pub values: Vec<f64>,
    /// Row pointer of the unit-lower triangle (explicit unit diagonal last in each row).
    pub lower_crow: Vec<usize>,
    /// Column indices of the unit-lower triangle.
    pub lower_col: Vec<usize>,
    /// Values of the unit-lower triangle.
    pub lower_values: Vec<f64>,
    /// Row pointer of `U`.
    pub upper_crow: Vec<usize>,
    /// Column indices of `U` (diagonal first in each row).
    pub upper_col: Vec<usize>,
    /// Values of `U`.
    pub upper_values: Vec<f64>,
}

/// ILU(0) of `matrix` on its full stored pattern (explicit zeros included), rows ascending.
///
/// Row `i` eliminates its strictly-lower entries `k` in ascending order:
/// `l_ik = a_ik / u_kk`, then `a_ij -= l_ik u_kj` for every stored `j > k` of row `i`.
/// A zero pivot divides unconditionally, as the torch path does.
///
/// # Errors
/// [`NativeError::MissingDiagonal`] for the first row that stores no diagonal entry.
fn ilu0<I: Index>(matrix: SparseRowMatRef<'_, I, f64>) -> Result<Ilu0, NativeError> {
    let n = matrix.nrows();
    let mut values: Vec<f64> = Vec::with_capacity(matrix.val().len());
    let mut col: Vec<usize> = Vec::with_capacity(matrix.val().len());
    let mut crow = Vec::with_capacity(n + 1);
    let mut diag = Vec::with_capacity(n);
    crow.push(0);
    for row in 0..n {
        let start = col.len();
        for (c, &v) in matrix.col_idx_of_row(row).zip(matrix.val_of_row(row)) {
            col.push(c);
            values.push(v);
        }
        // Columns ascend, so the diagonal is the first entry not below `row`.
        let at = start + col[start..].partition_point(|&c| c < row);
        if col.get(at) != Some(&row) {
            return Err(NativeError::MissingDiagonal { row });
        }
        diag.push(at);
        crow.push(col.len());
    }

    // `slot[j]`: the position of column `j` in the row being eliminated, if stored there.
    let mut slot: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        let (start, end) = (crow[i], crow[i + 1]);
        for p in start..end {
            slot[col[p]] = Some(p);
        }
        for p in start..diag[i] {
            let k = col[p];
            values[p] /= values[diag[k]];
            let l_ik = values[p];
            for q in diag[k] + 1..crow[k + 1] {
                if let Some(target) = slot[col[q]] {
                    values[target] -= l_ik * values[q];
                }
            }
        }
        for p in start..end {
            slot[col[p]] = None;
        }
    }
    Ok(split(values, &col, &crow, &diag))
}

/// Splits the combined factor into the unit-lower and upper triangles.
fn split(values: Vec<f64>, col: &[usize], crow: &[usize], diag: &[usize]) -> Ilu0 {
    let n = diag.len();
    let (mut lower_crow, mut lower_col, mut lower_values) = (vec![0], Vec::new(), Vec::new());
    let (mut upper_crow, mut upper_col, mut upper_values) = (vec![0], Vec::new(), Vec::new());
    lower_crow.reserve(n);
    upper_crow.reserve(n);
    for row in 0..n {
        let (below, rest) = (crow[row]..diag[row], diag[row]..crow[row + 1]);
        lower_col.extend_from_slice(&col[below.clone()]);
        lower_values.extend_from_slice(&values[below]);
        lower_col.push(row);
        lower_values.push(1.0);
        lower_crow.push(lower_col.len());
        upper_col.extend_from_slice(&col[rest.clone()]);
        upper_values.extend_from_slice(&values[rest]);
        upper_crow.push(upper_col.len());
    }
    Ilu0 {
        values,
        lower_crow,
        lower_col,
        lower_values,
        upper_crow,
        upper_col,
        upper_values,
    }
}

/// Validated entry point for raw CSR arrays of an `n x n` matrix.
///
/// # Errors
/// As [`csr::csr`] and [`ilu0`].
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.ilu0_factor`.
pub fn ilu0_from_parts<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
    values: &[f64],
) -> Result<Ilu0, NativeError> {
    ilu0(csr::csr((n, n), crow, col, values)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_pattern_is_the_exact_lu() {
        let f = ilu0_from_parts(2, &[0_u32, 2, 4], &[0, 1, 0, 1], &[4.0, 1.0, 2.0, 3.0]).unwrap();
        assert_eq!(f.values, vec![4.0, 1.0, 0.5, 2.5]);
        assert_eq!(f.lower_crow, vec![0, 1, 3]);
        assert_eq!(f.lower_col, vec![0, 0, 1]);
        assert_eq!(f.lower_values, vec![1.0, 0.5, 1.0]);
        assert_eq!(f.upper_crow, vec![0, 2, 3]);
        assert_eq!(f.upper_col, vec![0, 1, 1]);
        assert_eq!(f.upper_values, vec![4.0, 1.0, 2.5]);
    }

    #[test]
    fn fill_outside_the_pattern_is_dropped() {
        // (1, 2) and (2, 1) are not stored, so eliminating by row 0 leaves them out.
        let crow = [0_u32, 3, 5, 7];
        let col = [0_u32, 1, 2, 0, 1, 0, 2];
        let f = ilu0_from_parts(3, &crow, &col, &[4.0, 1.0, 1.0, 1.0, 4.0, 1.0, 4.0]).unwrap();
        assert_eq!(f.values, vec![4.0, 1.0, 1.0, 0.25, 3.75, 0.25, 3.75]);
    }

    #[test]
    fn explicit_zero_stays_in_the_pattern() {
        let f = ilu0_from_parts(2, &[0_u32, 2, 4], &[0, 1, 0, 1], &[4.0, 0.0, 0.0, 4.0]).unwrap();
        assert_eq!(f.upper_col, vec![0, 1, 1]);
        assert_eq!(f.lower_col, vec![0, 0, 1]);
    }

    #[test]
    fn missing_diagonal_names_the_first_row() {
        let err = ilu0_from_parts(2, &[0_u32, 1, 2], &[0, 0], &[1.0, 1.0]).unwrap_err();
        assert_eq!(err, NativeError::MissingDiagonal { row: 1 });
    }

    #[test]
    fn rejects_unsorted_columns() {
        let err = ilu0_from_parts(2, &[0_u32, 1, 3], &[0, 1, 0], &[1.0; 3]).unwrap_err();
        assert_eq!(err, NativeError::UnsortedRow { row: 1 });
    }
}
