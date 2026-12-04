//! Zero-fill incomplete Cholesky of a dense row-major matrix.
//!
//! # References
//!
//! - Meijerink, J. A., and van der Vorst, H. A. (1977). An iterative solution method for
//!   linear systems of which the coefficient matrix is a symmetric M-matrix. *Mathematics
//!   of Computation*, 31(137), 148-162. Incomplete Cholesky on the pattern of `A`.
#![forbid(unsafe_code)]

use crate::csr::check;
use crate::error::NativeError;

/// IC(0) of the lower triangle of the row-major `n x n` matrix `a`, as a dense lower factor.
///
/// Right-looking, in the pivot order of the torch path: at pivot `k` the entry `(k, k)` is
/// square-rooted, the stored entries below it are scaled by it, then every stored lower
/// entry `(i, j)` with `i, j` among those rows takes one `l_ik * l_jk` subtraction. The
/// pattern is the lower entries with `|a_ij| > 0` (NaN is not pattern); everything else
/// is exactly zero in the result.
///
/// # Errors
/// [`NativeError::Length`] when `a.len() != n * n`; [`NativeError::Ic0Breakdown`] for the
/// first pivot that is `<= 0.0` (NaN is not flagged), which also covers a zero or missing
/// diagonal.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.dense_ic0_factor`.
pub fn dense_ic0(a: &[f64], n: usize) -> Result<Vec<f64>, NativeError> {
    check("matrix", n.saturating_mul(n), a.len())?;
    let in_pattern = |i: usize, j: usize| j <= i && a[i * n + j].abs() > 0.0;
    let mut rows_below: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut factor = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            if in_pattern(i, j) {
                factor[i * n + j] = a[i * n + j];
                if j < i {
                    rows_below[j].push(i);
                }
            }
        }
    }
    for (k, rows) in rows_below.iter().enumerate() {
        let pivot = factor[k * n + k];
        if pivot <= 0.0 {
            return Err(NativeError::Ic0Breakdown { row: k, pivot });
        }
        let diagonal = pivot.sqrt();
        factor[k * n + k] = diagonal;
        for &i in rows {
            factor[i * n + k] /= diagonal;
        }
        for (p, &i) in rows.iter().enumerate() {
            let l_ik = factor[i * n + k];
            for &j in &rows[..=p] {
                if in_pattern(i, j) {
                    factor[i * n + j] -= l_ik * factor[j * n + k];
                }
            }
        }
    }
    Ok(factor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tridiagonal_is_the_exact_cholesky() {
        let a = [2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0];
        let f = dense_ic0(&a, 3).unwrap();
        let l10 = -1.0 / 2.0_f64.sqrt();
        let l11 = (2.0 - l10 * l10).sqrt();
        let l21 = -1.0 / l11;
        let l22 = (2.0 - l21 * l21).sqrt();
        assert_eq!(
            f,
            vec![2.0_f64.sqrt(), 0.0, 0.0, l10, l11, 0.0, 0.0, l21, l22]
        );
    }

    #[test]
    fn breakdown_names_the_first_bad_pivot() {
        let a = [4.0, 1.0, 0.0, 1.0, 4.0, 3.0, 0.0, 3.0, 1.0];
        let err = dense_ic0(&a, 3).unwrap_err();
        let NativeError::Ic0Breakdown { row, pivot } = err else {
            panic!("expected a breakdown, got {err:?}");
        };
        assert_eq!(row, 2);
        assert!(pivot < 0.0);
    }

    #[test]
    fn zero_diagonal_breaks_down() {
        let err = dense_ic0(&[0.0, 1.0, 1.0, 2.0], 2).unwrap_err();
        assert_eq!(err, NativeError::Ic0Breakdown { row: 0, pivot: 0.0 });
    }

    #[test]
    fn rejects_wrong_length() {
        assert!(matches!(
            dense_ic0(&[1.0; 3], 2),
            Err(NativeError::Length { .. })
        ));
    }
}
