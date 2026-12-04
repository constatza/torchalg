//! Zero-fill incomplete LU of a dense row-major matrix.
//!
//! # References
//!
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
//!   §10.3.2, Algorithm 10.4 (ILU(0)).
#![forbid(unsafe_code)]

use crate::csr::check;
use crate::error::NativeError;

/// ILU(0) of the row-major `n x n` matrix `a`, `L` (unit diagonal implied) and `U` packed.
///
/// Right-looking, in the pivot order of the torch path: at pivot `k` the stored entries of
/// column `k` below the diagonal are scaled by `a_kk`, then every stored entry `(i, j)` of
/// the block they span with the stored entries of row `k` right of the diagonal takes one
/// `l_ik * u_kj` subtraction. The pattern is every `a_ij != 0` (NaN is pattern). A zero
/// pivot is not an error: it propagates `inf`/`NaN` exactly as the torch path does.
///
/// # Errors
/// [`NativeError::Length`] when `a.len() != n * n`.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.dense_ilu0_factor`.
pub fn dense_ilu0(a: &[f64], n: usize) -> Result<Vec<f64>, NativeError> {
    check("matrix", n.saturating_mul(n), a.len())?;
    let stored = |i: usize, j: usize| a[i * n + j] != 0.0;
    let mut factor = a.to_vec();
    let mut rows_below: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, row) in a.chunks_exact(n.max(1)).enumerate() {
        for (j, &value) in row[..i].iter().enumerate() {
            if value != 0.0 {
                rows_below[j].push(i);
            }
        }
    }
    for (k, rows) in rows_below.iter().enumerate() {
        let columns: Vec<usize> = (k + 1..n).filter(|&j| stored(k, j)).collect();
        let pivot = factor[k * n + k];
        for &i in rows {
            factor[i * n + k] /= pivot;
        }
        for &i in rows {
            let l_ik = factor[i * n + k];
            for &j in &columns {
                if stored(i, j) {
                    factor[i * n + j] -= l_ik * factor[k * n + j];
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
    fn dense_block_is_plain_lu() {
        let f = dense_ilu0(&[4.0, 3.0, 6.0, 3.0], 2).unwrap();
        assert_eq!(f, vec![4.0, 3.0, 1.5, 3.0 - 1.5 * 3.0]);
    }

    #[test]
    fn fill_outside_the_pattern_is_dropped() {
        // Arrow matrix: the (1, 2) fill from pivot 0 is not stored.
        let a = [2.0, 1.0, 1.0, 1.0, 2.0, 0.0, 1.0, 0.0, 2.0];
        let f = dense_ilu0(&a, 3).unwrap();
        assert_eq!(f[5], 0.0);
        assert_eq!(f[7], 0.0);
    }

    #[test]
    fn zero_pivot_propagates() {
        let f = dense_ilu0(&[0.0, 1.0, 1.0, 1.0], 2).unwrap();
        assert!(f[2].is_infinite());
        assert!(f[3].is_infinite());
    }

    #[test]
    fn rejects_wrong_length() {
        assert!(matches!(
            dense_ilu0(&[1.0; 3], 2),
            Err(NativeError::Length { .. })
        ));
    }
}
