//! Diagonal of a CSR matrix.
#![forbid(unsafe_code)]

use crate::error::NativeError;
use faer::Index;

/// Diagonal of an `n`-row CSR matrix; a row without a stored diagonal entry reads `0.0`.
///
/// Stored entries are added in storage order onto a zero, the order of the torch
/// `scatter_add` it replaces, so a row repeating its diagonal column sums identically.
///
/// # Errors
/// A `crow` of the wrong length or not a monotone pointer into `col`, or a `values`
/// length differing from `col`.
pub fn diagonal<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
    values: &[f64],
) -> Result<Vec<f64>, NativeError> {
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
    let mut out = vec![0.0; n];
    for (row, slot) in out.iter_mut().enumerate() {
        let (start, end) = (crow[row].zx(), crow[row + 1].zx());
        if end < start || end > col.len() {
            return Err(NativeError::RowPointer { row });
        }
        for (c, v) in col[start..end].iter().zip(&values[start..end]) {
            if c.zx() == row {
                *slot += v;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_stored_diagonal_and_zero_for_missing() {
        // [[2, 1], [0, 0]]
        let d = diagonal(2, &[0_u32, 2, 2], &[0, 1], &[2.0, 1.0]).unwrap();
        assert_eq!(d, vec![2.0, 0.0]);
    }

    #[test]
    fn rejects_bad_row_pointer() {
        assert_eq!(
            diagonal(1, &[0_u32, 3], &[0], &[1.0]),
            Err(NativeError::RowPointer { row: 0 })
        );
    }
}
