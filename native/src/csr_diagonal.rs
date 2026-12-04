//! Diagonal of a CSR matrix.
#![forbid(unsafe_code)]

use crate::csr::{CsrRef, Order};
use crate::error::NativeError;
use faer::Index;

/// Diagonal of an `n_rows x n_cols` CSR matrix; a row without a stored diagonal entry
/// reads `0.0`.
///
/// Stored entries are added in storage order onto a zero, the order of the torch
/// `scatter_add` it replaces, so a row repeating its diagonal column sums identically.
///
/// # Errors
/// A CSR violation; columns may come in any order.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.csr_diagonal`.
pub fn diagonal<I: Index>(
    shape: (usize, usize),
    crow: &[I],
    col: &[I],
    values: &[f64],
) -> Result<Vec<f64>, NativeError> {
    Ok(of(CsrRef::new(shape, crow, col, values, Order::Any)?))
}

/// [`diagonal`] of a validated matrix.
#[must_use]
pub fn of<I: Index>(a: CsrRef<'_, I>) -> Vec<f64> {
    let structure = a.structure();
    let mut out = vec![0.0; a.n_rows()];
    for (row, slot) in out.iter_mut().enumerate() {
        let range = structure.range(row);
        for (c, v) in structure.row(row).iter().zip(&a.values()[range]) {
            if c.zx() == row {
                *slot += v;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_stored_diagonal_and_zero_for_missing() {
        // [[2, 1], [0, 0]]
        let d = diagonal((2, 2), &[0_u32, 2, 2], &[0, 1], &[2.0, 1.0]).unwrap();
        assert_eq!(d, vec![2.0, 0.0]);
    }

    #[test]
    fn rejects_bad_row_pointer() {
        assert_eq!(
            diagonal((1, 1), &[0_u32, 3], &[0], &[1.0]),
            Err(NativeError::RowPointer { row: 0 })
        );
    }
}
