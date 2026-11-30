//! Validated CSR views. faer's checked constructors panic, so this pass runs first
//! and returns a `Result`; afterwards faer's assertions can no longer fire.
#![forbid(unsafe_code)]

use crate::error::NativeError;
use faer::Index;
use faer::sparse::{SparseRowMatRef, SymbolicSparseRowMatRef};

/// Validates the CSR structure: lengths, monotone row pointer, strictly ascending
/// in-range columns.
///
/// # Errors
/// The first violated invariant.
pub fn structure<'a, I: Index>(
    (n_rows, n_cols): (usize, usize),
    crow: &'a [I],
    col: &'a [I],
) -> Result<SymbolicSparseRowMatRef<'a, I>, NativeError> {
    // A saturated size equals no slice length, so an overflow reports as a mismatch.
    if crow.len() != n_rows.saturating_add(1) {
        return Err(NativeError::Length {
            what: "crow",
            expected: n_rows.saturating_add(1),
            got: crow.len(),
        });
    }
    if crow[0].zx() != 0 {
        return Err(NativeError::RowPointer { row: 0 });
    }
    for row in 0..n_rows {
        let (start, end) = (crow[row].zx(), crow[row + 1].zx());
        if end < start || end > col.len() {
            return Err(NativeError::RowPointer { row });
        }
        let cols = &col[start..end];
        if !cols.is_sorted_by(|a, b| a < b) {
            return Err(NativeError::UnsortedRow { row });
        }
        if cols.last().is_some_and(|c| c.zx() >= n_cols) {
            return Err(NativeError::Column { position: end - 1 });
        }
    }
    let nnz = crow[n_rows].zx();
    if col.len() != nnz {
        return Err(NativeError::Length {
            what: "col",
            expected: nnz,
            got: col.len(),
        });
    }
    // Cannot panic: every invariant new_checked asserts was checked above.
    Ok(SymbolicSparseRowMatRef::new_checked(
        n_rows, n_cols, crow, None, col,
    ))
}

/// Validated CSR matrix view over `values`.
///
/// # Errors
/// A structural violation, or a `values` length other than the stored count.
pub fn csr<'a, I: Index>(
    shape: (usize, usize),
    crow: &'a [I],
    col: &'a [I],
    values: &'a [f64],
) -> Result<SparseRowMatRef<'a, I, f64>, NativeError> {
    let symbolic = structure(shape, crow, col)?;
    if values.len() != col.len() {
        return Err(NativeError::Length {
            what: "values",
            expected: col.len(),
            got: values.len(),
        });
    }
    Ok(SparseRowMatRef::new(symbolic, values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_a_valid_matrix() {
        let m = csr::<u32>((2, 2), &[0, 2, 3], &[0, 1, 1], &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(m.compute_nnz(), 3);
    }

    #[test]
    fn rejects_unsorted_rows() {
        assert_eq!(
            structure::<u32>((1, 2), &[0, 2], &[1, 0]).unwrap_err(),
            NativeError::UnsortedRow { row: 0 }
        );
    }

    #[test]
    fn rejects_out_of_range_columns() {
        assert_eq!(
            structure::<u32>((1, 2), &[0, 1], &[2]).unwrap_err(),
            NativeError::Column { position: 0 }
        );
    }

    #[test]
    fn rejects_a_row_count_whose_pointer_length_overflows() {
        assert_eq!(
            structure::<u32>((usize::MAX, 1), &[0], &[]).unwrap_err(),
            NativeError::Length {
                what: "crow",
                expected: usize::MAX,
                got: 1
            }
        );
    }

    #[test]
    fn rejects_a_short_values_array() {
        assert_eq!(
            csr::<u32>((1, 1), &[0, 1], &[0], &[]).unwrap_err(),
            NativeError::Length {
                what: "values",
                expected: 1,
                got: 0
            }
        );
    }
}
