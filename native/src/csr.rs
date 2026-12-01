//! The one CSR model: a validator, the borrowed views it returns and the owned copy a
//! prepared operator keeps.
//!
//! [`validate`] is the only structural check. A [`Structure`] or [`CsrRef`] exists only
//! once its arrays passed it, so kernels index them without checking again. faer's checked
//! constructors panic, so [`csr`] validates first, including [`faer_shape`], and returns
//! a `Result`; afterwards faer's assertions can no longer fire. Those constructors check
//! the arrays again, an `O(nnz)` pass: skipping it takes `new_unchecked`, which is
//! `unsafe`, and this crate forbids `unsafe`.
#![forbid(unsafe_code)]

use crate::error::NativeError;
use crate::par::ROW_MIN;
use faer::Index;
use faer::sparse::{SparseRowMatRef, SymbolicSparseRowMatRef};
use rayon::prelude::*;
use std::borrow::Cow;
use std::ops::Range;

/// The column order a caller needs within each row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Strictly ascending: what faer, binary searches and triangle splits need.
    Sorted,
    /// Any order, repeats allowed: enough for products, which sum in storage order. torch
    /// CSR does not sort Galerkin products or prolongators.
    Any,
}

/// `Ok` when `got` equals `expected`, else [`NativeError::Length`] naming `what`.
///
/// # Errors
/// [`NativeError::Length`] on a mismatch.
pub fn check(what: &'static str, expected: usize, got: usize) -> Result<(), NativeError> {
    if expected == got {
        Ok(())
    } else {
        Err(NativeError::Length {
            what,
            expected,
            got,
        })
    }
}

/// A validated CSR structure borrowed from its index arrays.
#[derive(Clone, Copy, Debug)]
pub struct Structure<'a, I> {
    n_cols: usize,
    crow: &'a [I],
    col: &'a [I],
}

/// Validates an `n_rows x n_cols` CSR structure: `crow` has `n_rows + 1` entries, starts
/// at 0, never decreases and ends at the stored count `col.len()`; every column is below
/// `n_cols`; under [`Order::Sorted`] every row's columns strictly ascend.
///
/// # Errors
/// The first violated invariant, rows in order.
pub fn validate<'a, I: Index>(
    (n_rows, n_cols): (usize, usize),
    crow: &'a [I],
    col: &'a [I],
    order: Order,
) -> Result<Structure<'a, I>, NativeError> {
    // A saturated size equals no slice length, so an overflow reports as a mismatch.
    check("crow", n_rows.saturating_add(1), crow.len())?;
    if crow[0].zx() != 0 {
        return Err(NativeError::RowPointer { row: 0 });
    }
    for row in 0..n_rows {
        let (start, end) = (crow[row].zx(), crow[row + 1].zx());
        if end < start || end > col.len() {
            return Err(NativeError::RowPointer { row });
        }
        let cols = &col[start..end];
        let out_of_range = match order {
            Order::Sorted => {
                if !cols.is_sorted_by(|a, b| a < b) {
                    return Err(NativeError::UnsortedRow { row });
                }
                // Ascending, so only the last column can be out of range.
                cols.last()
                    .is_some_and(|c| c.zx() >= n_cols)
                    .then(|| cols.len() - 1)
            }
            Order::Any => cols.iter().position(|c| c.zx() >= n_cols),
        };
        if let Some(offset) = out_of_range {
            return Err(NativeError::Column {
                position: start + offset,
            });
        }
    }
    check("col", crow[n_rows].zx(), col.len())?;
    Ok(Structure { n_cols, crow, col })
}

impl<'a, I: Index> Structure<'a, I> {
    /// The number of rows.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.crow.len() - 1
    }

    /// The number of columns.
    #[must_use]
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// The row pointer.
    #[must_use]
    pub fn crow(&self) -> &'a [I] {
        self.crow
    }

    /// The column indices.
    #[must_use]
    pub fn col(&self) -> &'a [I] {
        self.col
    }

    /// The stored positions of `row`.
    #[must_use]
    pub fn range(&self, row: usize) -> Range<usize> {
        self.crow[row].zx()..self.crow[row + 1].zx()
    }

    /// The columns of `row`.
    #[must_use]
    pub fn row(&self, row: usize) -> &'a [I] {
        &self.col[self.range(row)]
    }

    /// Attaches one value per stored entry.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `values` is not one entry per stored column.
    pub fn with_values(self, values: &'a [f64]) -> Result<CsrRef<'a, I>, NativeError> {
        check("values", self.col.len(), values.len())?;
        Ok(CsrRef {
            structure: self,
            values,
        })
    }
}

/// A validated CSR matrix borrowed from its arrays, `u32`-indexed unless stated.
#[derive(Clone, Copy, Debug)]
pub struct CsrRef<'a, I = u32> {
    structure: Structure<'a, I>,
    values: &'a [f64],
}

impl<'a, I: Index> CsrRef<'a, I> {
    /// Validates an `n_rows x n_cols` CSR matrix ([`validate`], then the values length).
    ///
    /// # Errors
    /// The first violated invariant.
    pub fn new(
        shape: (usize, usize),
        crow: &'a [I],
        col: &'a [I],
        values: &'a [f64],
        order: Order,
    ) -> Result<Self, NativeError> {
        validate(shape, crow, col, order)?.with_values(values)
    }

    /// The validated structure.
    #[must_use]
    pub fn structure(&self) -> Structure<'a, I> {
        self.structure
    }

    /// The stored values.
    #[must_use]
    pub fn values(&self) -> &'a [f64] {
        self.values
    }

    /// The number of rows.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.structure.n_rows()
    }

    /// The number of columns.
    #[must_use]
    pub fn n_cols(&self) -> usize {
        self.structure.n_cols()
    }

    /// An owned copy.
    #[must_use]
    pub fn to_owned(&self) -> Csr<I> {
        Csr {
            n_cols: self.n_cols(),
            crow: self.structure.crow.to_vec(),
            col: self.structure.col.to_vec(),
            values: self.values.to_vec(),
        }
    }

    /// `(A x)_row`, summed in storage order.
    fn row(&self, row: usize, x: &[f64]) -> f64 {
        let range = self.structure.range(row);
        self.structure.col[range.clone()]
            .iter()
            .zip(&self.values[range])
            .fold(0.0, |s, (&c, v)| s + v * x[c.zx()])
    }

    /// `A x`, rows split over the current pool.
    #[must_use]
    pub fn mul(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n_rows()];
        self.mul_into(x, &mut y);
        y
    }

    /// `y = A x` into an existing buffer of one entry per row.
    pub fn mul_into(&self, x: &[f64], y: &mut [f64]) {
        self.mul_rows_into(0, x, y);
    }

    /// `y = (A x)[first..first + y.len()]`: one block of rows, split over the current pool.
    pub fn mul_rows_into(&self, first: usize, x: &[f64], y: &mut [f64]) {
        y.par_iter_mut()
            .enumerate()
            .with_min_len(ROW_MIN)
            .for_each(|(i, out)| *out = self.row(first + i, x));
    }

    /// `y += A x`, each row's product added as soon as it is summed.
    pub fn mul_add_into(&self, x: &[f64], y: &mut [f64]) {
        y.par_iter_mut()
            .enumerate()
            .with_min_len(ROW_MIN)
            .for_each(|(row, out)| *out += self.row(row, x));
    }

    /// `rhs - A x`, each row's product subtracted as soon as it is summed.
    #[must_use]
    pub fn residual(&self, rhs: &[f64], x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_rows()];
        self.residual_into(rhs, x, &mut out);
        out
    }

    /// [`Self::residual`] into an existing buffer of one entry per row.
    pub fn residual_into(&self, rhs: &[f64], x: &[f64], out: &mut [f64]) {
        out.par_iter_mut()
            .zip(rhs)
            .enumerate()
            .with_min_len(ROW_MIN)
            .for_each(|(row, (out, b))| *out = b - self.row(row, x));
    }
}

/// An owned, validated CSR matrix: the copy a prepared operator keeps, so later mutation
/// of the caller's arrays cannot reach it.
pub struct Csr<I = u32> {
    n_cols: usize,
    crow: Vec<I>,
    col: Vec<I>,
    values: Vec<f64>,
}

impl<I: Index> Csr<I> {
    /// Validates and copies an `n_rows x n_cols` CSR matrix.
    ///
    /// # Errors
    /// As [`CsrRef::new`].
    pub fn new(
        shape: (usize, usize),
        crow: &[I],
        col: &[I],
        values: &[f64],
        order: Order,
    ) -> Result<Self, NativeError> {
        Ok(CsrRef::new(shape, crow, col, values, order)?.to_owned())
    }

    /// [`Csr::new`] that moves owned index arrays in instead of copying them, so an index
    /// array narrowed at the boundary is copied once, not twice.
    ///
    /// # Errors
    /// As [`CsrRef::new`].
    pub fn from_cow(
        shape: (usize, usize),
        crow: Cow<'_, [I]>,
        col: Cow<'_, [I]>,
        values: &[f64],
        order: Order,
    ) -> Result<Self, NativeError> {
        CsrRef::new(shape, &crow, &col, values, order)?;
        Ok(Self {
            n_cols: shape.1,
            crow: crow.into_owned(),
            col: col.into_owned(),
            values: values.to_vec(),
        })
    }

    /// The row pointer, columns and values, moved out.
    #[must_use]
    pub fn into_parts(self) -> (Vec<I>, Vec<I>, Vec<f64>) {
        (self.crow, self.col, self.values)
    }

    /// The borrowed view; no validation, the copy was validated on construction.
    #[must_use]
    pub fn as_ref(&self) -> CsrRef<'_, I> {
        CsrRef {
            structure: Structure {
                n_cols: self.n_cols,
                crow: &self.crow,
                col: &self.col,
            },
            values: &self.values,
        }
    }
}

/// An output sparsity pattern: `crow` has `n + 1` entries, columns ascend within a row.
#[derive(Debug, PartialEq, Eq)]
pub struct Pattern {
    /// Row pointer.
    pub crow: Vec<usize>,
    /// Column indices.
    pub col: Vec<usize>,
}

/// `Ok` when both dimensions fit `I`'s signed type, as faer's checked constructors assert
/// (`u32` indices hold `n` only up to `i32::MAX`).
///
/// # Errors
/// [`NativeError::Dimension`] for the first dimension that does not fit.
pub fn faer_shape<I: Index>((n_rows, n_cols): (usize, usize)) -> Result<(), NativeError> {
    // The signed maximum of an unsigned width: half its own maximum.
    let max = I::MAX.zx() / 2;
    match [n_rows, n_cols].into_iter().find(|&n| n > max) {
        Some(n) => Err(NativeError::Dimension { n, max }),
        None => Ok(()),
    }
}

/// Validated sorted CSR matrix as a faer view.
///
/// # Errors
/// As [`CsrRef::new`] with [`Order::Sorted`].
pub fn csr<'a, I: Index>(
    shape: (usize, usize),
    crow: &'a [I],
    col: &'a [I],
    values: &'a [f64],
) -> Result<SparseRowMatRef<'a, I, f64>, NativeError> {
    faer_shape::<I>(shape)?;
    let a = CsrRef::new(shape, crow, col, values, Order::Sorted)?;
    // Cannot panic: every invariant new_checked asserts was checked above.
    let symbolic = SymbolicSparseRowMatRef::new_checked(shape.0, shape.1, crow, None, col);
    Ok(SparseRowMatRef::new(symbolic, a.values()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faer_shape_stops_at_the_signed_maximum() {
        let max = usize::try_from(i32::MAX).unwrap();
        assert_eq!(faer_shape::<u32>((max, max)), Ok(()));
        assert_eq!(
            faer_shape::<u32>((1, max + 1)),
            Err(NativeError::Dimension { n: max + 1, max })
        );
        assert_eq!(faer_shape::<u64>((max + 1, max + 1)), Ok(()));
    }

    fn rejects(shape: (usize, usize), crow: &[u32], col: &[u32], order: Order, want: NativeError) {
        assert_eq!(validate(shape, crow, col, order).err(), Some(want));
    }

    #[test]
    fn accepts_a_valid_matrix() {
        let m = csr::<u32>((2, 2), &[0, 2, 3], &[0, 1, 1], &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(m.compute_nnz(), 3);
    }

    #[test]
    fn rejects_a_row_pointer_of_the_wrong_length() {
        let want = NativeError::Length {
            what: "crow",
            expected: 3,
            got: 2,
        };
        rejects((2, 2), &[0, 1], &[0], Order::Any, want);
    }

    #[test]
    fn rejects_a_row_count_whose_pointer_length_overflows() {
        let want = NativeError::Length {
            what: "crow",
            expected: usize::MAX,
            got: 1,
        };
        rejects((usize::MAX, 1), &[0], &[], Order::Sorted, want);
    }

    #[test]
    fn rejects_a_row_pointer_not_starting_at_zero() {
        rejects(
            (1, 2),
            &[1, 2],
            &[0, 1],
            Order::Any,
            NativeError::RowPointer { row: 0 },
        );
    }

    #[test]
    fn rejects_a_decreasing_row_pointer() {
        rejects(
            (2, 2),
            &[0, 2, 1],
            &[0, 1],
            Order::Any,
            NativeError::RowPointer { row: 1 },
        );
    }

    #[test]
    fn rejects_a_row_overrunning_the_columns() {
        rejects(
            (1, 2),
            &[0, 3],
            &[0, 1],
            Order::Any,
            NativeError::RowPointer { row: 0 },
        );
    }

    #[test]
    fn rejects_columns_beyond_the_stored_count() {
        let want = NativeError::Length {
            what: "col",
            expected: 1,
            got: 2,
        };
        rejects((1, 2), &[0, 1], &[0, 1], Order::Any, want);
    }

    #[test]
    fn rejects_out_of_range_columns() {
        for order in [Order::Sorted, Order::Any] {
            rejects(
                (2, 2),
                &[0, 1, 2],
                &[0, 2],
                order,
                NativeError::Column { position: 1 },
            );
        }
    }

    #[test]
    fn sorted_rejects_a_descending_row() {
        rejects(
            (1, 2),
            &[0, 2],
            &[1, 0],
            Order::Sorted,
            NativeError::UnsortedRow { row: 0 },
        );
    }

    #[test]
    fn sorted_rejects_a_repeated_column() {
        rejects(
            (1, 2),
            &[0, 2],
            &[1, 1],
            Order::Sorted,
            NativeError::UnsortedRow { row: 0 },
        );
    }

    #[test]
    fn any_accepts_descending_and_repeated_columns() {
        assert!(validate::<u32>((1, 2), &[0, 3], &[1, 0, 1], Order::Any).is_ok());
    }

    #[test]
    fn any_reports_the_first_out_of_range_column_of_an_unsorted_row() {
        rejects(
            (1, 2),
            &[0, 3],
            &[1, 5, 0],
            Order::Any,
            NativeError::Column { position: 1 },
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

    #[test]
    fn products_sum_unsorted_rows_in_storage_order() {
        let a = Csr::<u32>::new((1, 3), &[0, 2], &[2, 0], &[1.0, 2.0], Order::Any).unwrap();
        assert_eq!(a.as_ref().mul(&[1.0, 0.0, 3.0]), vec![5.0]);
        assert_eq!(a.as_ref().residual(&[6.0], &[1.0, 0.0, 3.0]), vec![1.0]);
    }
}
