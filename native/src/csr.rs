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
#[cfg(doc)]
use crate::par::dense_dot;
use crate::par::{LANES, ROW_MIN, combine, entries, groups, min_len, with_width};
use faer::Index;
use faer::sparse::{SparseRowMatRef, SymbolicSparseRowMatRef};
use rayon::prelude::*;
use std::borrow::Cow;
use std::ops::Range;

/// Average stored entries per row up to which a product task takes [`ROW_MIN`] rows; the
/// benchmark stencils (5 and 27 per row) stay below it.
const HEAVY_ROW: usize = 32;

/// Fewest stored entries for which a product row sums over [`LANES`] partial sums. Rows of
/// 5-20 scattered entries ran 0.73-0.94x with lanes and 27-40 ran 1.18-1.22x (n = 50 176,
/// 4 threads), so the 5-entry lap2d and most aggregation rows keep one running sum.
pub(crate) const LANED_ROW: usize = 24;

/// The column order a caller needs within each row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Strictly ascending: what faer, binary searches and triangle splits need.
    Sorted,
    /// Any order, repeats allowed: enough for products, which sum in storage order
    /// (over interleaved lanes). torch
    /// CSR does not sort Galerkin products or prolongators.
    Any,
}

/// `Ok` when `got` equals `expected`, else [`NativeError::Length`] naming `what`.
///
/// # Errors
/// [`NativeError::Length`] on a mismatch.
pub(crate) fn check(what: &'static str, expected: usize, got: usize) -> Result<(), NativeError> {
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

    /// `row`'s stored positions split at its diagonal; the columns must ascend
    /// ([`Order::Sorted`]).
    #[must_use]
    pub fn diagonal_split(&self, row: usize) -> DiagonalSplit {
        let range = self.range(row);
        let split = range.start + self.row(row).partition_point(|c| c.zx() < row);
        let diagonal = self.col[split..range.end]
            .first()
            .filter(|c| c.zx() == row)
            .map(|_| split);
        let above = split + usize::from(diagonal.is_some());
        DiagonalSplit {
            below: range.start..split,
            diagonal,
            above: above..range.end,
        }
    }

    /// A structure over arrays already known to pass [`validate`], such as an owned copy
    /// validated on construction; nothing is checked again.
    pub(crate) fn trusted(n_cols: usize, crow: &'a [I], col: &'a [I]) -> Self {
        Self { n_cols, crow, col }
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

/// One row's stored positions around its diagonal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiagonalSplit {
    /// Positions of the columns below the row.
    pub below: Range<usize>,
    /// Position of the diagonal, when stored.
    pub diagonal: Option<usize>,
    /// Positions of the columns above the row.
    pub above: Range<usize>,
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

    /// Fewest rows a product task takes: [`ROW_MIN`], or fewer when rows average more
    /// than [`HEAVY_ROW`] entries, so a few thousand long rows (a smoothed-aggregation
    /// restriction, a Galerkin coarse matrix) still split over the pool: at [`ROW_MIN`]
    /// the 2744-row restriction of box3d n = 64 000 ran as two tasks.
    fn row_min(&self) -> usize {
        let stored = self.values.len().max(1);
        (ROW_MIN * HEAVY_ROW * self.n_rows() / stored).clamp(1, ROW_MIN)
    }

    /// `(A x)_row` in storage order: one running sum for a row shorter than [`LANED_ROW`],
    /// else [`LANES`] interleaved partial sums combined as [`dense_dot`] combines them.
    /// One running sum made the 27-entry box3d rows wait on the add chain (207 against 169
    /// us at n = 64 000 on 4 threads; MKL, int32: 140), while lanes on every row slowed
    /// lap2d Jacobi cycles by 6-17 %.
    fn row(&self, row: usize, x: &[f64]) -> f64 {
        let range = self.structure.range(row);
        if range.len() < LANED_ROW {
            return self.structure.col[range.clone()]
                .iter()
                .zip(&self.values[range])
                .fold(0.0, |s, (&c, v)| s + v * x[c.zx()]);
        }
        gather_dot(
            &self.structure.col[range.clone()],
            &self.values[range],
            |c| x[c],
        )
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
            .with_min_len(self.row_min())
            .for_each(|(i, out)| *out = self.row(first + i, x));
    }

    /// `y += A x`, each row's product added as soon as it is summed.
    pub fn mul_add_into(&self, x: &[f64], y: &mut [f64]) {
        y.par_iter_mut()
            .enumerate()
            .with_min_len(self.row_min())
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
            .with_min_len(self.row_min())
            .for_each(|(row, (out, b))| *out = b - self.row(row, x));
    }

    /// [`Self::row`] for `W` columns of the row-major `k`-column block `x`, from column
    /// `s`: the row's entries are read once and each column keeps `row`'s lanes, tail and
    /// combine, so column `j` is bitwise `row(row, x_j)`.
    fn row_group<const W: usize>(&self, row: usize, x: &[f64], k: usize, s: usize) -> [f64; W] {
        let range = self.structure.range(row);
        if range.len() < LANED_ROW {
            let mut sums = [0.0; W];
            for (&c, v) in self.structure.col[range.clone()]
                .iter()
                .zip(&self.values[range])
            {
                let xr = entries::<W>(x, c.zx() * k + s);
                for j in 0..W {
                    sums[j] += v * xr[j];
                }
            }
            return sums;
        }
        let (columns, tail_columns) = self.structure.col[range.clone()].as_chunks::<LANES>();
        let (values, tail_values) = self.values[range].as_chunks::<LANES>();
        let mut lanes = [[0.0; W]; LANES];
        for (c, v) in columns.iter().zip(values) {
            for l in 0..LANES {
                let xr = entries::<W>(x, c[l].zx() * k + s);
                for j in 0..W {
                    lanes[l][j] += v[l] * xr[j];
                }
            }
        }
        let mut tail = [0.0; W];
        for (&c, v) in tail_columns.iter().zip(tail_values) {
            let xr = entries::<W>(x, c.zx() * k + s);
            for j in 0..W {
                tail[j] += v * xr[j];
            }
        }
        std::array::from_fn(|j| combine(std::array::from_fn(|l| lanes[l][j]), tail[j]))
    }

    /// Rows `first..` of `A X` for the row-major `(n_cols, k)` block `x`, one row of `y`
    /// per output row: `combine(out, sum, flat)` stores each column's sum, `flat` its
    /// index in `y`. Rows split over the current pool.
    fn rows_block(
        &self,
        first: usize,
        x: &[f64],
        k: usize,
        y: &mut [f64],
        combine: impl Fn(&mut f64, f64, usize) + Sync,
    ) {
        if k == 0 {
            return;
        }
        y.par_chunks_mut(k)
            .enumerate()
            .with_min_len(min_len(self.row_min(), k))
            .for_each(|(i, out)| {
                for (s, w) in groups(k) {
                    with_width!(w, W => {
                        let sums = self.row_group::<W>(first + i, x, k, s);
                        for j in 0..W {
                            combine(&mut out[s + j], sums[j], i * k + s + j);
                        }
                    });
                }
            });
    }

    /// `y = (A X)[first..]` for row-major `k`-column blocks: [`Self::mul_rows_into`] per
    /// column, bitwise, with each stored entry read once for all columns.
    pub fn mul_rows_block_into(&self, first: usize, x: &[f64], k: usize, y: &mut [f64]) {
        if k == 1 {
            return self.mul_rows_into(first, x, y);
        }
        self.rows_block(first, x, k, y, |out, sum, _| *out = sum);
    }

    /// `Y += A X` for row-major `k`-column blocks: [`Self::mul_add_into`] per column.
    pub fn mul_add_block_into(&self, x: &[f64], k: usize, y: &mut [f64]) {
        if k == 1 {
            return self.mul_add_into(x, y);
        }
        self.rows_block(0, x, k, y, |out, sum, _| *out += sum);
    }

    /// `RHS - A X` for row-major `k`-column blocks: [`Self::residual_into`] per column.
    pub fn residual_block_into(&self, rhs: &[f64], x: &[f64], k: usize, out: &mut [f64]) {
        if k == 1 {
            return self.residual_into(rhs, x, out);
        }
        self.rows_block(0, x, k, out, |out, sum, flat| *out = rhs[flat] - sum);
    }
}

/// `sum_j values_j x(col_j)` over [`LANES`] interleaved partial sums combined as
/// [`dense_dot`] combines them, the tail summed in order: the lane kernel of a CSR product
/// row and of a Gauss-Seidel row dot, gathering `x` through `col`.
#[inline]
pub(crate) fn gather_dot<I: Index>(col: &[I], values: &[f64], x: impl Fn(usize) -> f64) -> f64 {
    let mut lanes = [0.0; LANES];
    let (cc, ct) = col.as_chunks::<LANES>();
    let (vc, vt) = values.as_chunks::<LANES>();
    for (c, v) in cc.iter().zip(vc) {
        for l in 0..LANES {
            lanes[l] += v[l] * x(c[l].zx());
        }
    }
    let tail = ct.iter().zip(vt).fold(0.0, |s, (j, a)| s + a * x(j.zx()));
    combine(lanes, tail)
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

    /// Wraps arrays a kernel built in CSR order: `crow` of `n_rows + 1` monotone entries
    /// from 0 ending at the stored count, columns below `n_cols`. Nothing is checked
    /// again, so only producers that guarantee this may call it.
    pub(crate) fn trusted(n_cols: usize, crow: Vec<I>, col: Vec<I>, values: Vec<f64>) -> Self {
        debug_assert!(validate((crow.len() - 1, n_cols), &crow, &col, Order::Any).is_ok());
        Self {
            n_cols,
            crow,
            col,
            values,
        }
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
            structure: Structure::trusted(self.n_cols, &self.crow, &self.col),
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

impl Pattern {
    /// The columns of row `i`.
    #[must_use]
    pub fn row(&self, i: usize) -> &[usize] {
        &self.col[self.crow[i]..self.crow[i + 1]]
    }
}

/// Turns `counts`, `counts[0] = 0` and `counts[i + 1]` the size of bucket `i`, into the
/// buckets' offsets in place: `counts[i]` becomes the start of bucket `i`, and the last
/// entry the total.
pub(crate) fn accumulate(counts: &mut [usize]) {
    for i in 1..counts.len() {
        counts[i] += counts[i - 1];
    }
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
    fn diagonal_split_finds_the_stored_diagonal() {
        // Row 0 stores its diagonal, row 1 skips it, row 2 is empty.
        let a = validate((3, 3), &[0_u32, 2, 4, 4], &[0, 2, 0, 2], Order::Sorted).unwrap();
        let split = |below, diagonal, above| DiagonalSplit {
            below,
            diagonal,
            above,
        };
        assert_eq!(a.diagonal_split(0), split(0..0, Some(0), 1..2));
        assert_eq!(a.diagonal_split(1), split(2..3, None, 3..4));
        assert_eq!(a.diagonal_split(2), split(4..4, None, 4..4));
    }

    #[test]
    fn accumulate_turns_shifted_counts_into_offsets() {
        let mut counts = [0, 2, 0, 3];
        accumulate(&mut counts);
        assert_eq!(counts, [0, 2, 2, 5]);
    }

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
    fn block_products_equal_column_products_bitwise() {
        use crate::testing::{bits, each_pool, grid, seeded};

        fn check_block_products(a: &CsrRef<'_, u32>) {
            let n = a.n_rows();
            for k in [1, 5, 8, 13] {
                let (x, rhs, base) = (seeded(n * k, 1), seeded(n * k, 2), seeded(n * k, 3));
                let column = |v: &[f64], j: usize| -> Vec<f64> {
                    v.iter().skip(j).step_by(k).copied().collect()
                };
                each_pool(&[1, 3, 7], |threads| {
                    let (mut product, mut added, mut residual) =
                        (vec![0.0; n * k], base.clone(), vec![0.0; n * k]);
                    a.mul_rows_block_into(0, &x, k, &mut product);
                    a.mul_add_block_into(&x, k, &mut added);
                    a.residual_block_into(&rhs, &x, k, &mut residual);
                    for j in 0..k {
                        let xj = column(&x, j);
                        let mut added_j = column(&base, j);
                        a.mul_add_into(&xj, &mut added_j);
                        let case = format!("k {k}, column {j}, {threads} threads");
                        assert_eq!(bits(&column(&product, j)), bits(&a.mul(&xj)), "{case}");
                        assert_eq!(bits(&column(&added, j)), bits(&added_j), "{case}");
                        let want = a.residual(&column(&rhs, j), &xj);
                        assert_eq!(bits(&column(&residual, j)), bits(&want), "{case}");
                    }
                });
            }
        }

        let n = 4200;
        // Rows of 0 to 40 entries, so both the one-sum rows and the laned rows (with and
        // without a tail) are covered; the columns are unsorted and may repeat.
        let lengths: Vec<u32> = (0..n).map(|i| u32::try_from(i % 41).unwrap()).collect();
        let wide_crow: Vec<u32> = std::iter::once(0)
            .chain(lengths.iter().scan(0, |at, &len| {
                *at += len;
                Some(*at)
            }))
            .collect();
        let wide_col: Vec<u32> = (0..n)
            .flat_map(|i| (0..i % 41).map(move |m| u32::try_from((i * 7 + m * 13) % n).unwrap()))
            .collect();
        let wide_values = seeded(wide_col.len(), 9);
        let (crow, col, values) = grid(70, 60, 8);
        for (crow, col, values) in [
            (&crow, &col, &values),
            (&wide_crow, &wide_col, &wide_values),
        ] {
            check_block_products(&CsrRef::new((n, n), crow, col, values, Order::Any).unwrap());
        }
    }

    #[test]
    fn products_sum_unsorted_rows_in_storage_order() {
        let a = Csr::<u32>::new((1, 3), &[0, 2], &[2, 0], &[1.0, 2.0], Order::Any).unwrap();
        assert_eq!(a.as_ref().mul(&[1.0, 0.0, 3.0]), vec![5.0]);
        assert_eq!(a.as_ref().residual(&[6.0], &[1.0, 0.0, 3.0]), vec![1.0]);
    }
}
