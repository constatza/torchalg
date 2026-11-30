//! Sparse triangular substitution on a prepared, validated CSR triangle.
//!
//! faer's sparse triangular solves take CSC. A CSR triangle read as CSC is the
//! transpose, so the transpose solves apply with no copy: a CSR lower triangle
//! `L` (diagonal last in each row) is an upper `L^T` in CSC with the diagonal last
//! per column, and `solve_upper_triangular_transpose_in_place` then solves
//! `L x = b` as one dot over ascending columns per row. A CSR upper triangle `U`
//! (diagonal first) is a lower `U^T` in CSC and uses the lower-transpose variant.
//! faer only `debug_assert`s the diagonal position, so [`Triangular::new`] checks
//! it. faer's rustdoc says the upper variant expects the diagonal first; its
//! implementation reads the last entry (`next_back`), which is what is used here.
#![forbid(unsafe_code)]

use crate::csr::{CsrRef, Order};
use crate::error::NativeError;
use faer::sparse::linalg::triangular_solve::{
    solve_lower_triangular_transpose_in_place, solve_upper_triangular_transpose_in_place,
};
use faer::sparse::{SparseRowMat, SymbolicSparseRowMat};
use faer::{Conj, Index, MatMut, Par};

/// Which triangle of a square matrix, and so which way its rows are resolved.
///
/// The Python boundary names them `"forward"` and `"backward"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Triangle {
    /// Row `i` depends on columns `j < i`: resolved forward, from the first row.
    Lower,
    /// Row `i` depends on columns `j > i`: resolved backward, from the last row.
    Upper,
}

impl std::fmt::Display for Triangle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Triangle::Lower => "lower",
            Triangle::Upper => "upper",
        })
    }
}

/// An owned, validated CSR triangle with every diagonal entry stored.
pub struct Triangular<I: Index> {
    triangle: Triangle,
    matrix: SparseRowMat<I, f64>,
}

impl<I: Index> Triangular<I> {
    /// Validates and copies the triangle: a lower one stores its diagonal last in each
    /// row and solves `L x = b`, an upper one stores it first and solves `U x = b`.
    ///
    /// # Errors
    /// A CSR violation, or a row whose diagonal is not stored at the end (lower) or
    /// start (upper) of the row.
    pub fn new(
        triangle: Triangle,
        n: usize,
        crow: &[I],
        col: &[I],
        values: &[f64],
    ) -> Result<Self, NativeError> {
        let a = CsrRef::new((n, n), crow, col, values, Order::Sorted)?;
        let structure = a.structure();
        for row in 0..n {
            let cols = structure.row(row);
            let diagonal = match triangle {
                Triangle::Lower => cols.last(),
                Triangle::Upper => cols.first(),
            };
            if diagonal.is_none_or(|c| c.zx() != row) {
                return Err(NativeError::MissingDiagonal { row });
            }
        }
        // Cannot panic: the sorted validation checked every invariant `new_checked` asserts.
        let symbolic = SymbolicSparseRowMat::new_checked(
            n,
            n,
            structure.crow().to_vec(),
            None,
            structure.col().to_vec(),
        );
        Ok(Self {
            triangle,
            matrix: SparseRowMat::new(symbolic, a.values().to_vec()),
        })
    }

    /// The stored triangle.
    #[must_use]
    pub fn triangle(&self) -> Triangle {
        self.triangle
    }

    /// The number of rows.
    #[must_use]
    pub fn n(&self) -> usize {
        self.matrix.nrows()
    }

    /// Solves in place for every column of `x`.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `x` does not have one row per matrix row.
    pub fn solve_in_place(&self, x: MatMut<'_, f64>) -> Result<(), NativeError> {
        let n = self.matrix.nrows();
        if x.nrows() != n {
            return Err(NativeError::Length {
                what: "rhs",
                expected: n,
                got: x.nrows(),
            });
        }
        let transposed = self.matrix.as_ref().transpose();
        match self.triangle {
            Triangle::Lower => {
                solve_upper_triangular_transpose_in_place(transposed, Conj::No, x, Par::Seq);
            }
            Triangle::Upper => {
                solve_lower_triangular_transpose_in_place(transposed, Conj::No, x, Par::Seq);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{Mat, mat};

    // L = [[2, 0, 0], [1, 3, 0], [0, 4, 5]], diagonal last per row.
    fn lower() -> Triangular<u32> {
        Triangular::new(
            Triangle::Lower,
            3,
            &[0, 1, 3, 5],
            &[0, 0, 1, 1, 2],
            &[2.0, 1.0, 3.0, 4.0, 5.0],
        )
        .unwrap()
    }

    // U = [[2, 1, 0], [0, 3, 4], [0, 0, 5]], diagonal first per row.
    fn upper() -> Triangular<u32> {
        Triangular::new(
            Triangle::Upper,
            3,
            &[0, 2, 4, 5],
            &[0, 1, 1, 2, 2],
            &[2.0, 1.0, 3.0, 4.0, 5.0],
        )
        .unwrap()
    }

    fn assert_close(x: &Mat<f64>, expected: &[&[f64]]) {
        for (i, row) in expected.iter().enumerate() {
            for (j, want) in row.iter().enumerate() {
                assert!((x[(i, j)] - want).abs() < 1e-14, "({i}, {j})");
            }
        }
    }

    // Under `cargo test` (a debug build) faer's `debug_assert!(i == j)` is live, so
    // this pins that CSR `L` with its diagonal last fits the upper-transpose solve.
    #[test]
    fn lower_with_diagonal_last_solves_l_x_equals_b() {
        // Columns: x = [1, 1, 3] and x = [2, 0, 1].
        let mut x: Mat<f64> = mat![[2.0, 4.0], [4.0, 2.0], [19.0, 5.0]];
        lower().solve_in_place(x.as_mut()).unwrap();
        assert_close(&x, &[&[1.0, 2.0], &[1.0, 0.0], &[3.0, 1.0]]);
    }

    #[test]
    fn upper_with_diagonal_first_solves_u_x_equals_b() {
        // x = [1, 1, 3]: U x = [3, 15, 15].
        let mut x: Mat<f64> = mat![[3.0], [15.0], [15.0]];
        upper().solve_in_place(x.as_mut()).unwrap();
        assert_close(&x, &[&[1.0], &[1.0], &[3.0]]);
    }

    #[test]
    fn rejects_a_row_without_its_diagonal_in_place() {
        // Lower triangle whose row 1 stores only column 0.
        let err = Triangular::<u32>::new(Triangle::Lower, 2, &[0, 1, 2], &[0, 0], &[1.0, 1.0])
            .err()
            .unwrap();
        assert_eq!(err, NativeError::MissingDiagonal { row: 1 });
    }

    #[test]
    fn rejects_a_short_rhs() {
        let mut x: Mat<f64> = Mat::zeros(2, 1);
        assert!(lower().solve_in_place(x.as_mut()).is_err());
    }
}
