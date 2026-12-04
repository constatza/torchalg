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
//!
//! faer resolves one column row by row: `x_i = (b_i - acc) * (1 / d_i)`, `acc` summed
//! from zero over the row's off-diagonal entries, ascending for a lower triangle and
//! descending for an upper one. When the dependency levels are wide (mean width at least
//! [`LEVEL_WIDTH_MIN`]) and a pool of more than one thread runs a one-column solve, the
//! rows of each level resolve in parallel with that same expression, so the result is
//! bitwise faer's. `x` then lives in relaxed `AtomicU64` bits, since `unsafe` is denied
//! and one level's rows are not contiguous.
//!
//! # References
//!
//! - Anderson, E., and Saad, Y. (1989). Solving sparse triangular linear systems on
//!   parallel computers. *International Journal of High Speed Computing*, 1(1), 73-95.
//!   Level scheduling.
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
//!   §11.6.3, Algorithm 11.8 (forward elimination with level scheduling).
#![forbid(unsafe_code)]

use crate::csr::{Csr, Order, Structure, check, faer_shape};
use crate::error::NativeError;
use crate::levels::{self, Schedule};
use crate::par::{ROW_MIN, entries, groups, with_width};
use faer::sparse::linalg::triangular_solve::{
    solve_lower_triangular_transpose_in_place, solve_upper_triangular_transpose_in_place,
};
use faer::sparse::{SparseRowMat, SymbolicSparseRowMat};
use faer::{Conj, Index, MatMut, Par};
use rayon::prelude::*;
use std::borrow::Cow;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Fewest mean rows per level for a level-scheduled substitution. Measured on 2^18 rows
/// in levels of exactly `w` rows at 6 threads: 0.83-1.38x faer at `w = 2048`, 1.19-1.64x
/// at 4096. A substitution has half the work per row of a Gauss-Seidel iteration, so it
/// needs wider levels to pay for each fork-join.
pub(crate) const LEVEL_WIDTH_MIN: usize = 4096;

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

impl Triangle {
    /// Whether entry `(row, col)` lies strictly inside the triangle, so `row` depends on
    /// `col`.
    #[must_use]
    pub fn strict(self, row: usize, col: usize) -> bool {
        match self {
            Triangle::Lower => col < row,
            Triangle::Upper => col > row,
        }
    }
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
    /// The dependency levels, built by the first solve that could split them and kept only
    /// when they reach a mean width of `level_width_min` rows.
    levels: OnceLock<Option<Schedule>>,
    /// A test override of [`LEVEL_WIDTH_MIN`].
    #[cfg(test)]
    level_width_min: usize,
}

impl<I: Index> Triangular<I> {
    /// Validates and copies the triangle: a lower one stores its diagonal last in each
    /// row and solves `L x = b`, an upper one stores it first and solves `U x = b`.
    ///
    /// # Errors
    /// A CSR violation, or a row whose diagonal is not stored at the end (lower) or
    /// start (upper) of the row.
    /// Cost (W, Q, D, complexity): see `torchalg.utils.native.triangular_solver`.
    pub fn new<'a>(
        triangle: Triangle,
        n: usize,
        crow: impl Into<Cow<'a, [I]>>,
        col: impl Into<Cow<'a, [I]>>,
        values: &[f64],
    ) -> Result<Self, NativeError> {
        faer_shape::<I>((n, n))?;
        let a = Csr::from_cow((n, n), crow.into(), col.into(), values, Order::Sorted)?;
        let structure = a.as_ref().structure();
        for row in 0..n {
            let split = structure.diagonal_split(row);
            // The diagonal ends a lower row and starts an upper one.
            let beyond = match triangle {
                Triangle::Lower => split.above,
                Triangle::Upper => split.below,
            };
            if split.diagonal.is_none() || !beyond.is_empty() {
                return Err(NativeError::MissingDiagonal { row });
            }
        }
        let (crow, col, values) = a.into_parts();
        // Cannot panic: `faer_shape` and the sorted validation checked every invariant
        // `new_checked` asserts.
        let symbolic = SymbolicSparseRowMat::new_checked(n, n, crow, None, col);
        Ok(Self {
            triangle,
            matrix: SparseRowMat::new(symbolic, values),
            levels: OnceLock::new(),
            #[cfg(test)]
            level_width_min: LEVEL_WIDTH_MIN,
        })
    }

    /// The stored triangle.
    #[must_use]
    pub fn triangle(&self) -> Triangle {
        self.triangle
    }

    /// The fewest mean rows per level a kept schedule needs.
    #[cfg(not(test))]
    #[allow(clippy::unused_self)] // `self` carries the override under test
    fn level_width_min(&self) -> usize {
        LEVEL_WIDTH_MIN
    }

    /// The fewest mean rows per level a kept schedule needs: the test override.
    #[cfg(test)]
    fn level_width_min(&self) -> usize {
        self.level_width_min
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
        check("rhs", self.matrix.nrows(), x.nrows())?;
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

    /// Solves in place for the one column `x`, level by level when that pays.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `x` does not have one entry per row.
    pub fn solve_column(&self, x: &mut [f64]) -> Result<(), NativeError> {
        if levels::parallel()
            && let Some(levels) = self.levels()
            && x.len() == self.n()
        {
            self.substitute_levels(levels, x);
            return Ok(());
        }
        let n = x.len();
        self.solve_in_place(MatMut::from_column_major_slice_mut(x, n, 1))
    }

    /// Solves in place for the row-major `(n, k)` block `x`: each row's stored entries are
    /// read once for all columns, and column `j` is bitwise [`Self::solve_column`] of
    /// column `j`, since every column keeps faer's one-column expression
    /// `(b_i - acc) * (1 / d_i)` and summation order. Level by level when that pays.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `x` does not have `n * k` entries.
    pub fn solve_block(&self, x: &mut [f64], k: usize) -> Result<(), NativeError> {
        check("rhs", self.n().saturating_mul(k), x.len())?;
        if k == 0 {
            return Ok(());
        }
        if levels::parallel()
            && let Some(levels) = self.levels()
        {
            let load = |v: &AtomicU64| f64::from_bits(v.load(Ordering::Relaxed));
            let xs: Vec<AtomicU64> = x
                .par_iter()
                .with_min_len(ROW_MIN)
                .map(|v| AtomicU64::new(v.to_bits()))
                .collect();
            levels.for_each_row(|row| {
                for (s, w) in groups(k) {
                    with_width!(w, W => {
                        let at = row * k + s;
                        let value = self.resolve_group::<W>(
                            row,
                            std::array::from_fn(|j| load(&xs[at + j])),
                            |c| std::array::from_fn(|j| load(&xs[c * k + s + j])),
                        );
                        for (j, v) in value.iter().enumerate() {
                            xs[at + j].store(v.to_bits(), Ordering::Relaxed);
                        }
                    });
                }
            });
            x.par_iter_mut()
                .zip(&xs)
                .with_min_len(ROW_MIN)
                .for_each(|(v, s)| *v = load(s));
            return Ok(());
        }
        let mut visit = |row: usize| {
            for (s, w) in groups(k) {
                with_width!(w, W => {
                    let at = row * k + s;
                    let value =
                        self.resolve_group::<W>(row, entries(x, at), |c| entries(x, c * k + s));
                    x[at..at + W].copy_from_slice(&value);
                });
            }
        };
        match self.triangle {
            Triangle::Lower => (0..self.n()).for_each(&mut visit),
            Triangle::Upper => (0..self.n()).rev().for_each(&mut visit),
        }
        Ok(())
    }

    /// Row `row`'s solution for `W` columns at once, given their targets and the block
    /// read through `x` (column index to that row's `W` entries): faer's expression per
    /// column, off-diagonal entries summed from zero ascending (lower) or descending
    /// (upper).
    fn resolve_group<const W: usize>(
        &self,
        row: usize,
        target: [f64; W],
        x: impl Fn(usize) -> [f64; W],
    ) -> [f64; W] {
        let a = self.matrix.as_ref();
        let range = a.row_ptr()[row].zx()..a.row_ptr()[row + 1].zx();
        let (cols, vals) = (&a.col_idx()[range.clone()], &a.val()[range]);
        let mut acc = [0.0; W];
        let mut term = |c: &I, v: &f64| {
            let xr = x(c.zx());
            for j in 0..W {
                acc[j] += v * xr[j];
            }
        };
        // `new` checked the diagonal is stored, so neither split can fail.
        let diagonal = match self.triangle {
            Triangle::Lower => {
                let (d, rest) = vals.split_last().expect("diagonal stored");
                cols.iter().zip(rest).for_each(|(c, v)| term(c, v));
                d
            }
            Triangle::Upper => {
                let (d, rest) = vals.split_first().expect("diagonal stored");
                cols[1..]
                    .iter()
                    .zip(rest)
                    .rev()
                    .for_each(|(c, v)| term(c, v));
                d
            }
        };
        let inverse = diagonal.recip();
        std::array::from_fn(|j| (target[j] - acc[j]) * inverse)
    }

    /// The level schedule when wide, built once on first use, so setup and single-thread
    /// solves never pay its `O(nnz)` recurrence (measured +70 % on construction at lap2d
    /// n = 40 000). An allocation failure keeps faer.
    fn levels(&self) -> Option<&Schedule> {
        self.levels
            .get_or_init(|| {
                let a = self.matrix.as_ref();
                // Validated in `new`.
                let structure = Structure::trusted(self.n(), a.row_ptr(), a.col_idx());
                Schedule::of_csr(structure, self.triangle, self.level_width_min())
                    .ok()
                    .flatten()
            })
            .as_ref()
    }

    /// faer's one-column substitution level by level on an atomic copy of `x`, whose
    /// length is checked by the caller.
    fn substitute_levels(&self, levels: &Schedule, x: &mut [f64]) {
        let load = |v: &AtomicU64| f64::from_bits(v.load(Ordering::Relaxed));
        let xs: Vec<AtomicU64> = x
            .par_iter()
            .with_min_len(ROW_MIN)
            .map(|v| AtomicU64::new(v.to_bits()))
            .collect();
        let a = self.matrix.as_ref();
        let (crow, col, values) = (a.row_ptr(), a.col_idx(), a.val());
        levels.for_each_row(|row| {
            let range = crow[row].zx()..crow[row + 1].zx();
            let (cols, vals) = (&col[range.clone()], &values[range]);
            let term = |acc: f64, (c, v): (&I, &f64)| acc + v * load(&xs[c.zx()]);
            // `new` checked the diagonal is stored, so neither split can fail.
            let (diagonal, acc) = match self.triangle {
                Triangle::Lower => {
                    let (d, rest) = vals.split_last().expect("diagonal stored");
                    (d, cols.iter().zip(rest).fold(0.0, term))
                }
                Triangle::Upper => {
                    let (d, rest) = vals.split_first().expect("diagonal stored");
                    (d, cols[1..].iter().zip(rest).rev().fold(0.0, term))
                }
            };
            let value = (load(&xs[row]) - acc) * diagonal.recip();
            xs[row].store(value.to_bits(), Ordering::Relaxed);
        });
        x.par_iter_mut()
            .zip(&xs)
            .with_min_len(ROW_MIN)
            .for_each(|(v, s)| *v = load(s));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{bits, each_pool, grid, seeded};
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

    /// One triangle of the seeded 40 x 30 grid, every level schedule kept.
    fn gated_grid_triangle(triangle: Triangle) -> Triangular<u32> {
        let (crow, col, values) = grid(40, 30, 6);
        let (mut t_crow, mut t_col, mut t_values) = (vec![0_u32], Vec::new(), Vec::new());
        for row in 0..1200 {
            for p in crow[row] as usize..crow[row + 1] as usize {
                let c = col[p] as usize;
                if c == row || triangle.strict(row, c) {
                    t_col.push(col[p]);
                    t_values.push(values[p]);
                }
            }
            t_crow.push(u32::try_from(t_col.len()).unwrap());
        }
        let mut t = Triangular::new(triangle, 1200, &t_crow, &t_col, &t_values).unwrap();
        t.level_width_min = 0;
        t
    }

    #[test]
    fn level_substitution_equals_faer_bitwise() {
        let rhs = seeded(1200, 7);
        for triangle in [Triangle::Lower, Triangle::Upper] {
            let t = gated_grid_triangle(triangle);
            let levels = t.levels().expect("gate forced on");
            let mut want = rhs.clone();
            t.solve_in_place(MatMut::from_column_major_slice_mut(&mut want, 1200, 1))
                .unwrap();
            each_pool(&[1, 3, 7], |threads| {
                let mut got = rhs.clone();
                t.substitute_levels(levels, &mut got);
                assert_eq!(bits(&got), bits(&want), "{triangle}, {threads} threads");
            });
        }
    }

    #[test]
    fn block_substitution_columns_equal_faer_bitwise() {
        for triangle in [Triangle::Lower, Triangle::Upper] {
            // Levels forced on: pools of more than one thread take the level path.
            let t = gated_grid_triangle(triangle);
            for k in [1, 3, 8, 11] {
                let rhs = seeded(1200 * k, 8);
                let want: Vec<Vec<u64>> = (0..k)
                    .map(|j| {
                        let mut column: Vec<f64> = rhs.iter().skip(j).step_by(k).copied().collect();
                        t.solve_in_place(MatMut::from_column_major_slice_mut(&mut column, 1200, 1))
                            .unwrap();
                        bits(&column)
                    })
                    .collect();
                each_pool(&[1, 3, 7], |threads| {
                    let mut got = rhs.clone();
                    t.solve_block(&mut got, k).unwrap();
                    for (j, want) in want.iter().enumerate() {
                        let column: Vec<f64> = got.iter().skip(j).step_by(k).copied().collect();
                        assert_eq!(
                            &bits(&column),
                            want,
                            "{triangle}, k {k}, column {j}, {threads} threads"
                        );
                    }
                });
            }
        }
        assert!(matches!(
            lower().solve_block(&mut [0.0; 5], 2),
            Err(NativeError::Length { what: "rhs", .. })
        ));
    }

    #[test]
    fn narrow_levels_keep_faer() {
        assert!(lower().levels().is_none() && upper().levels().is_none());
    }

    #[test]
    fn rejects_a_short_rhs() {
        let mut x: Mat<f64> = Mat::zeros(2, 1);
        assert!(lower().solve_in_place(x.as_mut()).is_err());
    }
}
