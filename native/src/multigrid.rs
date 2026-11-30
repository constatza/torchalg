//! Multigrid V- and W-cycle apply over a prepared, validated hierarchy.
//!
//! A literal port of the torch cycles (`torchalg.multigrid.cycle`): pre-smooth from the
//! zero guess, then `gamma` rounds of residual `rhs - A x`, restriction `R r`, the
//! recursive coarse correction and `x + P e`, then post-smoothing; the coarsest level
//! solves with the exported LU factors or applies the exported (pseudo-)inverse. Every
//! elementwise expression keeps the torch operand order, so the two paths differ only in
//! the summation order of the products.
//!
//! Every level smooths with symmetric Gauss-Seidel, a sequential recurrence on either
//! path. Weighted Jacobi is four products per level, which here run on one thread against
//! torch's several, and measured slower than the torch cycle; it stays there.
#![forbid(unsafe_code)]

use crate::error::NativeError;
use crate::gauss_seidel::SymmetricGaussSeidel;
use crate::par::dense_dot;
use crate::par::{DOT_CHUNK, ROW_MIN};
use rayon::prelude::*;

/// An owned, validated CSR matrix with `u32` indices, used only in products.
///
/// A row's columns may come in any order (torch CSR does not sort the Galerkin products
/// or prolongators); a product sums them in storage order.
pub struct Csr {
    n_cols: usize,
    crow: Vec<u32>,
    col: Vec<u32>,
    values: Vec<f64>,
}

impl Csr {
    /// Validates and copies an `n_rows x n_cols` CSR matrix.
    ///
    /// # Errors
    /// A row pointer that is not monotone from 0 to the stored count, a column out of
    /// range, or arrays of mismatched lengths.
    pub fn new(
        (n_rows, n_cols): (usize, usize),
        crow: &[u32],
        col: &[u32],
        values: &[f64],
    ) -> Result<Self, NativeError> {
        check("crow", n_rows.saturating_add(1), crow.len())?;
        if let Some(row) = (0..n_rows).find(|&r| crow[r] > crow[r + 1]) {
            return Err(NativeError::RowPointer { row });
        }
        if crow[0] != 0 {
            return Err(NativeError::RowPointer { row: 0 });
        }
        check("col", crow[n_rows] as usize, col.len())?;
        check("values", col.len(), values.len())?;
        if let Some(position) = col.iter().position(|&c| c as usize >= n_cols) {
            return Err(NativeError::Column { position });
        }
        Ok(Self {
            n_cols,
            crow: crow.to_vec(),
            col: col.to_vec(),
            values: values.to_vec(),
        })
    }

    pub(crate) fn n_rows(&self) -> usize {
        self.crow.len() - 1
    }

    pub(crate) fn n_cols(&self) -> usize {
        self.n_cols
    }

    fn row(&self, row: usize, x: &[f64]) -> f64 {
        let (start, end) = (self.crow[row] as usize, self.crow[row + 1] as usize);
        self.col[start..end]
            .iter()
            .zip(&self.values[start..end])
            .fold(0.0, |s, (&c, v)| s + v * x[c as usize])
    }

    fn mul(&self, x: &[f64]) -> Vec<f64> {
        (0..self.n_rows())
            .into_par_iter()
            .with_min_len(ROW_MIN)
            .map(|row| self.row(row, x))
            .collect()
    }

    /// `y = A x` into an existing buffer of one entry per row.
    pub(crate) fn mul_into(&self, x: &[f64], y: &mut [f64]) {
        y.par_iter_mut()
            .enumerate()
            .with_min_len(ROW_MIN)
            .for_each(|(row, out)| *out = self.row(row, x));
    }

    /// `rhs - A x`, each row's product subtracted as soon as it is summed.
    pub(crate) fn residual(&self, rhs: &[f64], x: &[f64]) -> Vec<f64> {
        rhs.par_iter()
            .enumerate()
            .with_min_len(ROW_MIN)
            .map(|(row, b)| b - self.row(row, x))
            .collect()
    }
}

/// A non-coarsest level: its matrix, Gauss-Seidel smoother and transfers to the next level.
///
/// The smoother is the same symmetric Gauss-Seidel core the standalone smoother runs, so
/// the cycle's sweeps equal the torch cycle's bitwise.
pub struct FineLevel {
    a: Csr,
    smoother: SymmetricGaussSeidel<u32>,
    p: Csr,
    r: Csr,
}

impl FineLevel {
    /// Bundles one level; dimensions are checked by [`Hierarchy::new`].
    #[must_use]
    pub fn new(a: Csr, smoother: SymmetricGaussSeidel<u32>, p: Csr, r: Csr) -> Self {
        Self { a, smoother, p, r }
    }

    fn n(&self) -> usize {
        self.a.n_rows()
    }

    /// `steps` symmetric iterations from `x`, or from zero for `None`.
    fn smooth(&self, rhs: &[f64], x: Option<&[f64]>, steps: usize) -> Vec<f64> {
        self.smoother
            .smooth(rhs, x, steps, None)
            .expect("level lengths are checked at construction")
    }
}

/// Pivoted dense LU factors of the coarsest matrix, as LAPACK `getrf` returns them.
pub struct Lu {
    n: usize,
    /// Row-major `n x n`: unit lower `L` below the diagonal, `U` on and above it.
    factors: Vec<f64>,
    /// 0-based row swaps, applied in order.
    pivots: Vec<usize>,
}

impl Lu {
    /// Validates the factors; `pivots` are LAPACK's 1-based row swaps.
    ///
    /// # Errors
    /// [`NativeError::Length`] on a shape mismatch, [`NativeError::Pivot`] on a pivot
    /// outside `1..=n`.
    pub fn new(n: usize, lu: &[f64], pivots: &[i32]) -> Result<Self, NativeError> {
        check("coarse lu", n.saturating_mul(n), lu.len())?;
        check("coarse pivots", n, pivots.len())?;
        let pivots = pivots
            .iter()
            .enumerate()
            .map(|(position, &p)| match usize::try_from(p) {
                Ok(p) if (1..=n).contains(&p) => Ok(p - 1),
                _ => Err(NativeError::Pivot { position }),
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            n,
            factors: lu.to_vec(),
            pivots,
        })
    }

    /// `getrs`: the row swaps, then the unit-lower and upper substitutions.
    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut b = rhs.to_vec();
        for (i, &p) in self.pivots.iter().enumerate() {
            b.swap(i, p);
        }
        for i in 0..n {
            let row = &self.factors[i * n..i * n + i];
            b[i] -= dense_dot(row, &b[..i]);
        }
        for i in (0..n).rev() {
            let row = &self.factors[i * n..(i + 1) * n];
            b[i] = (b[i] - dense_dot(&row[i + 1..], &b[i + 1..])) / row[i];
        }
        b
    }
}

/// `inverse @ rhs` with a row-major `n x n` (pseudo-)inverse of the coarsest matrix.
pub struct Inverse {
    n: usize,
    values: Vec<f64>,
}

impl Inverse {
    /// Validates the shape.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `values` is not `n * n` long.
    pub fn new(n: usize, values: &[f64]) -> Result<Self, NativeError> {
        check("coarse inverse", n.saturating_mul(n), values.len())?;
        Ok(Self {
            n,
            values: values.to_vec(),
        })
    }

    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        // Each task takes at least DOT_CHUNK entries' worth of rows.
        (0..self.n)
            .into_par_iter()
            .with_min_len((DOT_CHUNK / self.n.max(1)).max(1))
            .map(|i| dense_dot(&self.values[i * self.n..(i + 1) * self.n], rhs))
            .collect()
    }
}

/// The direct solve of the coarsest level.
pub enum Coarse {
    /// `getrs` with the exported LU factors.
    Lu(Lu),
    /// One product with the exported (pseudo-)inverse.
    Inverse(Inverse),
}

impl Coarse {
    fn n(&self) -> usize {
        match self {
            Coarse::Lu(lu) => lu.n,
            Coarse::Inverse(inverse) => inverse.n,
        }
    }

    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        match self {
            Coarse::Lu(lu) => lu.solve(rhs),
            Coarse::Inverse(inverse) => inverse.solve(rhs),
        }
    }
}

/// How many coarse corrections each visit of a level makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gamma {
    /// One correction: the V-cycle.
    V,
    /// Two corrections, the residual recomputed before the second: the W-cycle.
    W,
}

impl Gamma {
    fn corrections(self) -> usize {
        match self {
            Gamma::V => 1,
            Gamma::W => 2,
        }
    }
}

/// A prepared hierarchy and the cycle that applies it.
pub struct Hierarchy {
    fine: Vec<FineLevel>,
    coarsest: Coarse,
    gamma: Gamma,
    n_pre: usize,
    n_post: usize,
}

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

impl Hierarchy {
    /// Checks that consecutive levels chain: `A` square, `P` is `n x n_next`, `R` is
    /// `n_next x n`, and the coarsest solve matches the last `n_next`.
    ///
    /// # Errors
    /// [`NativeError::Length`] at the first dimension that does not chain.
    pub fn new(
        fine: Vec<FineLevel>,
        coarsest: Coarse,
        gamma: Gamma,
        n_pre: usize,
        n_post: usize,
    ) -> Result<Self, NativeError> {
        let mut next = None;
        for level in &fine {
            let n = level.n();
            if let Some(expected) = next {
                check("level matrix", expected, n)?;
            }
            check("matrix columns", n, level.a.n_cols)?;
            check("gauss-seidel rows", n, level.smoother.n())?;
            check("prolongation rows", n, level.p.n_rows())?;
            check("restriction columns", n, level.r.n_cols)?;
            check("restriction rows", level.p.n_cols, level.r.n_rows())?;
            next = Some(level.p.n_cols);
        }
        if let Some(expected) = next {
            check("coarsest matrix", expected, coarsest.n())?;
        }
        Ok(Self {
            fine,
            coarsest,
            gamma,
            n_pre,
            n_post,
        })
    }

    /// Rows of the finest level.
    #[must_use]
    pub fn n(&self) -> usize {
        self.fine
            .first()
            .map_or_else(|| self.coarsest.n(), FineLevel::n)
    }

    /// One cycle from the zero guess.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` does not have one entry per finest row.
    pub fn apply(&self, rhs: &[f64]) -> Result<Vec<f64>, NativeError> {
        check("rhs", self.n(), rhs.len())?;
        Ok(self.cycle(0, rhs))
    }

    fn cycle(&self, depth: usize, rhs: &[f64]) -> Vec<f64> {
        let Some(level) = self.fine.get(depth) else {
            return self.coarsest.solve(rhs);
        };
        let mut x = level.smooth(rhs, None, self.n_pre);
        for _ in 0..self.gamma.corrections() {
            let residual = level.a.residual(rhs, &x);
            let coarse = self.cycle(depth + 1, &level.r.mul(&residual));
            for (xi, pe) in x.iter_mut().zip(level.p.mul(&coarse)) {
                *xi += pe;
            }
        }
        level.smooth(rhs, Some(&x), self.n_post)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-14;
    // A = tridiag(-1, 2, -1) on 4 rows; P aggregates pairs, R = P^T.
    const CROW: [u32; 5] = [0, 2, 5, 8, 10];
    const COL: [u32; 10] = [0, 1, 0, 1, 2, 1, 2, 3, 2, 3];
    const VALUES: [f64; 10] = [2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0];

    fn gauss_seidel() -> SymmetricGaussSeidel<u32> {
        SymmetricGaussSeidel::new(4, &CROW, &COL, &VALUES, TOL).unwrap()
    }

    fn two_level(gamma: Gamma, n_pre: usize, n_post: usize) -> Hierarchy {
        let a = Csr::new((4, 4), &CROW, &COL, &VALUES).unwrap();
        let p = Csr::new((4, 2), &[0, 1, 2, 3, 4], &[0, 0, 1, 1], &[1.0; 4]).unwrap();
        let r = Csr::new((2, 4), &[0, 2, 4], &[0, 1, 2, 3], &[1.0; 4]).unwrap();
        // R A P = [[2, -1], [-1, 2]]; getrf: no swap, L21 = -1/2, U = [[2, -1], [0, 3/2]].
        let lu = Lu::new(2, &[2.0, -1.0, -0.5, 1.5], &[1, 2]).unwrap();
        let level = FineLevel::new(a, gauss_seidel(), p, r);
        Hierarchy::new(vec![level], Coarse::Lu(lu), gamma, n_pre, n_post).unwrap()
    }

    #[test]
    fn coarse_lu_solves_the_galerkin_system() {
        let lu = Lu::new(2, &[2.0, -1.0, -0.5, 1.5], &[1, 2]).unwrap();
        let x = lu.solve(&[1.0, 1.0]);
        assert!((x[0] - 1.0).abs() < 1e-15 && (x[1] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn lu_replays_row_swaps() {
        // A = [[0, 1], [2, 3]]: getrf swaps rows 1 and 2, L21 = 0, U = [[2, 3], [0, 1]].
        let lu = Lu::new(2, &[2.0, 3.0, 0.0, 1.0], &[2, 2]).unwrap();
        // A x = [1, 5] has x = [1, 1].
        let x = lu.solve(&[1.0, 5.0]);
        assert!((x[0] - 1.0).abs() < 1e-15 && (x[1] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn v_cycle_without_smoothing_is_the_coarse_correction() {
        // x = P (R A P)^-1 R b with b = 1: R b = [2, 2], coarse solution [2, 2].
        let h = two_level(Gamma::V, 0, 0);
        assert_eq!(h.apply(&[1.0; 4]).unwrap(), vec![2.0; 4]);
    }

    #[test]
    fn w_cycle_makes_two_corrections() {
        // Second correction: r = b - A [2,2,2,2] = [-1, 1, 1, -1], R r = [0, 0].
        let h = two_level(Gamma::W, 0, 0);
        assert_eq!(h.apply(&[1.0; 4]).unwrap(), vec![2.0; 4]);
    }

    #[test]
    fn smoothed_cycle_matches_the_hand_assembled_one() {
        let hierarchy = two_level(Gamma::V, 1, 2);
        let rhs = [1.0, -2.0, 0.5, 3.0];
        let level = &hierarchy.fine[0];
        let x = gauss_seidel().smooth(&rhs, None, 1, None).unwrap();
        let ax = level.a.mul(&x);
        let r: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
        let correction = hierarchy.coarsest.solve(&level.r.mul(&r));
        let x: Vec<f64> = x
            .iter()
            .zip(level.p.mul(&correction))
            .map(|(x, p)| x + p)
            .collect();
        let want = gauss_seidel().smooth(&rhs, Some(&x), 2, None).unwrap();
        assert_eq!(hierarchy.apply(&rhs).unwrap(), want);
    }

    #[test]
    fn coarse_inverse_matches_the_coarse_lu() {
        // (R A P)^-1 = [[2, -1], [-1, 2]]^-1 = [[2, 1], [1, 2]] / 3.
        let third = 1.0 / 3.0;
        let inverse = Inverse::new(2, &[2.0 * third, third, third, 2.0 * third]).unwrap();
        let two_level_lu = two_level(Gamma::V, 1, 2);
        let FineLevel { a, p, r, .. } = two_level(Gamma::V, 1, 2).fine.remove(0);
        let level = FineLevel::new(a, gauss_seidel(), p, r);
        let with_inverse =
            Hierarchy::new(vec![level], Coarse::Inverse(inverse), Gamma::V, 1, 2).unwrap();
        let rhs = [1.0, -2.0, 0.5, 3.0];
        let (got, want) = (
            with_inverse.apply(&rhs).unwrap(),
            two_level_lu.apply(&rhs).unwrap(),
        );
        assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-14));
    }

    #[test]
    fn products_accept_unsorted_rows() {
        let a = Csr::new((1, 3), &[0, 2], &[2, 0], &[1.0, 2.0]).unwrap();
        assert_eq!(a.mul(&[1.0, 0.0, 3.0]), vec![5.0]);
    }

    #[test]
    fn rejects_levels_that_do_not_chain() {
        let a = Csr::new((4, 4), &CROW, &COL, &VALUES).unwrap();
        let p = Csr::new((4, 1), &[0, 1, 2, 3, 4], &[0; 4], &[1.0; 4]).unwrap();
        let r = Csr::new((1, 4), &[0, 4], &[0, 1, 2, 3], &[1.0; 4]).unwrap();
        let lu = Lu::new(2, &[1.0, 0.0, 0.0, 1.0], &[1, 2]).unwrap();
        let level = FineLevel::new(a, gauss_seidel(), p, r);
        assert_eq!(
            Hierarchy::new(vec![level], Coarse::Lu(lu), Gamma::V, 1, 1).err(),
            Some(NativeError::Length {
                what: "coarsest matrix",
                expected: 1,
                got: 2
            })
        );
    }

    #[test]
    fn rejects_out_of_range_columns_and_pivots() {
        assert_eq!(
            Csr::new((1, 2), &[0, 1], &[2], &[1.0]).err(),
            Some(NativeError::Column { position: 0 })
        );
        assert_eq!(
            Lu::new(1, &[1.0], &[0]).err(),
            Some(NativeError::Pivot { position: 0 })
        );
        assert_eq!(
            Lu::new(usize::MAX, &[], &[]).err(),
            Some(NativeError::Length {
                what: "coarse lu",
                expected: usize::MAX,
                got: 0
            })
        );
        assert_eq!(
            Inverse::new(2, &[1.0; 3]).err(),
            Some(NativeError::Length {
                what: "coarse inverse",
                expected: 4,
                got: 3
            })
        );
    }

    #[test]
    fn rejects_a_short_rhs() {
        assert_eq!(
            two_level(Gamma::V, 1, 1).apply(&[1.0; 3]),
            Err(NativeError::Length {
                what: "rhs",
                expected: 4,
                got: 3
            })
        );
    }
}
