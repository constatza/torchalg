//! Symmetric Gauss-Seidel on a prepared, validated CSR matrix.
//!
//! One symmetric iteration is a forward sweep over the rows in ascending order then a
//! backward sweep in descending order, each updating `x` in place. Row `i` splits its
//! stored entries by position against the diagonal into `lower = Σ_{j<i} a_ij x_j` and
//! `upper = Σ_{j>i} a_ij x_j`, each summed over ascending columns. The forward sweep
//! sets `x_i = ((b_i - upper) - lower) / a_ii`, which is the torch path's
//! `(D + L) x = b - U x_old` per row; the backward sweep sets
//! `x_i = ((b_i - lower) - upper) / a_ii`. The torch path takes `U x` from a library
//! product and solves with a library substitution, so the two agree to rounding, not
//! bitwise.
//!
//! A row whose diagonal is missing or at most `zero_pivot_tol` in magnitude is frozen
//! to its target, as the torch path's identity rows: `x_i = b_i - upper` forward and
//! `x_i = b_i - lower` backward. A row outside the optional `active` mask keeps its
//! value for the whole call. A block of right-hand sides sweeps one column at a time.
#![forbid(unsafe_code)]

use crate::csr;
use crate::error::NativeError;
use faer::Index;

/// An owned, validated CSR matrix with its diagonal and zero-pivot rows resolved.
pub struct SymmetricGaussSeidel<I: Index> {
    col: Vec<I>,
    values: Vec<f64>,
    /// Per row, the stored positions `start..lower_end` hold `j < i` and
    /// `upper_start..end` hold `j > i`; precomputed so a sweep never branches per entry.
    lower: Vec<(usize, usize)>,
    upper: Vec<(usize, usize)>,
    diagonal: Vec<f64>,
    frozen: Vec<bool>,
}

/// Writes `Σ_p a_p x[j_p, c]` for every column `c` of the row-major `(n, k)` block `x`
/// into `out` (length `k`), loading each stored entry once for all columns.
///
/// Each column sums in four interleaved lanes plus a sequential tail, combined in a fixed
/// order, so a column's value does not depend on `k`.
fn dot_block<I: Index>(
    col: &[I],
    values: &[f64],
    x: &[f64],
    k: usize,
    lanes: &mut [f64],
    out: &mut [f64],
) {
    lanes.fill(0.0);
    out.fill(0.0);
    let (cc, ct) = col.split_at(col.len() / 4 * 4);
    let (vc, vt) = values.split_at(cc.len());
    for (c, v) in cc.chunks_exact(4).zip(vc.chunks_exact(4)) {
        for l in 0..4 {
            let xs = &x[c[l].zx() * k..][..k];
            for (acc, xv) in lanes[l * k..][..k].iter_mut().zip(xs) {
                *acc += v[l] * xv;
            }
        }
    }
    for (j, a) in ct.iter().zip(vt) {
        for (acc, xv) in out.iter_mut().zip(&x[j.zx() * k..][..k]) {
            *acc += a * xv;
        }
    }
    for (column, tail) in out.iter_mut().enumerate() {
        let lane = |l: usize| lanes[l * k + column];
        *tail += (lane(0) + lane(1)) + (lane(2) + lane(3));
    }
}

/// Per-call scratch for `dot_block`.
struct Scratch {
    lanes: Vec<f64>,
    fresh: Vec<f64>,
}

impl<I: Index> SymmetricGaussSeidel<I> {
    /// Validates and copies the matrix.
    ///
    /// # Errors
    /// A CSR violation.
    pub fn new(
        n: usize,
        crow: &[I],
        col: &[I],
        values: &[f64],
        zero_pivot_tol: f64,
    ) -> Result<Self, NativeError> {
        csr::csr((n, n), crow, col, values)?;
        let mut lower = Vec::with_capacity(n);
        let mut upper = Vec::with_capacity(n);
        let mut diagonal = vec![0.0; n];
        for (row, d) in diagonal.iter_mut().enumerate() {
            let (start, end) = (crow[row].zx(), crow[row + 1].zx());
            // Columns ascend, so the diagonal, if stored, is the first column `>= row`.
            let split = start + col[start..end].partition_point(|c| c.zx() < row);
            let stored = split < end && col[split].zx() == row;
            if stored {
                *d = values[split];
            }
            lower.push((start, split));
            upper.push((split + usize::from(stored), end));
        }
        let frozen = diagonal.iter().map(|d| d.abs() <= zero_pivot_tol).collect();
        Ok(Self {
            col: col.to_vec(),
            values: values.to_vec(),
            lower,
            upper,
            diagonal,
            frozen,
        })
    }

    /// The number of rows.
    #[must_use]
    pub fn n(&self) -> usize {
        self.diagonal.len()
    }

    /// Whether any row is frozen as a zero pivot.
    #[must_use]
    pub fn has_zero_pivot(&self) -> bool {
        self.frozen.iter().any(|&f| f)
    }

    /// Applies `steps` symmetric iterations to the row-major `(n, k)` block `x`.
    ///
    /// `x` of `None` starts from zero, which skips the first `U x` product. Columns are
    /// independent; every row's entries are loaded once for all `k` of them.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` or `x` do not hold `n * k` entries or `active`
    /// does not hold `n`.
    pub fn smooth(
        &self,
        rhs: &[f64],
        x: Option<&[f64]>,
        k: usize,
        steps: usize,
        active: Option<&[bool]>,
    ) -> Result<Vec<f64>, NativeError> {
        let n = self.n();
        Self::check("rhs", rhs.len(), n * k)?;
        if let Some(mask) = active {
            Self::check("active", mask.len(), n)?;
        }
        let mut scratch = Scratch {
            lanes: vec![0.0; 4 * k],
            fresh: vec![0.0; k],
        };
        // Row `i` of `carried` holds the half-row products the next sweep reuses: `upper_i`
        // before a forward sweep, `lower_i` before a backward one (see `sweep`).
        let mut carried = vec![0.0; n * k];
        let mut x = match x {
            Some(start) => {
                Self::check("x", start.len(), n * k)?;
                for (row, out) in carried.chunks_exact_mut(k.max(1)).enumerate().take(n) {
                    self.part(self.upper[row], start, k, &mut scratch.lanes, out);
                }
                start.to_vec()
            }
            None => vec![0.0; n * k],
        };
        if k == 0 {
            return Ok(x);
        }
        for _ in 0..steps {
            self.sweep(
                Sweep::Forward,
                rhs,
                &mut x,
                &mut carried,
                k,
                &mut scratch,
                active,
            );
            self.sweep(
                Sweep::Backward,
                rhs,
                &mut x,
                &mut carried,
                k,
                &mut scratch,
                active,
            );
        }
        Ok(x)
    }

    fn check(what: &'static str, got: usize, expected: usize) -> Result<(), NativeError> {
        if got == expected {
            Ok(())
        } else {
            Err(NativeError::Length {
                what,
                expected,
                got,
            })
        }
    }

    fn part(
        &self,
        (start, end): (usize, usize),
        x: &[f64],
        k: usize,
        lanes: &mut [f64],
        out: &mut [f64],
    ) {
        dot_block(
            &self.col[start..end],
            &self.values[start..end],
            x,
            k,
            lanes,
            out,
        );
    }

    /// One sweep, computing only the half-row products whose columns it has updated.
    ///
    /// Forward row `i` reads `upper_i = Σ_{j>i} a_ij x_j` from `carried`: those rows last
    /// changed in the previous backward sweep, which computed exactly this sum after
    /// them. It computes `lower_i` over the rows it has just updated and leaves it in
    /// `carried`, where the backward sweep finds it unchanged: rows `j < i` are updated
    /// only after row `i` going backward. The backward sweep mirrors this, so each
    /// iteration touches every stored entry once and each value equals a fresh product.
    #[allow(clippy::too_many_arguments)]
    fn sweep(
        &self,
        direction: Sweep,
        rhs: &[f64],
        x: &mut [f64],
        carried: &mut [f64],
        k: usize,
        scratch: &mut Scratch,
        active: Option<&[bool]>,
    ) {
        let mut visit = |row: usize| {
            if active.is_some_and(|mask| !mask[row]) {
                return;
            }
            let fresh_range = match direction {
                Sweep::Forward => self.lower[row],
                Sweep::Backward => self.upper[row],
            };
            self.part(fresh_range, x, k, &mut scratch.lanes, &mut scratch.fresh);
            let block = row * k..(row + 1) * k;
            let rows = x[block.clone()]
                .iter_mut()
                .zip(&mut carried[block.clone()])
                .zip(&rhs[block])
                .zip(&scratch.fresh);
            for (((xi, first), b), &fresh) in rows {
                *xi = if self.frozen[row] {
                    b - *first
                } else {
                    ((b - *first) - fresh) / self.diagonal[row]
                };
                *first = fresh;
            }
        };
        match direction {
            Sweep::Forward => (0..self.n()).for_each(&mut visit),
            Sweep::Backward => (0..self.n()).rev().for_each(&mut visit),
        }
    }
}

/// Which way a sweep runs through the rows.
#[derive(Clone, Copy)]
enum Sweep {
    Forward,
    Backward,
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-14;

    // A = [[4, -1, 0], [-1, 4, -1], [0, -1, 4]].
    fn tridiagonal() -> SymmetricGaussSeidel<u32> {
        SymmetricGaussSeidel::new(
            3,
            &[0, 2, 5, 7],
            &[0, 1, 0, 1, 2, 1, 2],
            &[4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0],
            TOL,
        )
        .unwrap()
    }

    fn assert_close(got: &[f64], want: &[f64]) {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < 1e-14, "{i}: {g} != {w}");
        }
    }

    #[test]
    fn one_iteration_from_zero_matches_hand_sweep() {
        // Forward: x0 = 1/4, x1 = (1 + 1/4)/4 = 5/16, x2 = (1 + 5/16)/4 = 21/64.
        // Backward: x2 = (1 + 5/16)/4 = 21/64, x1 = (1 + 1/4 + 21/64)/4 = 101/256,
        // x0 = (1 + 101/256)/4 = 357/1024.
        let gs = tridiagonal();
        let x = gs.smooth(&[1.0; 3], None, 1, 1, None).unwrap();
        assert_close(&x, &[357.0 / 1024.0, 101.0 / 256.0, 21.0 / 64.0]);
    }

    #[test]
    fn inactive_rows_keep_their_value() {
        let gs = tridiagonal();
        let x = gs
            .smooth(
                &[1.0; 3],
                Some(&[7.0, 0.0, 0.0]),
                1,
                3,
                Some(&[false, true, true]),
            )
            .unwrap();
        assert!((x[0] - 7.0).abs() < f64::EPSILON);
        // Rows 1 and 2 converge on the system with x0 = 7 fixed.
        assert!((4.0 * x[1] - x[2] - 8.0).abs() < 1e-2);
    }

    #[test]
    fn zero_pivot_row_freezes_to_its_target() {
        // Row 1's diagonal is zero: forward x1 = b1 - upper = 1 - (-1)(0) = 1.
        let gs = SymmetricGaussSeidel::<u32>::new(
            3,
            &[0, 2, 5, 7],
            &[0, 1, 0, 1, 2, 1, 2],
            &[4.0, -1.0, -1.0, 0.0, -1.0, -1.0, 4.0],
            TOL,
        )
        .unwrap();
        assert!(gs.has_zero_pivot());
        let x = gs.smooth(&[1.0; 3], None, 1, 1, None).unwrap();
        // Forward: x0 = 1/4, x1 = 1, x2 = 2/4. Backward: x2 = 2/4,
        // x1 = b1 - lower = 1 + 1/4, x0 = (1 + 5/4)/4.
        assert_close(&x, &[9.0 / 16.0, 1.25, 0.5]);
    }

    #[test]
    fn missing_diagonal_is_a_zero_pivot() {
        let gs =
            SymmetricGaussSeidel::<u32>::new(2, &[0, 1, 2], &[1, 1], &[1.0, 2.0], TOL).unwrap();
        assert!(gs.has_zero_pivot());
    }

    fn scalar(gs: &SymmetricGaussSeidel<u32>, range: (usize, usize), x: &[f64]) -> f64 {
        let (mut lanes, mut out) = ([0.0; 4], [0.0]);
        gs.part(range, x, 1, &mut lanes, &mut out);
        out[0]
    }

    /// The textbook sweep: both half-row products computed fresh for every row.
    fn naive(
        gs: &SymmetricGaussSeidel<u32>,
        rhs: &[f64],
        x: &mut [f64],
        steps: usize,
        active: &[bool],
    ) {
        for _ in 0..steps {
            for backward in [false, true] {
                let rows: Vec<usize> = if backward {
                    (0..gs.n()).rev().collect()
                } else {
                    (0..gs.n()).collect()
                };
                for row in rows.into_iter().filter(|&r| active[r]) {
                    let lower = scalar(gs, gs.lower[row], x);
                    let upper = scalar(gs, gs.upper[row], x);
                    let (first, second) = if backward {
                        (lower, upper)
                    } else {
                        (upper, lower)
                    };
                    x[row] = if gs.frozen[row] {
                        rhs[row] - first
                    } else {
                        ((rhs[row] - first) - second) / gs.diagonal[row]
                    };
                }
            }
        }
    }

    #[test]
    fn carried_products_equal_fresh_products_bitwise() {
        // Nonsymmetric 5 x 5 with a zero pivot on row 2 and an inactive row 3.
        let crow = [0, 3, 6, 9, 12, 14];
        let col = [0, 1, 4, 0, 1, 2, 1, 2, 3, 0, 3, 4, 3, 4];
        let values = [
            5.1, -1.3, 0.7, -0.9, 4.3, -1.1, 0.6, 0.0, -2.2, 0.4, 3.9, -0.8, -1.7, 6.2,
        ];
        let gs = SymmetricGaussSeidel::<u32>::new(5, &crow, &col, &values, TOL).unwrap();
        let rhs = [1.0, -2.0, 0.5, 3.0, -1.5];
        let start = [0.3, -0.7, 1.1, 0.2, -0.4];
        let active = [true, true, true, false, true];
        let mut want = start;
        naive(&gs, &rhs, &mut want, 4, &active);
        let got = gs.smooth(&rhs, Some(&start), 1, 4, Some(&active)).unwrap();
        assert_eq!(got, want);
        let mut from_zero = [0.0; 5];
        naive(&gs, &rhs, &mut from_zero, 4, &[true; 5]);
        assert_eq!(gs.smooth(&rhs, None, 1, 4, None).unwrap(), from_zero);
    }

    #[test]
    fn block_columns_equal_single_column_sweeps_bitwise() {
        // 6 x 6 band with 5 entries in the middle rows: exercises the four lanes and the tail.
        let (n, k): (usize, usize) = (6, 3);
        let mut crow = vec![0_u32];
        let (mut col, mut values) = (vec![], vec![]);
        for row in 0_usize..n {
            for c in row.saturating_sub(2)..(row + 3).min(n) {
                col.push(u32::try_from(c).unwrap());
                values.push(if c == row {
                    6.0
                } else {
                    -0.3 - 0.1 * f64::from(col[col.len() - 1])
                });
            }
            crow.push(u32::try_from(col.len()).unwrap());
        }
        let gs = SymmetricGaussSeidel::<u32>::new(n, &crow, &col, &values, TOL).unwrap();
        let rhs: Vec<f64> = (0..n * k)
            .map(|i| f64::from(u32::try_from(i).unwrap()).sin())
            .collect();
        let start: Vec<f64> = (0..n * k)
            .map(|i| f64::from(u32::try_from(i).unwrap()).cos())
            .collect();
        let block = gs.smooth(&rhs, Some(&start), k, 3, None).unwrap();
        for column in 0..k {
            let pick = |a: &[f64]| (0..n).map(|r| a[r * k + column]).collect::<Vec<_>>();
            let single = gs
                .smooth(&pick(&rhs), Some(&pick(&start)), 1, 3, None)
                .unwrap();
            assert_eq!(pick(&block), single);
        }
    }

    #[test]
    fn rejects_mismatched_lengths() {
        assert_eq!(
            tridiagonal().smooth(&[1.0; 3], Some(&[0.0; 2]), 1, 1, None),
            Err(NativeError::Length {
                what: "x",
                expected: 3,
                got: 2
            })
        );
    }
}
