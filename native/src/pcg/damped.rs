//! Damped block subspace iteration: `E <- E - M (A E)` on the `w` columns of a row-major
//! `(n, w)` block, with a thin QR between chunks of sweeps.
//!
//! It lives beside the PCG loop because it is that loop's block machinery with a different
//! recurrence: the product is the block CSR product `A E` of [`super::pcg_block`], and the
//! preconditioner apply is the very [`super::BlockStage`] a block solve builds (the pointwise
//! chunk apply for identity and Jacobi, the k-wide [`super::DirectApply`] for the rest). A
//! child module sees those private items, so none of them is widened to `pub(crate)`.
//!
//! The QR schedule is the torch generator's: after every `qr_every` sweeps (the last chunk
//! may be shorter) and once at the end, so the sweeps in between run on an unorthonormalised
//! block exactly as the torch loop does. The QR is faer's blocked Householder QR; only its
//! thin `Q` is kept, so the columns match LAPACK's up to sign.
//!
//! Caveat: if `E` becomes rank-deficient (for example `M ~ A^-1`, which annihilates the
//! damped columns), Householder QR returns an arbitrary orthonormal completion of the lost
//! directions, and faer and LAPACK need not choose the same one. The two paths can then
//! differ, and no later SVD floor can see it because the blocks are orthonormal either way.
//!
//! # References
//!
//! - Saad, Y. (2011). *Numerical Methods for Large Eigenvalue Problems* (2nd ed.). SIAM.
//!   §5.2 (subspace iteration).
#![forbid(unsafe_code)]

use super::Preconditioner;
use crate::csr::{CsrRef, check};
use crate::error::NativeError;
use crate::par::{DOT_CHUNK, block_row_min};
use faer::mat::MatRef;
use rayon::prelude::*;

/// The least width, sweep count and QR period.
const MINIMUM_COUNT: usize = 1;

fn at_least_one(what: &'static str, got: usize) -> Result<(), NativeError> {
    if got < MINIMUM_COUNT {
        return Err(NativeError::BelowMinimum {
            what,
            minimum: MINIMUM_COUNT,
            got,
        });
    }
    Ok(())
}

/// `y = A e`, chunk by chunk over rows.
fn product(a: CsrRef<'_>, e: &[f64], y: &mut [f64], w: usize) {
    y.par_chunks_mut(DOT_CHUNK * w)
        .enumerate()
        .for_each(|(c, y)| a.mul_rows_block_into(c * DOT_CHUNK, e, w, y));
}

/// `e -= m_y`.
fn subtract(e: &mut [f64], m_y: &[f64], w: usize) {
    e.par_chunks_mut(w)
        .zip(m_y.par_chunks(w))
        .with_min_len(block_row_min(w))
        .for_each(|(e, m)| {
            for (e, m) in e.iter_mut().zip(m) {
                *e -= m;
            }
        });
}

/// Replaces the `(n, w)` row-major `e` by the thin `Q` of its QR.
fn orthonormalise(e: &mut [f64], n: usize, w: usize) {
    let q = MatRef::from_row_major_slice(e, n, w).qr().compute_thin_Q();
    for (i, row) in e.chunks_exact_mut(w).enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            *entry = q[(i, j)];
        }
    }
}

/// `sweeps` damped sweeps `E <- E - M (A E)` on the row-major `(n, w)` block `start`, a thin
/// QR after every `qr_every` sweeps and once at the end. Returns the orthonormal `(n, w)`
/// block.
///
/// The product, preconditioner apply and the damping update run on the shared pool; the
/// three blocks they use and the preconditioner workspace are allocated once, so a sweep
/// allocates nothing. Only each QR allocates, inside faer.
///
/// # Errors
/// [`NativeError::BelowMinimum`] when `w`, `sweeps` or `qr_every` is zero;
/// [`NativeError::AboveMaximum`] when `w > n` (a thin QR would have fewer than `w` columns);
/// [`NativeError::Length`] when `A` is not square, `start` does not have `n * w` entries or a
/// preconditioner operand does not match `n`; a substitution's or cycle's own errors.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.damped_block`.
#[allow(clippy::many_single_char_names)] // the algorithm's own names
pub fn damped_block(
    a: CsrRef<'_>,
    start: &[f64],
    w: usize,
    m: &Preconditioner<'_>,
    sweeps: usize,
    qr_every: usize,
) -> Result<Vec<f64>, NativeError> {
    at_least_one("width", w)?;
    at_least_one("sweeps", sweeps)?;
    at_least_one("qr_every", qr_every)?;
    let n = a.n_rows();
    check("A columns", n, a.n_cols())?;
    check("start", n.saturating_mul(w), start.len())?;
    if w > n {
        return Err(NativeError::AboveMaximum {
            what: "width",
            maximum: n,
            got: w,
        });
    }
    m.check(n)?;
    let mut e = start.to_vec();
    let mut y = vec![0.0; n * w];
    let mut m_y = vec![0.0; n * w];
    let mut stage = m.block_stage(n, w);
    let mut done = 0;
    while done < sweeps {
        let chunk = qr_every.min(sweeps - done);
        for _ in 0..chunk {
            product(a, &e, &mut y, w);
            stage.precondition(&y, &mut m_y, w)?;
            subtract(&mut e, &m_y, w);
        }
        done += chunk;
        orthonormalise(&mut e, n, w);
    }
    Ok(e)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_precision_loss, clippy::many_single_char_names)] // the algorithm's own names

    use super::*;
    use crate::multigrid::Gamma;
    use crate::multigrid::testing::{Dense, three_level};
    use crate::testing::laplacian;

    /// Columns of a deterministic non-degenerate `(n, w)` block, row-major.
    fn start(n: usize, w: usize) -> Vec<f64> {
        (0..n * w)
            .map(|i| (((i * 7919 + 13) % 211) as f64 - 105.0) / 37.0)
            .collect()
    }

    /// Dense `tridiag(-1, 2, -1)` product of one column.
    fn dense_apply(x: &[f64]) -> Vec<f64> {
        let n = x.len();
        (0..n)
            .map(|i| {
                let left = if i > 0 { x[i - 1] } else { 0.0 };
                let right = if i + 1 < n { x[i + 1] } else { 0.0 };
                2.0 * x[i] - left - right
            })
            .collect()
    }

    /// The columns of a row-major block.
    fn columns(block: &[f64], w: usize) -> Vec<Vec<f64>> {
        (0..w)
            .map(|j| block.iter().skip(j).step_by(w).copied().collect())
            .collect()
    }

    /// `Q Q^T` of orthonormal columns, row-major `(n, n)`.
    fn projector(block: &[f64], w: usize) -> Vec<f64> {
        let q = columns(block, w);
        let n = q[0].len();
        let mut p = vec![0.0; n * n];
        for col in &q {
            for i in 0..n {
                for j in 0..n {
                    p[i * n + j] += col[i] * col[j];
                }
            }
        }
        p
    }

    /// The straightforward oracle: columnwise sweeps through `apply_m`, one modified
    /// Gram-Schmidt at the end (the QR period only changes rounding).
    fn reference(
        n: usize,
        w: usize,
        sweeps: usize,
        apply_m: impl Fn(&[f64]) -> Vec<f64>,
    ) -> Vec<f64> {
        let mut cols = columns(&start(n, w), w);
        for col in &mut cols {
            for _ in 0..sweeps {
                let step = apply_m(&dense_apply(col));
                for (c, s) in col.iter_mut().zip(step) {
                    *c -= s;
                }
            }
        }
        for j in 0..w {
            for i in 0..j {
                let dot: f64 = cols[i].iter().zip(&cols[j]).map(|(a, b)| a * b).sum();
                let prior = cols[i].clone();
                for (c, p) in cols[j].iter_mut().zip(prior) {
                    *c -= dot * p;
                }
            }
            let norm = cols[j].iter().map(|c| c * c).sum::<f64>().sqrt();
            cols[j].iter_mut().for_each(|c| *c /= norm);
        }
        let mut block = vec![0.0; n * w];
        for (j, col) in cols.iter().enumerate() {
            for (i, v) in col.iter().enumerate() {
                block[i * w + j] = *v;
            }
        }
        block
    }

    fn assert_projectors_close(got: &[f64], want: &[f64], w: usize) {
        let (got, want) = (projector(got, w), projector(want, w));
        for (g, r) in got.iter().zip(&want) {
            assert!((g - r).abs() < 1e-10, "{g} vs {r}");
        }
    }

    /// The columns of `want` lie in the span of the orthonormal columns of `got`, to `tol`.
    /// It never forms the `(n, n)` projector, which would not fit at many-chunk sizes.
    fn assert_spans_close(got: &[f64], want: &[f64], w: usize, tol: f64) {
        let (got, want) = (columns(got, w), columns(want, w));
        for q in &want {
            let mut residual = q.clone();
            for g in &got {
                let dot: f64 = g.iter().zip(q).map(|(a, b)| a * b).sum();
                for (r, g) in residual.iter_mut().zip(g) {
                    *r -= dot * g;
                }
            }
            let norm = residual.iter().map(|r| r * r).sum::<f64>().sqrt();
            assert!(norm < tol, "residual {norm}");
        }
    }

    #[test]
    fn identity_matches_the_reference_subspace() {
        let (n, w) = (24, 3);
        let a = laplacian(n);
        // `E - A E` with M = I shrinks the high modes; a gentle damping count keeps the
        // block well conditioned for the Gram-Schmidt oracle.
        let got =
            damped_block(a.as_ref(), &start(n, w), w, &Preconditioner::Identity, 3, 2).unwrap();
        assert_projectors_close(&got, &reference(n, w, 3, <[f64]>::to_vec), w);
    }

    #[test]
    fn jacobi_matches_the_reference_subspace() {
        let (n, w) = (24, 4);
        let inv_diag = vec![0.5; n];
        let a = laplacian(n);
        let m = Preconditioner::Jacobi(&inv_diag);
        let got = damped_block(a.as_ref(), &start(n, w), w, &m, 5, 5).unwrap();
        let oracle = reference(n, w, 5, |y| y.iter().map(|v| 0.5 * v).collect());
        assert_projectors_close(&got, &oracle, w);
    }

    /// More than three `DOT_CHUNK` row chunks, so a wrong chunk row offset shows.
    const MULTI_CHUNK_N: usize = 3 * DOT_CHUNK + 5;

    #[test]
    fn identity_matches_the_reference_over_many_chunks() {
        let (n, w) = (MULTI_CHUNK_N, 3);
        let a = laplacian(n);
        let got =
            damped_block(a.as_ref(), &start(n, w), w, &Preconditioner::Identity, 2, 1).unwrap();
        assert_spans_close(&got, &reference(n, w, 2, <[f64]>::to_vec), w, 1e-8);
    }

    #[test]
    fn jacobi_matches_the_reference_over_many_chunks() {
        let (n, w) = (MULTI_CHUNK_N, 3);
        // A row-dependent diagonal: a wrong chunk row offset reads the wrong entries.
        let inv_diag: Vec<f64> = (0..n)
            .map(|i| 0.25 + 0.25 * ((i % 7) as f64) / 7.0)
            .collect();
        let a = laplacian(n);
        let m = Preconditioner::Jacobi(&inv_diag);
        let got = damped_block(a.as_ref(), &start(n, w), w, &m, 2, 2).unwrap();
        let oracle = reference(n, w, 2, |y| {
            y.iter().zip(&inv_diag).map(|(v, d)| d * v).collect()
        });
        assert_spans_close(&got, &oracle, w, 1e-8);
    }

    #[test]
    fn multigrid_matches_the_columnwise_cycle() {
        let (n, w) = (64, 3);
        let hierarchy = three_level(n, Gamma::V, Dense::Lu);
        let a = laplacian(n);
        let m = Preconditioner::Multigrid(&hierarchy);
        let got = damped_block(a.as_ref(), &start(n, w), w, &m, 4, 2).unwrap();
        let oracle = reference(n, w, 4, |y| hierarchy.apply(y).unwrap());
        assert_projectors_close(&got, &oracle, w);
    }

    #[test]
    fn qr_period_changes_only_rounding() {
        let (n, w) = (32, 3);
        let a = laplacian(n);
        let inv_diag = vec![0.4; n];
        let m = Preconditioner::Jacobi(&inv_diag);
        let every = damped_block(a.as_ref(), &start(n, w), w, &m, 6, 1).unwrap();
        let once = damped_block(a.as_ref(), &start(n, w), w, &m, 6, 6).unwrap();
        let beyond = damped_block(a.as_ref(), &start(n, w), w, &m, 6, 100).unwrap();
        assert_projectors_close(&every, &once, w);
        assert_projectors_close(&beyond, &once, w);
    }

    #[test]
    fn the_result_is_orthonormal() {
        let (n, w) = (30, 5);
        let a = laplacian(n);
        let got =
            damped_block(a.as_ref(), &start(n, w), w, &Preconditioner::Identity, 2, 1).unwrap();
        let cols = columns(&got, w);
        for (i, ci) in cols.iter().enumerate() {
            for (j, cj) in cols.iter().enumerate() {
                let dot: f64 = ci.iter().zip(cj).map(|(a, b)| a * b).sum();
                assert!((dot - f64::from(u8::from(i == j))).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn counts_and_shapes_are_checked() {
        let (n, w) = (8, 2);
        let a = laplacian(n);
        let id = Preconditioner::Identity;
        let s = start(n, w);
        let run = |s: &[f64], w, sweeps, every| damped_block(a.as_ref(), s, w, &id, sweeps, every);
        assert!(matches!(
            run(&s, 0, 1, 1),
            Err(NativeError::BelowMinimum { what: "width", .. })
        ));
        assert!(matches!(
            run(&s, w, 0, 1),
            Err(NativeError::BelowMinimum { what: "sweeps", .. })
        ));
        assert!(matches!(
            run(&s, w, 1, 0),
            Err(NativeError::BelowMinimum {
                what: "qr_every",
                ..
            })
        ));
        assert!(matches!(
            run(&s[1..], w, 1, 1),
            Err(NativeError::Length { what: "start", .. })
        ));
        let wide = start(n, n + 1);
        assert!(matches!(
            run(&wide, n + 1, 1, 1),
            Err(NativeError::AboveMaximum { what: "width", .. })
        ));
        let short = vec![1.0; n - 1];
        let jacobi = Preconditioner::Jacobi(&short);
        assert!(matches!(
            damped_block(a.as_ref(), &s, w, &jacobi, 1, 1),
            Err(NativeError::Length {
                what: "inv_diag",
                ..
            })
        ));
    }
}
