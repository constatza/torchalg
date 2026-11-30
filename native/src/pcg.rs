//! The preconditioned conjugate gradient loop, whole, in one call.
//!
//! A literal port of the torch loop (`torchalg.conjugate_gradient.PCGSolver` with the
//! Fletcher-Reeves two-term recurrence and the combined-tolerance stopping test on the
//! Euclidean norm): `w = M r`, `rw = (r, w)`, `d = w + (rw / rw_prev) d`, `q = A d`,
//! `alpha = rw / (d, q)`, `x + alpha d`, `r - alpha q`, then the test
//! `||r|| <= max(rtol ||b||, atol)` with both norms finite. Every elementwise expression
//! keeps the torch operand order, and the preconditioner applies are the very cores the
//! standalone preconditioners call, so the two loops differ only in the summation order
//! of the products, dots and norms.
//!
//! The torch loop recomputes an iteration whose `(r, w)` or `(d, q)` is not finite with
//! rescaled dots; this loop stops there with [`Status::NonFinite`] instead, and the caller
//! reruns the solve in torch.
#![forbid(unsafe_code)]

use crate::csr::{CsrRef, check};
use crate::error::NativeError;
use crate::multigrid::Hierarchy;
use crate::par::{ROW_MIN, dot, norm};
use crate::trsv::{Triangle, Triangular};
use faer::{Index, MatMut};
use rayon::prelude::*;

/// A prepared triangular substitution applied in place to one column.
pub trait Substitution: Sync {
    /// The triangle it solves.
    fn triangle(&self) -> Triangle;

    /// The number of rows.
    fn n(&self) -> usize;

    /// Overwrites `x` with the solution of `T y = x`.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `x` does not have one entry per row.
    fn substitute(&self, x: &mut [f64]) -> Result<(), NativeError>;
}

impl<I: Index> Substitution for Triangular<I>
where
    Triangular<I>: Sync,
{
    fn triangle(&self) -> Triangle {
        Triangular::triangle(self)
    }

    fn n(&self) -> usize {
        Triangular::n(self)
    }

    fn substitute(&self, x: &mut [f64]) -> Result<(), NativeError> {
        let n = x.len();
        self.solve_in_place(MatMut::from_column_major_slice_mut(x, n, 1))
    }
}

/// The preconditioners the loop applies itself.
pub enum Preconditioner<'a> {
    /// `w = r`.
    Identity,
    /// `w = inv_diag * r`, the sparse Jacobi apply.
    Jacobi(&'a [f64]),
    /// `w = U^{-1} (L^{-1} r)`: a forward then a backward substitution.
    Triangular {
        /// The lower-triangle substitution, applied first.
        forward: &'a dyn Substitution,
        /// The upper-triangle substitution, applied second.
        backward: &'a dyn Substitution,
    },
    /// `w = cycle(r)`: one multigrid cycle from the zero guess.
    Multigrid(&'a Hierarchy),
}

impl Preconditioner<'_> {
    fn check(&self, n: usize) -> Result<(), NativeError> {
        match self {
            Preconditioner::Identity => Ok(()),
            Preconditioner::Jacobi(inv_diag) => check("inv_diag", n, inv_diag.len()),
            Preconditioner::Triangular { forward, backward } => {
                for (what, s, expected) in [
                    ("forward", forward, Triangle::Lower),
                    ("backward", backward, Triangle::Upper),
                ] {
                    if s.triangle() != expected {
                        return Err(NativeError::WrongTriangle {
                            what,
                            expected,
                            got: s.triangle(),
                        });
                    }
                }
                check("forward rows", n, forward.n())?;
                check("backward rows", n, backward.n())
            }
            Preconditioner::Multigrid(hierarchy) => check("multigrid rows", n, hierarchy.n()),
        }
    }

    fn apply(&self, r: &[f64], w: &mut [f64]) -> Result<(), NativeError> {
        match self {
            Preconditioner::Identity => w.copy_from_slice(r),
            Preconditioner::Jacobi(inv_diag) => {
                w.par_iter_mut()
                    .zip(*inv_diag)
                    .zip(r)
                    .with_min_len(ROW_MIN)
                    .for_each(|((out, d), x)| *out = d * x);
            }
            Preconditioner::Triangular { forward, backward } => {
                w.copy_from_slice(r);
                forward.substitute(w)?;
                backward.substitute(w)?;
            }
            Preconditioner::Multigrid(hierarchy) => w.copy_from_slice(&hierarchy.apply(r)?),
        }
        Ok(())
    }
}

/// The combined tolerance `max(rtol ||b||, atol)` on the Euclidean residual norm, both
/// finite and non-negative.
#[derive(Clone, Copy, Debug)]
pub struct Tolerance {
    rtol: f64,
    atol: f64,
}

impl Tolerance {
    /// Validates both tolerances.
    ///
    /// # Errors
    /// [`NativeError::Tolerance`] for the first one that is negative or not finite.
    pub fn new(rtol: f64, atol: f64) -> Result<Self, NativeError> {
        for (what, value) in [("rtol", rtol), ("atol", atol)] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(NativeError::Tolerance { what, value });
            }
        }
        Ok(Self { rtol, atol })
    }
}

/// Why the loop stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The stopping test passed.
    Converged,
    /// `maxiter` iterations ran without passing it.
    MaxIterations,
    /// `(r, w)` or `(d, q)` was not finite; the vectors are those before that iteration.
    NonFinite,
}

/// The final iterate and vectors, the per-iteration telemetry and the outcome.
pub struct Run {
    /// Solution.
    pub x: Vec<f64>,
    /// Residual `b - A x` by recurrence.
    pub r: Vec<f64>,
    /// Last preconditioned residual.
    pub w: Vec<f64>,
    /// Last direction.
    pub d: Vec<f64>,
    /// Last `A d`.
    pub q: Vec<f64>,
    /// `||r||` at iteration 0 and after every iteration.
    pub residual_norms: Vec<f64>,
    /// `alpha * (r, w)` of every iteration.
    pub energy_decrements: Vec<f64>,
    /// The last `(r, w)`; `None` before any iteration.
    pub rw: Option<f64>,
    /// Iterations run.
    pub iterations: usize,
    /// Outcome.
    pub status: Status,
}

/// Runs PCG on `A x = b` from `x0` (zero when `None`) for at most `maxiter` iterations.
///
/// `rhs_norm` is `||b||` as the caller's stopping test measured it. Products, dots and
/// vector updates run on the current rayon pool ([`crate::par::install`]); the result is
/// bitwise the same on any pool size.
///
/// # Errors
/// [`NativeError::Length`] when `A` is not square or an operand does not have one entry
/// per row; a substitution's own errors.
#[allow(clippy::many_single_char_names)] // the algorithm's own names
pub fn pcg(
    a: CsrRef<'_>,
    b: &[f64],
    x0: Option<&[f64]>,
    m: &Preconditioner<'_>,
    rhs_norm: f64,
    tolerance: Tolerance,
    maxiter: usize,
) -> Result<Run, NativeError> {
    let n = a.n_rows();
    check("A columns", n, a.n_cols())?;
    check("b", n, b.len())?;
    m.check(n)?;
    let (mut x, mut r) = match x0 {
        None => (vec![0.0; n], b.to_vec()),
        Some(x0) => {
            check("x0", n, x0.len())?;
            (x0.to_vec(), a.residual(b, x0))
        }
    };
    let threshold = (tolerance.rtol * rhs_norm).max(tolerance.atol);
    let converged = |norm: f64| norm.is_finite() && rhs_norm.is_finite() && norm <= threshold;
    let mut residual_norm = norm(&r);
    let mut residual_norms = vec![residual_norm];
    let mut energy_decrements = Vec::new();
    let mut w = vec![0.0; n];
    m.apply(&r, &mut w)?;
    let mut d = w.clone();
    let mut q = vec![0.0; n];
    a.mul_into(&d, &mut q);
    let mut rw_prev: Option<f64> = None;
    let mut iterations = 0;
    let status = loop {
        if converged(residual_norm) {
            break Status::Converged;
        }
        if iterations >= maxiter {
            break Status::MaxIterations;
        }
        if iterations > 0 {
            m.apply(&r, &mut w)?;
        }
        let rw = dot(&r, &w);
        // Set by every finished iteration, so `Some` exactly when `iterations > 0`.
        if let Some(previous) = rw_prev {
            let beta = rw / previous;
            d.par_iter_mut()
                .zip(&w)
                .with_min_len(ROW_MIN)
                .for_each(|(di, wi)| *di = wi + beta * *di);
            a.mul_into(&d, &mut q);
        }
        let curvature = dot(&d, &q);
        if !(rw + curvature).is_finite() {
            break Status::NonFinite;
        }
        let alpha = rw / curvature;
        x.par_iter_mut()
            .zip(r.par_iter_mut())
            .zip(d.par_iter().zip(&q))
            .with_min_len(ROW_MIN)
            .for_each(|((xi, ri), (di, qi))| {
                *xi += alpha * di;
                *ri -= alpha * qi;
            });
        energy_decrements.push(alpha * rw);
        residual_norm = norm(&r);
        residual_norms.push(residual_norm);
        rw_prev = Some(rw);
        iterations += 1;
    };
    Ok(Run {
        x,
        r,
        w,
        d,
        q,
        residual_norms,
        energy_decrements,
        rw: rw_prev,
        iterations,
        status,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::{Csr, Order};

    /// 1-D Laplacian `tridiag(-1, 2, -1)` of size `n`.
    fn laplacian(n: usize) -> Csr {
        let (mut crow, mut col, mut values) = (vec![0_u32], Vec::new(), Vec::new());
        for row in 0..n {
            for (c, v) in [(row.wrapping_sub(1), -1.0), (row, 2.0), (row + 1, -1.0)] {
                if c < n {
                    col.push(u32::try_from(c).unwrap());
                    values.push(v);
                }
            }
            crow.push(u32::try_from(col.len()).unwrap());
        }
        Csr::new((n, n), &crow, &col, &values, Order::Any).unwrap()
    }

    const TOL: Tolerance = Tolerance {
        rtol: 1e-10,
        atol: 0.0,
    };

    #[test]
    fn tolerance_rejects_a_negative_rtol() {
        assert_eq!(
            Tolerance::new(-1e-8, 0.0).err(),
            Some(NativeError::Tolerance {
                what: "rtol",
                value: -1e-8
            })
        );
    }

    #[test]
    fn tolerance_rejects_a_non_finite_atol() {
        assert!(matches!(
            Tolerance::new(1e-8, f64::NAN),
            Err(NativeError::Tolerance { what: "atol", .. })
        ));
        assert!(Tolerance::new(1e-8, f64::INFINITY).is_err());
    }

    #[test]
    fn tolerance_accepts_zero() {
        assert!(Tolerance::new(0.0, 0.0).is_ok());
    }

    #[test]
    fn rw_is_none_before_any_iteration() {
        let run = solve(&Preconditioner::Identity, 0);
        assert_eq!((run.iterations, run.rw), (0, None));
        assert!(solve(&Preconditioner::Identity, 2).rw.is_some());
    }

    fn solve(m: &Preconditioner<'_>, maxiter: usize) -> Run {
        let a = laplacian(8);
        let b = vec![1.0; 8];
        pcg(a.as_ref(), &b, None, m, norm(&b), TOL, maxiter).unwrap()
    }

    #[test]
    fn cg_converges_in_at_most_n_steps() {
        let run = solve(&Preconditioner::Identity, 100);
        assert_eq!(run.status, Status::Converged);
        assert!(run.iterations <= 8);
        let a = laplacian(8);
        let residual = a.as_ref().residual(&[1.0; 8], &run.x);
        assert!(norm(&residual) <= 1e-9);
        assert_eq!(run.residual_norms.len(), run.iterations + 1);
        assert_eq!(run.energy_decrements.len(), run.iterations);
    }

    #[test]
    fn constant_diagonal_jacobi_takes_the_identity_iterations() {
        let inv_diag = [0.5; 8];
        let jacobi = solve(&Preconditioner::Jacobi(&inv_diag), 100);
        assert_eq!(
            jacobi.iterations,
            solve(&Preconditioner::Identity, 100).iterations
        );
    }

    #[test]
    fn runs_are_bitwise_equal_on_every_pool_size() {
        let n = 50_000;
        let a = laplacian(n);
        #[allow(clippy::cast_precision_loss)]
        let b: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 - 50.0).collect();
        let inv_diag = vec![0.5; n];
        let run = |threads: usize| {
            crate::par::install(crate::par::Threads::new(threads).unwrap(), || {
                pcg(
                    a.as_ref(),
                    &b,
                    None,
                    &Preconditioner::Jacobi(&inv_diag),
                    norm(&b),
                    TOL,
                    200,
                )
            })
            .unwrap()
        };
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let one = run(1);
        for threads in [2, 3, 7] {
            let many = run(threads);
            assert_eq!(bits(&one.x), bits(&many.x), "{threads} threads");
            assert_eq!(bits(&one.residual_norms), bits(&many.residual_norms));
        }
    }

    #[test]
    fn exact_multigrid_converges_in_one_iteration() {
        use crate::multigrid::{Coarse, Gamma, Inverse};
        let third = 1.0 / 3.0;
        let inverse = Inverse::new(2, &[2.0 * third, third, third, 2.0 * third]).unwrap();
        let exact = Hierarchy::new(vec![], Coarse::Inverse(inverse), Gamma::V, 1, 1).unwrap();
        let b = [1.0, -2.0];
        let run = pcg(
            laplacian(2).as_ref(),
            &b,
            None,
            &Preconditioner::Multigrid(&exact),
            norm(&b),
            TOL,
            10,
        )
        .unwrap();
        assert_eq!((run.status, run.iterations), (Status::Converged, 1));
        let short = pcg(
            laplacian(3).as_ref(),
            &[1.0; 3],
            None,
            &Preconditioner::Multigrid(&exact),
            1.0,
            TOL,
            10,
        );
        assert!(matches!(
            short,
            Err(NativeError::Length {
                what: "multigrid rows",
                ..
            })
        ));
    }

    #[test]
    fn maxiter_stops_the_loop() {
        let run = solve(&Preconditioner::Identity, 2);
        assert_eq!((run.status, run.iterations), (Status::MaxIterations, 2));
    }

    #[test]
    fn zero_rhs_converges_at_iteration_zero() {
        let a = laplacian(4);
        let run = pcg(
            a.as_ref(),
            &[0.0; 4],
            None,
            &Preconditioner::Identity,
            0.0,
            Tolerance::new(1e-8, 1e-12).unwrap(),
            10,
        )
        .unwrap();
        assert_eq!((run.status, run.iterations), (Status::Converged, 0));
    }

    /// A zero curvature gives an infinite step (unguarded, as in torch); the next `(r, w)`
    /// is then non-finite.
    #[test]
    fn singular_curvature_is_non_finite() {
        let zero = Csr::new((2, 2), &[0, 0, 0], &[], &[], Order::Any).unwrap();
        let run = pcg(
            zero.as_ref(),
            &[1.0, 1.0],
            None,
            &Preconditioner::Identity,
            2.0_f64.sqrt(),
            TOL,
            10,
        )
        .unwrap();
        assert_eq!((run.status, run.iterations), (Status::NonFinite, 1));
    }

    /// `diag(2, ..., 2)` of `n` rows as the given triangle.
    fn diagonal(triangle: Triangle, n: usize) -> Triangular<u32> {
        let crow: Vec<u32> = (0..=u32::try_from(n).unwrap()).collect();
        Triangular::new(triangle, n, &crow, &crow[..n], &vec![2.0; n]).unwrap()
    }

    fn triangular_pair(
        forward: &Triangular<u32>,
        backward: &Triangular<u32>,
    ) -> Result<Run, NativeError> {
        let m = Preconditioner::Triangular { forward, backward };
        pcg(laplacian(4).as_ref(), &[1.0; 4], None, &m, 2.0, TOL, 10)
    }

    #[test]
    fn triangular_pair_runs_lower_then_upper() {
        let run = triangular_pair(&diagonal(Triangle::Lower, 4), &diagonal(Triangle::Upper, 4));
        assert_eq!(run.unwrap().status, Status::Converged);
    }

    #[test]
    fn swapped_triangular_pair_is_rejected() {
        let swapped = triangular_pair(&diagonal(Triangle::Upper, 4), &diagonal(Triangle::Lower, 4));
        assert_eq!(
            swapped.err(),
            Some(NativeError::WrongTriangle {
                what: "forward",
                expected: Triangle::Lower,
                got: Triangle::Upper
            })
        );
    }

    #[test]
    fn triangular_pair_of_another_size_is_rejected() {
        let short = triangular_pair(&diagonal(Triangle::Lower, 4), &diagonal(Triangle::Upper, 3));
        assert_eq!(
            short.err(),
            Some(NativeError::Length {
                what: "backward rows",
                expected: 4,
                got: 3
            })
        );
    }

    #[test]
    fn short_operands_are_rejected() {
        let a = laplacian(4);
        let short = pcg(
            a.as_ref(),
            &[1.0; 3],
            None,
            &Preconditioner::Identity,
            1.0,
            TOL,
            10,
        );
        assert!(matches!(short, Err(NativeError::Length { what: "b", .. })));
        let inv_diag = [1.0; 2];
        let jacobi = pcg(
            a.as_ref(),
            &[1.0; 4],
            None,
            &Preconditioner::Jacobi(&inv_diag),
            2.0,
            TOL,
            10,
        );
        assert!(matches!(
            jacobi,
            Err(NativeError::Length {
                what: "inv_diag",
                ..
            })
        ));
    }
}
