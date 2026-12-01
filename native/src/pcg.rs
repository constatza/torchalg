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
//! An iteration runs in three or four parallel passes instead of six. Each pass works on
//! the [`DOT_CHUNK`]-entry chunks every reduction already splits on, and finishes a chunk
//! with that chunk's dot partial: the product `q = A d` with its `(d, q)` partial, and the
//! update of `x` and `r` with its `(r, r)` partial. A Jacobi or identity preconditioner
//! runs one iteration ahead inside the update pass, writing the next `w` and its `(r, w)`
//! partial; a triangular or multigrid apply cannot be split by rows, so it keeps its own
//! `(r, w)` pass. The direction update `d = w + beta d` stays its own pass: `beta` needs
//! the whole `(r, w)` and the product reads `d` across chunks. Partials are summed in
//! chunk order and every entry keeps its expression, so the result is bitwise the one of
//! six separate passes, on any pool size. Scratch, the multigrid workspace included, is
//! allocated once per solve.
//!
//! The torch loop recomputes an iteration whose `(r, w)` or `(d, q)` is not finite with
//! rescaled dots; this loop stops there with [`Status::NonFinite`] instead, and the caller
//! reruns the solve in torch.
#![forbid(unsafe_code)]

use crate::csr::{CsrRef, check};
use crate::error::NativeError;
use crate::multigrid::{Hierarchy, Workspace};
use crate::par::{DOT_CHUNK, ROW_MIN, Slots, chunks, dense_dot, dot_with, pass, sum};
use crate::trsv::{Triangle, Triangular};
use faer::Index;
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
        self.solve_column(x)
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

impl<'a> Preconditioner<'a> {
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

    /// The preconditioner prepared for one solve of `n` rows, its buffers allocated once.
    fn stage(&self, n: usize) -> Stage<'a> {
        let ahead = |m| Stage::Ahead {
            m,
            w_next: vec![0.0; n],
            rw: vec![0.0; chunks(n)],
        };
        match *self {
            Preconditioner::Identity => ahead(Pointwise::Identity),
            Preconditioner::Jacobi(inv_diag) => ahead(Pointwise::Jacobi(inv_diag)),
            Preconditioner::Triangular { forward, backward } => {
                Stage::Triangular { forward, backward }
            }
            Preconditioner::Multigrid(hierarchy) => Stage::Multigrid {
                hierarchy,
                work: hierarchy.workspace(),
            },
        }
    }
}

/// A preconditioner applied entry by entry, so the update pass can apply it per chunk.
#[derive(Clone, Copy)]
enum Pointwise<'a> {
    Identity,
    Jacobi(&'a [f64]),
}

impl Pointwise<'_> {
    /// `w = M r` over the whole vector.
    fn apply_all(self, r: &[f64], w: &mut [f64]) {
        match self {
            Pointwise::Identity => w.copy_from_slice(r),
            Pointwise::Jacobi(inv_diag) => {
                w.par_iter_mut()
                    .zip(inv_diag)
                    .zip(r)
                    .with_min_len(ROW_MIN)
                    .for_each(|((out, d), x)| *out = d * x);
            }
        }
    }

    /// `w = M r` on the chunk starting at row `first`, returning its `(r, w)` partial;
    /// `rr` is the chunk's `(r, r)` partial.
    fn chunk(self, first: usize, r: &[f64], w: &mut [f64], rr: f64) -> f64 {
        match self {
            Pointwise::Identity => {
                w.copy_from_slice(r);
                // `w` is `r` bit for bit, so `(r, w)` is the very sum `(r, r)` was.
                rr
            }
            Pointwise::Jacobi(inv_diag) => {
                let inv_diag = &inv_diag[first..first + w.len()];
                for ((out, d), x) in w.iter_mut().zip(inv_diag).zip(r) {
                    *out = d * x;
                }
                dense_dot(r, w)
            }
        }
    }
}

/// A preconditioner during one solve, with the buffers its apply reuses.
enum Stage<'a> {
    /// Applied by the update pass one iteration ahead: `w_next` and its `(r, w)` chunk
    /// partials `rw` wait there for the next iteration.
    Ahead {
        m: Pointwise<'a>,
        w_next: Vec<f64>,
        rw: Vec<f64>,
    },
    /// Two substitutions at the start of each iteration.
    Triangular {
        forward: &'a dyn Substitution,
        backward: &'a dyn Substitution,
    },
    /// One cycle at the start of each iteration, through one workspace.
    Multigrid {
        hierarchy: &'a Hierarchy,
        work: Workspace,
    },
}

impl Stage<'_> {
    /// `w = M r` and `(r, w)`, computed now: before the loop, and every iteration for a
    /// stage that does not run ahead.
    fn apply(
        &mut self,
        r: &[f64],
        w: &mut [f64],
        partials: &mut [f64],
    ) -> Result<f64, NativeError> {
        match self {
            Stage::Ahead { m, .. } => m.apply_all(r, w),
            Stage::Triangular { forward, backward } => {
                w.copy_from_slice(r);
                forward.substitute(w)?;
                backward.substitute(w)?;
            }
            Stage::Multigrid { hierarchy, work } => hierarchy.apply_into(work, r, w)?,
        }
        Ok(dot_with(r, w, partials))
    }

    /// `w = M r` and `(r, w)` at the start of an iteration: an ahead stage swaps in what
    /// the last update pass wrote.
    fn next(
        &mut self,
        r: &[f64],
        w: &mut Vec<f64>,
        partials: &mut [f64],
    ) -> Result<f64, NativeError> {
        match self {
            Stage::Ahead { w_next, rw, .. } => {
                std::mem::swap(w, w_next);
                Ok(sum(rw))
            }
            Stage::Triangular { .. } | Stage::Multigrid { .. } => self.apply(r, w, partials),
        }
    }
}

/// `q = A d` chunk by chunk, each chunk's `(d, q)` partial taken as soon as its rows are
/// done; returns `(d, q)`.
fn product(a: CsrRef<'_>, d: &[f64], q: &mut [f64], partials: &mut [f64]) -> f64 {
    pass((q, d), partials, |k, (q, d_chunk)| {
        a.mul_rows_into(k * DOT_CHUNK, d, q);
        dense_dot(d_chunk, q)
    })
}

/// `x += alpha d` and `r -= alpha q` chunk by chunk, each chunk's `(r, r)` partial into
/// `rr`; returns `(r, r)`. An ahead stage also writes the next `w = M r` and its `(r, w)`
/// partials.
fn update(
    stage: &mut Stage<'_>,
    alpha: f64,
    xr: (&mut [f64], &mut [f64]),
    dq: (&[f64], &[f64]),
    rr: &mut [f64],
) -> f64 {
    match stage {
        Stage::Ahead { m, w_next, rw } => update_ahead(*m, (w_next, rw), alpha, xr, dq, rr),
        Stage::Triangular { .. } | Stage::Multigrid { .. } => update_plain(alpha, xr, dq, rr),
    }
}

/// [`update`] for a stage that applies later.
fn update_plain(
    alpha: f64,
    xr: (&mut [f64], &mut [f64]),
    dq: (&[f64], &[f64]),
    rr: &mut [f64],
) -> f64 {
    pass((xr, dq), rr, |_, ((x, r), (d, q))| {
        step(alpha, (x, r), (d, q))
    })
}

/// [`update`] for an ahead stage: each chunk's next `w` and `(r, w)` partial follow its
/// step.
fn update_ahead(
    m: Pointwise<'_>,
    (w_next, rw): (&mut [f64], &mut [f64]),
    alpha: f64,
    xr: (&mut [f64], &mut [f64]),
    dq: (&[f64], &[f64]),
    rr: &mut [f64],
) -> f64 {
    let operands = ((xr, dq), (w_next, Slots(rw)));
    pass(operands, rr, |k, (((x, r), (d, q)), (w, rw))| {
        let rr = step(alpha, (x, r), (d, q));
        *rw = m.chunk(k * DOT_CHUNK, r, w, rr);
        rr
    })
}

/// `x += alpha d` and `r -= alpha q` on one chunk; returns its `(r, r)` partial.
#[allow(clippy::many_single_char_names)] // the algorithm's own names
fn step(alpha: f64, (x, r): (&mut [f64], &mut [f64]), (d, q): (&[f64], &[f64])) -> f64 {
    x.par_iter_mut()
        .zip(r.par_iter_mut())
        .zip(d.par_iter().zip(q))
        .with_min_len(ROW_MIN)
        .for_each(|((xi, ri), (di, qi))| {
            *xi += alpha * di;
            *ri -= alpha * qi;
        });
    dense_dot(r, r)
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

    /// The stopping test of a solve whose right-hand side has norm `rhs_norm`, as the
    /// caller's stopping test measured it.
    #[must_use]
    pub fn stop(self, rhs_norm: f64) -> Stop {
        if rhs_norm.is_finite() {
            Stop::Below((self.rtol * rhs_norm).max(self.atol))
        } else {
            Stop::Never
        }
    }
}

/// The stopping test on the residual norm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stop {
    /// Met by a finite norm at most this threshold, `max(rtol ||b||, atol)`.
    Below(f64),
    /// `||b||` is not finite, so no norm meets the test.
    Never,
}

impl Stop {
    /// Whether the residual norm `norm` meets the test.
    #[must_use]
    pub fn met(self, norm: f64) -> bool {
        match self {
            Stop::Below(threshold) => norm.is_finite() && norm <= threshold,
            Stop::Never => false,
        }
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
    /// `||x_exact - x||_A` at iteration 0 and after every iteration; empty without
    /// `x_exact`.
    pub error_norms: Vec<f64>,
    /// The last `(r, w)`; `None` before any iteration.
    pub rw: Option<f64>,
    /// Iterations run.
    pub iterations: usize,
    /// Outcome.
    pub status: Status,
}

/// Runs PCG on `A x = b` from `x0` (zero when `None`) until `stop` is met, for at most
/// `maxiter` iterations.
///
/// Given `x_exact`, the run also records [`energy_error`] after every residual norm.
/// Products, dots and vector updates run on the current rayon pool
/// ([`crate::par::install`]); the result is bitwise the same on any pool size.
///
/// # Errors
/// [`NativeError::Length`] when `A` is not square or an operand (`b`, `x0`, `x_exact`,
/// the Jacobi diagonal, a substitution or the multigrid hierarchy) does not have one entry
/// or row per row of `A`; [`NativeError::WrongTriangle`] when the triangular pair is not
/// a lower then an upper substitution; a substitution's or multigrid cycle's own errors.
#[allow(clippy::many_single_char_names)] // the algorithm's own names
pub fn pcg(
    a: CsrRef<'_>,
    b: &[f64],
    x0: Option<&[f64]>,
    m: &Preconditioner<'_>,
    stop: Stop,
    maxiter: usize,
    x_exact: Option<&[f64]>,
) -> Result<Run, NativeError> {
    let n = a.n_rows();
    check("A columns", n, a.n_cols())?;
    check("b", n, b.len())?;
    if let Some(x_exact) = x_exact {
        check("x_exact", n, x_exact.len())?;
    }
    m.check(n)?;
    let (mut x, mut r) = match x0 {
        None => (vec![0.0; n], b.to_vec()),
        Some(x0) => {
            check("x0", n, x0.len())?;
            (x0.to_vec(), a.residual(b, x0))
        }
    };
    // One partial per chunk, reused by every reduction but the ahead stage's `(r, w)`.
    let mut partials = vec![0.0; chunks(n)];
    let mut residual_norm = dot_with(&r, &r, &mut partials).sqrt();
    let mut residual_norms = vec![residual_norm];
    let mut energy_decrements = Vec::new();
    // `x_exact - x`, allocated once when the run tracks the error.
    let mut difference = vec![0.0; if x_exact.is_some() { n } else { 0 }];
    let mut error_norms = Vec::new();
    let mut track_error = |x: &[f64], r: &[f64], partials: &mut [f64]| {
        if let Some(x_exact) = x_exact {
            error_norms.push(energy_error(x_exact, x, r, &mut difference, partials));
        }
    };
    track_error(&x, &r, &mut partials);
    let mut stage = m.stage(n);
    let mut w = vec![0.0; n];
    // `(r, w)` and `(d, q)` of the next iteration, computed as soon as their vectors are.
    let mut rw = stage.apply(&r, &mut w, &mut partials)?;
    let mut d = w.clone();
    let mut q = vec![0.0; n];
    let mut curvature = product(a, &d, &mut q, &mut partials);
    let mut rw_prev: Option<f64> = None;
    let mut iterations = 0;
    let status = loop {
        if stop.met(residual_norm) {
            break Status::Converged;
        }
        if iterations >= maxiter {
            break Status::MaxIterations;
        }
        // Set by every finished iteration, so `Some` exactly when `iterations > 0`.
        if let Some(previous) = rw_prev {
            rw = stage.next(&r, &mut w, &mut partials)?;
            let beta = rw / previous;
            d.par_iter_mut()
                .zip(&w)
                .with_min_len(ROW_MIN)
                .for_each(|(di, wi)| *di = wi + beta * *di);
            curvature = product(a, &d, &mut q, &mut partials);
        }
        if !(rw + curvature).is_finite() {
            break Status::NonFinite;
        }
        let alpha = rw / curvature;
        residual_norm = update(&mut stage, alpha, (&mut x, &mut r), (&d, &q), &mut partials).sqrt();
        energy_decrements.push(alpha * rw);
        residual_norms.push(residual_norm);
        track_error(&x, &r, &mut partials);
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
        error_norms,
        rw: rw_prev,
        iterations,
        status,
    })
}

/// `||x_exact - x||_A` as the torch history measures it, without a product:
/// `sqrt(max((x_exact - x, r), 0))`, exact for SPD `A` with `r = b - A x`. The difference
/// is written to `difference` first, as torch forms it, and the dot goes through
/// `partials`. A NaN quadratic stays NaN, as under torch's `clamp_min`.
// Inlined into `pcg`, it slowed the loop without `x_exact` by up to 12 % (box3d
// n = 27 000, Jacobi, two-build A/B), though it never runs there.
#[inline(never)]
fn energy_error(
    x_exact: &[f64],
    x: &[f64],
    r: &[f64],
    difference: &mut [f64],
    partials: &mut [f64],
) -> f64 {
    difference
        .par_iter_mut()
        .zip(x_exact)
        .zip(x)
        .with_min_len(ROW_MIN)
        .for_each(|((out, e), xi)| *out = e - xi);
    let quadratic = dot_with(difference, r, partials);
    (if quadratic < 0.0 { 0.0 } else { quadratic }).sqrt()
}

#[cfg(test)]
#[path = "pcg_reference.rs"]
mod reference;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::{Csr, Order};
    use crate::multigrid::testing::{Dense, three_level};
    use crate::multigrid::{Coarse, Gamma, Inverse};
    use crate::par::{Threads, dot, install, norm};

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

    /// [`pcg`] from zero to [`TOL`] relative to `||b||`, without `x_exact`.
    fn solve_with(
        a: &Csr,
        b: &[f64],
        m: &Preconditioner<'_>,
        maxiter: usize,
    ) -> Result<Run, NativeError> {
        pcg(a.as_ref(), b, None, m, TOL.stop(norm(b)), maxiter, None)
    }

    /// `m` on `laplacian(8)` with `b = 1`.
    fn solve(m: &Preconditioner<'_>, maxiter: usize) -> Run {
        solve_with(&laplacian(8), &[1.0; 8], m, maxiter).unwrap()
    }

    fn on_threads<T: Send>(
        threads: usize,
        op: impl FnOnce() -> Result<T, NativeError> + Send,
    ) -> T {
        install(Threads::new(threads).unwrap(), op).unwrap()
    }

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
    fn stop_is_the_combined_tolerance_on_a_finite_norm() {
        let stop = Tolerance::new(1e-2, 0.5).unwrap().stop(100.0);
        assert_eq!(stop, Stop::Below(1.0));
        assert!(stop.met(1.0));
        assert!(!stop.met(1.0 + f64::EPSILON));
        assert!(!stop.met(f64::NAN));
        assert_eq!(
            Tolerance::new(1e-2, 0.5).unwrap().stop(1.0),
            Stop::Below(0.5)
        );
    }

    #[test]
    fn stop_is_never_met_for_a_non_finite_rhs_norm() {
        for rhs_norm in [f64::INFINITY, f64::NAN] {
            let stop = TOL.stop(rhs_norm);
            assert_eq!(stop, Stop::Never);
            assert!(!stop.met(0.0));
        }
    }

    #[test]
    fn rw_is_none_before_any_iteration() {
        let run = solve(&Preconditioner::Identity, 0);
        assert_eq!((run.iterations, run.rw), (0, None));
        assert!(solve(&Preconditioner::Identity, 2).rw.is_some());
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
        let m = Preconditioner::Jacobi(&inv_diag);
        let run = |threads| on_threads(threads, || solve_with(&a, &b, &m, 200));
        let one = run(1);
        for threads in [2, 3, 7] {
            let many = run(threads);
            assert_eq!(bits(&one.x), bits(&many.x), "{threads} threads");
            assert_eq!(bits(&one.residual_norms), bits(&many.residual_norms));
        }
    }

    /// `x_exact` of `laplacian(n)` and Jacobi runs of `b = A x_exact`, tracking `x_exact`
    /// when `track` is set.
    fn tracked(n: usize, maxiter: usize, track: bool) -> (Run, Vec<f64>) {
        let a = laplacian(n);
        #[allow(clippy::cast_precision_loss)]
        let x_exact: Vec<f64> = (0..n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
        let b = a.as_ref().mul(&x_exact);
        let inv_diag = vec![0.5; n];
        let m = Preconditioner::Jacobi(&inv_diag);
        let probe = track.then_some(x_exact.as_slice());
        let run = pcg(a.as_ref(), &b, None, &m, TOL.stop(norm(&b)), maxiter, probe).unwrap();
        (run, x_exact)
    }

    /// `sqrt(max((x_exact - x, r), 0))` through [`dot`], as the torch history forms it,
    /// with the clamp of [`energy_error`], so a NaN quadratic stays NaN.
    fn error_of(x_exact: &[f64], run: &Run) -> f64 {
        let difference: Vec<f64> = x_exact.iter().zip(&run.x).map(|(e, x)| e - x).collect();
        let quadratic = dot(&difference, &run.r);
        (if quadratic < 0.0 { 0.0 } else { quadratic }).sqrt()
    }

    const TRACKED_N: usize = 3 * DOT_CHUNK + 5;

    #[test]
    fn error_norms_follow_every_residual_norm() {
        let (run, x_exact) = tracked(TRACKED_N, 30, true);
        assert_eq!(run.error_norms.len(), run.residual_norms.len());
        for k in [0, 1, 7, 30] {
            let (early, _) = tracked(TRACKED_N, k, true);
            assert_eq!(
                run.error_norms[k].to_bits(),
                error_of(&x_exact, &early).to_bits()
            );
        }
        assert!(run.error_norms[30] < run.error_norms[0]);
    }

    #[test]
    fn tracking_the_error_leaves_the_run_bitwise_unchanged() {
        let (plain, _) = tracked(TRACKED_N, 30, false);
        assert_eq!(plain.error_norms, Vec::<f64>::new());
        assert_bitwise(&tracked(TRACKED_N, 30, true).0, &plain, "tracked");
    }

    #[test]
    fn error_norms_are_bitwise_equal_on_every_pool_size() {
        let run = |threads| on_threads(threads, || Ok(tracked(TRACKED_N, 30, true).0));
        let one = run(1);
        for threads in [3, 7] {
            let many = run(threads);
            assert_eq!(bits(&one.error_norms), bits(&many.error_norms), "{threads}");
        }
    }

    #[test]
    fn a_negative_quadratic_is_zero_and_nan_stays_nan() {
        let mut difference = [0.0; 2];
        let mut partials = [0.0; 1];
        let error = |x_exact: [f64; 2], d: &mut [f64], p: &mut [f64]| {
            energy_error(&x_exact, &[0.0; 2], &[1.0, 1.0], d, p)
        };
        assert_eq!(error([-1.0, 0.0], &mut difference, &mut partials), 0.0);
        assert_eq!(error([1.0, 3.0], &mut difference, &mut partials), 2.0);
        assert!(error([f64::NAN, 0.0], &mut difference, &mut partials).is_nan());
    }

    #[test]
    fn short_x_exact_is_rejected() {
        let b = [1.0; 4];
        let m = Preconditioner::Identity;
        let short = pcg(
            laplacian(4).as_ref(),
            &b,
            None,
            &m,
            TOL.stop(norm(&b)),
            10,
            Some(&[1.0; 3]),
        );
        assert!(matches!(
            short,
            Err(NativeError::Length {
                what: "x_exact",
                ..
            })
        ));
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn assert_bitwise(got: &Run, want: &Run, case: &str) {
        for (name, g, w) in [
            ("x", &got.x, &want.x),
            ("r", &got.r, &want.r),
            ("w", &got.w, &want.w),
            ("d", &got.d, &want.d),
            ("q", &got.q, &want.q),
            ("residual_norms", &got.residual_norms, &want.residual_norms),
            (
                "energy_decrements",
                &got.energy_decrements,
                &want.energy_decrements,
            ),
        ] {
            assert_eq!(bits(g), bits(w), "{case}: {name}");
        }
        assert_eq!(
            got.rw.map(f64::to_bits),
            want.rw.map(f64::to_bits),
            "{case}"
        );
        assert_eq!(
            (got.iterations, got.status),
            (want.iterations, want.status),
            "{case}"
        );
    }

    /// `L = tril(A)` and `U = triu(A)` of the 1-D Laplacian: a Gauss-Seidel-like pair.
    fn laplacian_triangles(n: usize) -> (Triangular<u32>, Triangular<u32>) {
        let index = |i: usize| u32::try_from(i).unwrap();
        let (mut lower_col, mut upper_col) = (Vec::new(), Vec::new());
        let (mut lower_values, mut upper_values) = (Vec::new(), Vec::new());
        let (mut lower_crow, mut upper_crow) = (vec![0], vec![0]);
        for row in 0..n {
            if row > 0 {
                lower_col.push(index(row - 1));
                lower_values.push(-1.0);
            }
            lower_col.push(index(row));
            lower_values.push(2.0);
            upper_col.push(index(row));
            upper_values.push(2.0);
            if row + 1 < n {
                upper_col.push(index(row + 1));
                upper_values.push(-1.0);
            }
            lower_crow.push(index(lower_col.len()));
            upper_crow.push(index(upper_col.len()));
        }
        (
            Triangular::new(Triangle::Lower, n, &lower_crow, &lower_col, &lower_values).unwrap(),
            Triangular::new(Triangle::Upper, n, &upper_crow, &upper_col, &upper_values).unwrap(),
        )
    }

    /// One problem of `n` rows and an operand for every preconditioner.
    struct Problem {
        a: Csr,
        b: Vec<f64>,
        x0: Vec<f64>,
        inv_diag: Vec<f64>,
        triangles: (Triangular<u32>, Triangular<u32>),
        hierarchy: Hierarchy,
    }

    impl Problem {
        #[allow(clippy::cast_precision_loss)]
        fn new(n: usize) -> Self {
            Self {
                a: laplacian(n),
                b: (0..n).map(|i| ((i * 7919) % 101) as f64 - 50.0).collect(),
                x0: (0..n).map(|i| ((i % 7) as f64) * 0.25).collect(),
                inv_diag: (0..n).map(|i| 0.4 + 0.1 * (i % 3) as f64).collect(),
                triangles: laplacian_triangles(n),
                hierarchy: three_level(n, Gamma::V, Dense::Lu),
            }
        }

        fn preconditioners(&self) -> [(&'static str, Preconditioner<'_>); 4] {
            let (forward, backward) = &self.triangles;
            [
                ("identity", Preconditioner::Identity),
                ("jacobi", Preconditioner::Jacobi(&self.inv_diag)),
                (
                    "triangular",
                    Preconditioner::Triangular { forward, backward },
                ),
                ("multigrid", Preconditioner::Multigrid(&self.hierarchy)),
            ]
        }

        /// The fused loop against [`reference::pcg`] at 1, 3 and 7 threads.
        fn assert_fused(
            &self,
            m: &Preconditioner<'_>,
            x0: Option<&[f64]>,
            stop: Stop,
            maxiter: usize,
            case: &str,
        ) -> Run {
            let a = self.a.as_ref();
            let want = reference::pcg(a, &self.b, x0, m, stop, maxiter);
            for threads in [1, 3, 7] {
                let got = on_threads(threads, || pcg(a, &self.b, x0, m, stop, maxiter, None));
                assert_bitwise(&got, &want, &format!("{case}, {threads} threads"));
            }
            want
        }
    }

    #[test]
    fn fused_loop_equals_the_unfused_loop_bitwise() {
        for n in [1000, 3 * DOT_CHUNK + 5] {
            let problem = Problem::new(n);
            let stop = TOL.stop(norm(&problem.b));
            let x0 = Some(problem.x0.as_slice());
            // 40 stops on maxiter; 0 returns the pre-loop vectors.
            let starts = [
                ("zero", None, 0),
                ("zero", None, 40),
                ("x0", x0, 0),
                ("x0", x0, 40),
            ];
            for (name, m) in &problem.preconditioners() {
                for (start, x0, maxiter) in starts {
                    let case = format!("{name}, n {n}, {start}, {maxiter}");
                    problem.assert_fused(m, x0, stop, maxiter, &case);
                }
                // Loose enough that every preconditioner stops in the loop.
                let loose = Tolerance::new(0.5, 0.0).unwrap().stop(norm(&problem.b));
                let converged = problem.assert_fused(m, None, loose, 5000, name);
                assert_eq!(converged.status, Status::Converged, "{name}");
            }
        }
        let zero = Csr::new((2, 2), &[0, 0, 0], &[], &[], Order::Any).unwrap();
        let identity = Preconditioner::Identity;
        let stop = TOL.stop(2.0);
        let want = reference::pcg(zero.as_ref(), &[1.0; 2], None, &identity, stop, 10);
        let got = pcg(zero.as_ref(), &[1.0; 2], None, &identity, stop, 10, None).unwrap();
        assert_bitwise(&got, &want, "non-finite");
    }

    #[test]
    fn exact_multigrid_converges_in_one_iteration() {
        let third = 1.0 / 3.0;
        let inverse = Inverse::new(2, &[2.0 * third, third, third, 2.0 * third]).unwrap();
        let exact = Hierarchy::new(vec![], Coarse::Inverse(inverse), Gamma::V, 1, 1).unwrap();
        let m = Preconditioner::Multigrid(&exact);
        let run = solve_with(&laplacian(2), &[1.0, -2.0], &m, 10).unwrap();
        assert_eq!((run.status, run.iterations), (Status::Converged, 1));
        let short = solve_with(&laplacian(3), &[1.0; 3], &m, 10);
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
        let stop = Tolerance::new(1e-8, 1e-12).unwrap().stop(0.0);
        let a = laplacian(4);
        let m = Preconditioner::Identity;
        let run = pcg(a.as_ref(), &[0.0; 4], None, &m, stop, 10, None).unwrap();
        assert_eq!((run.status, run.iterations), (Status::Converged, 0));
    }

    /// A zero curvature gives an infinite step (unguarded, as in torch); the next `(r, w)`
    /// is then non-finite.
    #[test]
    fn singular_curvature_is_non_finite() {
        let zero = Csr::new((2, 2), &[0, 0, 0], &[], &[], Order::Any).unwrap();
        let run = solve_with(&zero, &[1.0, 1.0], &Preconditioner::Identity, 10).unwrap();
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
        solve_with(&laplacian(4), &[1.0; 4], &m, 10)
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
        let short = solve_with(&a, &[1.0; 3], &Preconditioner::Identity, 10);
        assert!(matches!(short, Err(NativeError::Length { what: "b", .. })));
        let inv_diag = [1.0; 2];
        let jacobi = solve_with(&a, &[1.0; 4], &Preconditioner::Jacobi(&inv_diag), 10);
        assert!(matches!(
            jacobi,
            Err(NativeError::Length {
                what: "inv_diag",
                ..
            })
        ));
    }
}
