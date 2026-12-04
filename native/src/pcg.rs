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
//! A deflation (DEF1, `torchalg.deflation.Deflation`) replaces `A` by `P A`,
//! `P = I - A Z E^-1 Z^T`: after the product `q = A d`, `c = Z^T q` (one partial vector per
//! chunk, added in chunk order), the forward and backward substitutions with the lower
//! Cholesky factor of `E`, and `q -= (A Z) c` chunk by chunk with the `(d, q)` partial taken
//! last. Without a deflation the product is the fused one, bitwise unchanged.
//!
//! The torch loop recomputes an iteration whose `(r, w)` or `(d, q)` is not finite with
//! rescaled dots; this loop stops there with [`Status::NonFinite`] instead, and the caller
//! reruns the solve in torch.
//!
//! [`pcg_block`] is the batched loop of the torch `BatchedPCGSolver`: a fixed number of
//! iterations from zero on the `k` columns of a row-major `(n, k)` block, the same passes
//! widened to `k` columns. Each product and preconditioner apply reads its matrices once
//! for the block, and every dot is taken per column in the same chunk order, so column `j`
//! is bitwise [`pcg`] on that column with [`Stop::Never`].
//!
//! # References
//!
//! - Hestenes, M. R., and Stiefel, E. (1952). Methods of conjugate gradients for solving
//!   linear systems. *Journal of Research of the National Bureau of Standards*, 49(6),
//!   409-436.
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
//!   §9.2.1, Algorithm 9.1 (preconditioned conjugate gradient).
//! - Fletcher, R., and Reeves, C. M. (1964). Function minimization by conjugate
//!   gradients. *The Computer Journal*, 7(2), 149-154. The `beta = rw / rw_prev` formula.
#![forbid(unsafe_code)]

use crate::csr::{CsrRef, check};
use crate::error::NativeError;
use crate::multigrid::{Composite, CompositeWorkspace, Hierarchy, Workspace};
use crate::par::{
    Block, DOT_CHUNK, ROW_MIN, Slots, block_dot_chunk, block_partials, block_pass, block_row_min,
    chunk, chunks, column_sums, dense_dot, dot_pairs, dot_with, entries, groups, pass, serial, sum,
    with_width,
};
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

    /// [`Self::substitute`] on a row-major `(n, k)` block, column `j` bitwise the
    /// one-column substitution of column `j`.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `x` does not have `n * k` entries.
    fn substitute_block(&self, x: &mut [f64], k: usize) -> Result<(), NativeError>;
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

    fn substitute_block(&self, x: &mut [f64], k: usize) -> Result<(), NativeError> {
        self.solve_block(x, k)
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
    /// `w = composite(r)`: one sweep of a composite's cycles from the zero guess.
    Composite(&'a Composite),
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
            Preconditioner::Composite(composite) => check("composite rows", n, composite.n()),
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
            Preconditioner::Composite(composite) => Stage::Composite {
                composite,
                work: composite.workspace(),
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
    /// One composite sweep at the start of each iteration, through one workspace.
    Composite {
        composite: &'a Composite,
        work: CompositeWorkspace,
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
            Stage::Composite { composite, work } => composite.apply_into(work, r, w)?,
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
            Stage::Triangular { .. } | Stage::Multigrid { .. } | Stage::Composite { .. } => {
                self.apply(r, w, partials)
            }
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

/// The DEF1 projection `P = I - A Z E^-1 Z^T` of a deflated run: `A Z` and `Z`, both
/// row-major `(n, k)`, and the row-major `(k, k)` lower Cholesky factor of `E = Z^T A Z`
/// (only its lower triangle is read).
#[derive(Clone, Copy)]
pub struct Deflation<'a> {
    az: &'a [f64],
    z: &'a [f64],
    factor: &'a [f64],
    k: usize,
}

impl<'a> Deflation<'a> {
    /// The projection of the `k`-column basis `z`, its image `az` and `E`'s factor.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `k` is zero, `az` and `z` differ in length, their length
    /// is not a multiple of `k` or `factor` does not have `k * k` entries.
    pub fn new(
        az: &'a [f64],
        z: &'a [f64],
        factor: &'a [f64],
        k: usize,
    ) -> Result<Self, NativeError> {
        check("deflation columns", 1, k.min(1))?;
        check("A Z", z.len(), az.len())?;
        check("Z", z.len() / k * k, z.len())?;
        check("E factor", k * k, factor.len())?;
        Ok(Self { az, z, factor, k })
    }

    fn check(&self, n: usize) -> Result<(), NativeError> {
        check("Z", n * self.k, self.z.len())
    }
}

/// Rows per task of the deflation's thin products `Z^T q` and `q -= (A Z) c`. They cost `k`
/// flops per row, so [`DOT_CHUNK`] rows would leave only 3 tasks at n = 10 000; the fixed
/// size keeps `Z^T q` bitwise independent of the pool size.
const THIN_CHUNK: usize = 1024;

/// A deflation with its scratch: the `k` coefficients and one partial vector per
/// [`THIN_CHUNK`] rows.
struct Projector<'a> {
    deflation: Deflation<'a>,
    coefficients: Vec<f64>,
    partials: Vec<f64>,
}

impl<'a> Projector<'a> {
    fn new(deflation: Deflation<'a>, n: usize) -> Self {
        Self {
            deflation,
            coefficients: vec![0.0; deflation.k],
            partials: vec![0.0; n.div_ceil(THIN_CHUNK) * deflation.k],
        }
    }

    /// `c = Z^T q`: chunk `i` of [`THIN_CHUNK`] rows adds them into `partials[i * k..]`, then
    /// the partials are added in chunk order, so `c` is the same on any pool size.
    fn coarse_residual(&mut self, q: &[f64]) {
        let Deflation { z, k, .. } = self.deflation;
        let rows = |i: usize, out: &mut [f64]| {
            out.fill(0.0);
            let q_chunk = &q[i * THIN_CHUNK..q.len().min((i + 1) * THIN_CHUNK)];
            let z_chunk = &z[i * THIN_CHUNK * k..][..q_chunk.len() * k];
            for (qi, zi) in q_chunk.iter().zip(z_chunk.chunks_exact(k)) {
                for (o, zij) in out.iter_mut().zip(zi) {
                    *o += zij * qi;
                }
            }
        };
        if serial(q.len().div_ceil(THIN_CHUNK)) {
            for (i, out) in self.partials.chunks_exact_mut(k).enumerate() {
                rows(i, out);
            }
        } else {
            self.partials
                .par_chunks_exact_mut(k)
                .enumerate()
                .for_each(|(i, out)| rows(i, out));
        }
        column_sums(&self.partials, k, &mut self.coefficients);
    }

    /// `c = E^-1 c` by the forward then the backward substitution with `L`.
    fn coarse_solve(&mut self) {
        let Deflation { factor, k, .. } = self.deflation;
        let c = &mut self.coefficients;
        for i in 0..k {
            let below = (0..i).fold(0.0, |s, j| s + factor[i * k + j] * c[j]);
            c[i] = (c[i] - below) / factor[i * k + i];
        }
        for i in (0..k).rev() {
            let above = (i + 1..k).fold(0.0, |s, j| s + factor[j * k + i] * c[j]);
            c[i] = (c[i] - above) / factor[i * k + i];
        }
    }

    /// `q = P q` in place; each chunk's `tail(i, q chunk)` partial is summed in chunk order
    /// and returned: `(d, q)` for the product, zero where the caller wants none.
    fn project(
        &mut self,
        q: &mut [f64],
        partials: &mut [f64],
        tail: impl Fn(usize, &[f64]) -> f64 + Sync,
    ) -> f64 {
        self.coarse_residual(q);
        self.coarse_solve();
        let (az, k, c) = (self.deflation.az, self.deflation.k, &self.coefficients);
        let update = |i: usize, q_chunk: &mut [f64]| {
            let az_chunk = &az[i * THIN_CHUNK * k..][..q_chunk.len() * k];
            for (qi, row) in q_chunk.iter_mut().zip(az_chunk.chunks_exact(k)) {
                *qi -= dense_dot(row, c);
            }
        };
        if serial(q.len().div_ceil(THIN_CHUNK)) {
            q.chunks_mut(THIN_CHUNK)
                .enumerate()
                .for_each(|(i, q_chunk)| update(i, q_chunk));
        } else {
            q.par_chunks_mut(THIN_CHUNK)
                .enumerate()
                .for_each(|(i, q_chunk)| update(i, q_chunk));
        }
        pass(&*q, partials, tail)
    }
}

/// `q = A d` and `(d, q)`, or `q = P A d` and its `(d, q)` when the run is deflated.
fn projected_product(
    a: CsrRef<'_>,
    projector: &mut Option<Projector<'_>>,
    d: &[f64],
    q: &mut [f64],
    partials: &mut [f64],
) -> f64 {
    let dq = product(a, d, q, partials);
    match projector {
        None => dq,
        Some(p) => p.project(q, partials, |i, q_chunk| dense_dot(chunk(d, i), q_chunk)),
    }
}

/// `b - A x0`, or `b - P A x0` when the run is deflated.
fn initial_residual(
    a: CsrRef<'_>,
    projector: &mut Option<Projector<'_>>,
    b: &[f64],
    x0: &[f64],
    partials: &mut [f64],
) -> Vec<f64> {
    let Some(p) = projector else {
        return a.residual(b, x0);
    };
    let mut ax = a.mul(x0);
    p.project(&mut ax, partials, |_, _| 0.0);
    b.iter().zip(&ax).map(|(bi, qi)| bi - qi).collect()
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
        Stage::Triangular { .. } | Stage::Multigrid { .. } | Stage::Composite { .. } => {
            update_plain(alpha, xr, dq, rr)
        }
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
    /// Residual `b - A x` by recurrence; `P b - P A x` with a deflation.
    pub r: Vec<f64>,
    /// Last preconditioned residual.
    pub w: Vec<f64>,
    /// Last direction.
    pub d: Vec<f64>,
    /// Last `A d`; `P A d` with a deflation.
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
/// Given a `deflation` the loop runs on `P A` instead of `A` (the caller passes `P b` as
/// `b`): the initial residual is `b - P A x0` and every product is projected.
///
/// Given `x_exact`, the run also records [`energy_error`] after every residual norm.
/// Products, dots and vector updates run on the current rayon pool
/// ([`crate::par::install`]); the result is bitwise the same on any pool size.
///
/// # Errors
/// [`NativeError::Length`] when `A` is not square or an operand (`b`, `x0`, `x_exact`,
/// the Jacobi diagonal, a substitution or the multigrid hierarchy) does not have one entry
/// or row per row of `A`; [`NativeError::WrongTriangle`] when the triangular pair is not
/// a lower then an upper substitution; a substitution's or multigrid cycle's own errors;
/// [`NativeError::Length`] when a deflation's `Z` does not have `n` rows.
#[allow(clippy::many_single_char_names)] // the algorithm's own names
#[allow(clippy::too_many_arguments)] // one operand per input of the solve
pub fn pcg(
    a: CsrRef<'_>,
    b: &[f64],
    x0: Option<&[f64]>,
    m: &Preconditioner<'_>,
    stop: Stop,
    maxiter: usize,
    x_exact: Option<&[f64]>,
    deflation: Option<Deflation<'_>>,
) -> Result<Run, NativeError> {
    let n = a.n_rows();
    check("A columns", n, a.n_cols())?;
    check("b", n, b.len())?;
    if let Some(x_exact) = x_exact {
        check("x_exact", n, x_exact.len())?;
    }
    m.check(n)?;
    if let Some(deflation) = &deflation {
        deflation.check(n)?;
    }
    let mut projector = deflation.map(|deflation| Projector::new(deflation, n));
    // One partial per chunk, reused by every reduction but the ahead stage's `(r, w)`.
    let mut partials = vec![0.0; chunks(n)];
    let (mut x, mut r) = match x0 {
        None => (vec![0.0; n], b.to_vec()),
        Some(x0) => {
            check("x0", n, x0.len())?;
            (
                x0.to_vec(),
                initial_residual(a, &mut projector, b, x0, &mut partials),
            )
        }
    };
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
    let mut curvature = projected_product(a, &mut projector, &d, &mut q, &mut partials);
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
            curvature = projected_product(a, &mut projector, &d, &mut q, &mut partials);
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

/// A preconditioner during one block solve, with the buffers its apply reuses.
enum BlockStage<'a> {
    /// Applied entry by entry where `w` is read, so no `w` block is stored: the update
    /// pass takes the next `(r, M r)` chunk partials, `k` per chunk, into `rw`, and the
    /// direction pass forms `M r` again, the same products to the bit.
    Ahead { m: Pointwise<'a>, rw: Vec<f64> },
    /// Two block substitutions at the start of each iteration.
    Triangular {
        forward: &'a dyn Substitution,
        backward: &'a dyn Substitution,
    },
    /// One k-wide cycle at the start of each iteration, through one block workspace.
    Multigrid {
        hierarchy: &'a Hierarchy,
        work: Workspace,
    },
    /// One k-wide composite sweep at the start of each iteration, through one workspace.
    Composite {
        composite: &'a Composite,
        work: CompositeWorkspace,
    },
}

impl Pointwise<'_> {
    /// `w = M r` on the `k`-column chunk starting at row `first`.
    fn block_chunk(self, first: usize, r: &[f64], w: &mut [f64], k: usize) {
        match self {
            Pointwise::Identity => w.copy_from_slice(r),
            Pointwise::Jacobi(inv_diag) => {
                for (row, (out, x)) in w.chunks_mut(k).zip(r.chunks(k)).enumerate() {
                    let d = inv_diag[first + row];
                    for (o, x) in out.iter_mut().zip(x) {
                        *o = d * x;
                    }
                }
            }
        }
    }

    /// `(r, M r)` for every column of the `k`-column chunk starting at row `first`, as
    /// [`block_dot_chunk`] of `r` and the stored `M r`.
    fn block_dot(self, first: usize, r: &[f64], k: usize, partials: &mut [f64]) {
        match self {
            Pointwise::Identity => block_dot_chunk(r, r, k, partials),
            Pointwise::Jacobi(inv_diag) => {
                let rows = r.len() / k;
                for (s, w) in groups(k) {
                    with_width!(w, W => {
                        let dots = dot_pairs::<W>(
                            rows,
                            |m| entries(r, m * k + s),
                            |m| {
                                let d = inv_diag[first + m];
                                entries::<W>(r, m * k + s).map(|x| d * x)
                            },
                        );
                        partials[s..s + W].copy_from_slice(&dots);
                    });
                }
            }
        }
    }

    /// `d = M r + beta d` per column on the `k`-column chunk starting at row `first`.
    fn block_direction(self, first: usize, r: &[f64], beta: &[f64], d: &mut [f64], k: usize) {
        for (row, (d, r)) in d.chunks_exact_mut(k).zip(r.chunks_exact(k)).enumerate() {
            match self {
                Pointwise::Identity => {
                    for ((di, wi), beta) in d.iter_mut().zip(r).zip(beta) {
                        *di = wi + beta * *di;
                    }
                }
                Pointwise::Jacobi(inv_diag) => {
                    let inv = inv_diag[first + row];
                    for ((di, x), beta) in d.iter_mut().zip(r).zip(beta) {
                        *di = inv * x + beta * *di;
                    }
                }
            }
        }
    }
}

impl<'a> Preconditioner<'a> {
    /// The preconditioner prepared for one solve of `k` columns of `n` rows.
    fn block_stage(&self, n: usize, k: usize) -> BlockStage<'a> {
        let ahead = |m| BlockStage::Ahead {
            m,
            rw: vec![0.0; chunks(n) * k],
        };
        match *self {
            Preconditioner::Identity => ahead(Pointwise::Identity),
            Preconditioner::Jacobi(inv_diag) => ahead(Pointwise::Jacobi(inv_diag)),
            Preconditioner::Triangular { forward, backward } => {
                BlockStage::Triangular { forward, backward }
            }
            Preconditioner::Multigrid(hierarchy) => BlockStage::Multigrid {
                hierarchy,
                work: hierarchy.block_workspace(k),
            },
            Preconditioner::Composite(composite) => BlockStage::Composite {
                composite,
                work: composite.block_workspace(k),
            },
        }
    }
}

impl BlockStage<'_> {
    /// `w = M r` and `(r, w)` per column into `rw`, computed now.
    fn apply(
        &mut self,
        r: &[f64],
        w: &mut [f64],
        k: usize,
        partials: &mut [f64],
        rw: &mut [f64],
    ) -> Result<(), NativeError> {
        match self {
            BlockStage::Ahead { m, .. } => {
                let m = *m;
                w.par_chunks_mut(DOT_CHUNK * k)
                    .zip(r.par_chunks(DOT_CHUNK * k))
                    .enumerate()
                    .for_each(|(c, (w, r))| m.block_chunk(c * DOT_CHUNK, r, w, k));
            }
            BlockStage::Triangular { forward, backward } => {
                w.copy_from_slice(r);
                forward.substitute_block(w, k)?;
                backward.substitute_block(w, k)?;
            }
            BlockStage::Multigrid { hierarchy, work } => {
                hierarchy.apply_block_into(work, r, w, k)?;
            }
            BlockStage::Composite { composite, work } => {
                composite.apply_block_into(work, r, w, k)?;
            }
        }
        block_pass(
            (Block(r, k), Block(&*w, k)),
            k,
            partials,
            rw,
            |_, (r, w), p| {
                block_dot_chunk(r, w, k, p);
            },
        );
        Ok(())
    }

    /// `d = w + beta d` per column; an ahead stage forms `w = M r` in place.
    #[allow(clippy::many_single_char_names)] // the algorithm's own names
    fn direction(&self, r: &[f64], w: &[f64], beta: &[f64], d: &mut [f64], k: usize) {
        match self {
            BlockStage::Ahead { m, .. } => {
                let m = *m;
                d.par_chunks_mut(DOT_CHUNK * k)
                    .zip(r.par_chunks(DOT_CHUNK * k))
                    .enumerate()
                    .for_each(|(c, (d, r))| m.block_direction(c * DOT_CHUNK, r, beta, d, k));
            }
            BlockStage::Triangular { .. }
            | BlockStage::Multigrid { .. }
            | BlockStage::Composite { .. } => {
                d.par_chunks_mut(k)
                    .zip(w.par_chunks(k))
                    .with_min_len(block_row_min(k))
                    .for_each(|(d, w)| {
                        for ((di, wi), beta) in d.iter_mut().zip(w).zip(beta) {
                            *di = wi + beta * *di;
                        }
                    });
            }
        }
    }

    /// The `w` block the stage reads: none for an ahead stage.
    fn w_block(&self, len: usize, scratch: &mut BlockScratch) -> Vec<f64> {
        match self {
            BlockStage::Ahead { .. } => Vec::new(),
            BlockStage::Triangular { .. }
            | BlockStage::Multigrid { .. }
            | BlockStage::Composite { .. } => scratch.zeros(len),
        }
    }

    /// `w = M r` and `(r, w)` at the start of an iteration: an ahead stage sums what the
    /// last update pass took and leaves `w` unwritten.
    fn next(
        &mut self,
        r: &[f64],
        w: &mut [f64],
        k: usize,
        partials: &mut [f64],
        rw: &mut [f64],
    ) -> Result<(), NativeError> {
        match self {
            BlockStage::Ahead { rw: pending, .. } => {
                column_sums(pending, k, rw);
                Ok(())
            }
            BlockStage::Triangular { .. }
            | BlockStage::Multigrid { .. }
            | BlockStage::Composite { .. } => self.apply(r, w, k, partials, rw),
        }
    }
}

/// Most blocks a [`BlockScratch`] keeps: the `r`, `d`, `q` and `w` of one [`pcg_block`].
const SCRATCH_BLOCKS: usize = 4;

/// Blocks a finished [`pcg_block`] leaves for the next call on the same scratch, oldest
/// first. A new `n * k` block is new pages, and their first-touch faults outweighed the
/// iterations: lap2d n = 50 176, k = 16, 4 threads, 10 iterations ran 8.5 ms of passes and
/// about 20 ms of faults on new blocks (9 400 faults a call), as the torch loop pays on its
/// own. The owner (a solver) drops it with itself, so nothing outlives its solves.
#[derive(Debug, Default)]
pub struct BlockScratch {
    blocks: Vec<Vec<f64>>,
}

impl BlockScratch {
    /// A block of `len` entries, reused when one is long enough; its entries are stale, so
    /// the caller writes every one.
    fn take(&mut self, len: usize) -> Vec<f64> {
        match self.blocks.iter().position(|block| block.len() >= len) {
            Some(i) => {
                let mut block = self.blocks.remove(i);
                block.truncate(len);
                block
            }
            None => vec![0.0; len],
        }
    }

    /// A zero block of `len` entries, through [`Self::take`].
    fn zeros(&mut self, len: usize) -> Vec<f64> {
        let mut block = self.take(len);
        block.par_chunks_mut(ROW_MIN).for_each(|c| c.fill(0.0));
        block
    }

    /// Keeps `blocks`, dropping the oldest past [`SCRATCH_BLOCKS`].
    fn keep(&mut self, blocks: impl IntoIterator<Item = Vec<f64>>) {
        self.blocks
            .extend(blocks.into_iter().filter(|block| !block.is_empty()));
        let excess = self.blocks.len().saturating_sub(SCRATCH_BLOCKS);
        self.blocks.drain(..excess);
    }

    /// `b` copied into a [`Self::take`] block, checked finite on the way.
    ///
    /// # Errors
    /// [`NativeError::NonFinite`] when an entry of `b` is not finite.
    fn finite_copy(&mut self, b: &[f64]) -> Result<Vec<f64>, NativeError> {
        let mut r = self.take(b.len());
        let finite = r
            .par_chunks_mut(ROW_MIN)
            .zip(b.par_chunks(ROW_MIN))
            .map(|(r, b)| {
                r.copy_from_slice(b);
                b.iter().all(|v| v.is_finite())
            })
            .reduce(|| true, |a, b| a && b);
        if finite {
            Ok(r)
        } else {
            self.keep([r]);
            Err(NativeError::NonFinite { what: "B" })
        }
    }
}

/// Batched PCG on the `k` columns of the row-major `(n, k)` block `b`: exactly
/// `iterations` steps of the loop of [`pcg`] from `x0 = 0` on every column, with no
/// stopping test, calling `observe(r, x)` at iteration 0 and after every iteration.
/// Returns the final `x`.
///
/// Every column keeps its own `alpha` and `beta`; each product reads `A` once for all
/// columns, each preconditioner apply reads its matrices once (k-wide substitutions and
/// cycle), and every dot is taken per column in [`DOT_CHUNK`] chunk order. Column `j` is
/// therefore bitwise [`pcg`] on `b_j` with [`Stop::Never`] and `maxiter = iterations`,
/// on any pool size, for as long as that loop runs. `scratch` supplies the working blocks
/// and takes them back, so a caller that keeps it across calls skips their page faults.
///
/// Non-finite values: as the torch `BatchedPCGSolver`, the step lengths are unguarded,
/// so a column whose `(r, w)` or `(d, q)` is zero or not finite turns non-finite in that
/// column only and the run continues; [`pcg`] stops there with [`Status::NonFinite`].
///
/// # Errors
/// [`NativeError::Length`] when `A` is not square, `b` does not have `n * k` entries or
/// a preconditioner operand does not match `n`; [`NativeError::NonFinite`] when `b` is not
/// finite; [`NativeError::WrongTriangle`] for a swapped triangular pair; a substitution's
/// or cycle's own errors.
#[allow(clippy::many_single_char_names)] // the algorithm's own names
pub fn pcg_block(
    a: CsrRef<'_>,
    b: &[f64],
    k: usize,
    m: &Preconditioner<'_>,
    iterations: usize,
    scratch: &mut BlockScratch,
    mut observe: impl FnMut(&[f64], &[f64]),
) -> Result<Vec<f64>, NativeError> {
    let n = a.n_rows();
    check("A columns", n, a.n_cols())?;
    check("b", n.saturating_mul(k), b.len())?;
    m.check(n)?;
    let mut r = scratch.finite_copy(b)?;
    let mut x = scratch.zeros(n * k);
    observe(&r, &x);
    if k == 0 {
        return Ok(x);
    }
    let mut partials = vec![0.0; chunks(n) * k];
    let mut stage = m.block_stage(n, k);
    let (mut rw, mut rw_next, mut curvature, mut step) =
        (vec![0.0; k], vec![0.0; k], vec![0.0; k], vec![0.0; k]);
    // The first direction is `w` itself, so the first apply writes `d`.
    let mut d = scratch.zeros(n * k);
    stage.apply(&r, &mut d, k, &mut partials, &mut rw)?;
    let mut w = stage.w_block(n * k, scratch);
    let mut q = scratch.zeros(n * k);
    block_product(a, &d, &mut q, k, &mut partials, &mut curvature);
    for iteration in 0..iterations {
        if iteration > 0 {
            stage.next(&r, &mut w, k, &mut partials, &mut rw_next)?;
            for ((beta, now), previous) in step.iter_mut().zip(&rw_next).zip(&rw) {
                *beta = now / previous;
            }
            std::mem::swap(&mut rw, &mut rw_next);
            stage.direction(&r, &w, &step, &mut d, k);
            block_product(a, &d, &mut q, k, &mut partials, &mut curvature);
        }
        for ((alpha, rw), dq) in step.iter_mut().zip(&rw).zip(&curvature) {
            *alpha = rw / dq;
        }
        block_update(&mut stage, &step, (&mut x, &mut r), (&d, &q), k);
        observe(&r, &x);
    }
    scratch.keep([r, d, q, w]);
    Ok(x)
}

/// `q = A d` on `k`-column blocks chunk by chunk, each chunk's `(d, q)` partials taken as
/// soon as its rows are done, into `curvature`.
fn block_product(
    a: CsrRef<'_>,
    d: &[f64],
    q: &mut [f64],
    k: usize,
    partials: &mut [f64],
    curvature: &mut [f64],
) {
    block_pass(
        (Block(q, k), Block(d, k)),
        k,
        partials,
        curvature,
        |c, (q, d_chunk), p| {
            a.mul_rows_block_into(c * DOT_CHUNK, d, k, q);
            block_dot_chunk(d_chunk, q, k, p);
        },
    );
}

/// `x += alpha d` and `r -= alpha q` per column, chunk by chunk; an ahead stage also
/// takes the next `(r, M r)` partials.
#[allow(clippy::many_single_char_names)] // the algorithm's own names
fn block_update(
    stage: &mut BlockStage<'_>,
    alpha: &[f64],
    (x, r): (&mut [f64], &mut [f64]),
    (d, q): (&[f64], &[f64]),
    k: usize,
) {
    match stage {
        BlockStage::Ahead { m, rw } => {
            let m = *m;
            let operands = ((Block(x, k), Block(r, k)), (Block(d, k), Block(q, k)));
            block_partials(operands, k, rw, |c, (xr, dq), p| {
                step_rows(alpha, (&mut *xr.0, &mut *xr.1), dq, k);
                m.block_dot(c * DOT_CHUNK, xr.1, k, p);
            });
        }
        BlockStage::Triangular { .. }
        | BlockStage::Multigrid { .. }
        | BlockStage::Composite { .. } => {
            x.par_chunks_mut(k)
                .zip(r.par_chunks_mut(k))
                .zip(d.par_chunks(k).zip(q.par_chunks(k)))
                .with_min_len(block_row_min(k))
                .for_each(|(xr, dq)| step_rows(alpha, xr, dq, k));
        }
    }
}

/// `x += alpha d` and `r -= alpha q` per column on the rows of `k`-column blocks, in one
/// sweep.
#[allow(clippy::many_single_char_names)] // the algorithm's own names
fn step_rows(alpha: &[f64], (x, r): (&mut [f64], &mut [f64]), (d, q): (&[f64], &[f64]), k: usize) {
    let rows = x.chunks_exact_mut(k).zip(r.chunks_exact_mut(k));
    for ((x, r), (d, q)) in rows.zip(d.chunks_exact(k).zip(q.chunks_exact(k))) {
        for ((x, r), ((d, q), alpha)) in x.iter_mut().zip(r).zip(d.iter().zip(q).zip(alpha)) {
            *x += alpha * d;
            *r -= alpha * q;
        }
    }
}

#[cfg(test)]
#[path = "pcg_reference.rs"]
mod reference;

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_precision_loss, clippy::many_single_char_names)] // the algorithm's own names

    use super::*;
    use crate::csr::{Csr, Order};
    use crate::multigrid::testing::{Dense, composite, three_level};
    use crate::multigrid::{Coarse, Gamma, Inverse};
    use crate::par::{dot, norm};
    use crate::testing::{bits, each_pool, laplacian, on_pool};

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
        pcg(
            a.as_ref(),
            b,
            None,
            m,
            TOL.stop(norm(b)),
            maxiter,
            None,
            None,
        )
    }

    /// `m` on `laplacian(8)` with `b = 1`.
    fn solve(m: &Preconditioner<'_>, maxiter: usize) -> Run {
        solve_with(&laplacian(8), &[1.0; 8], m, maxiter).unwrap()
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
        let b: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 - 50.0).collect();
        let inv_diag = vec![0.5; n];
        let m = Preconditioner::Jacobi(&inv_diag);
        let run = |threads| on_pool(threads, || solve_with(&a, &b, &m, 200).unwrap());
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
        let x_exact: Vec<f64> = (0..n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
        let b = a.as_ref().mul(&x_exact);
        let inv_diag = vec![0.5; n];
        let m = Preconditioner::Jacobi(&inv_diag);
        let probe = track.then_some(x_exact.as_slice());
        let run = pcg(
            a.as_ref(),
            &b,
            None,
            &m,
            TOL.stop(norm(&b)),
            maxiter,
            probe,
            None,
        )
        .unwrap();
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
        let run = |threads| on_pool(threads, || tracked(TRACKED_N, 30, true).0);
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
            None,
        );
        assert!(matches!(
            short,
            Err(NativeError::Length {
                what: "x_exact",
                ..
            })
        ));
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
        composite: Composite,
    }

    impl Problem {
        fn new(n: usize) -> Self {
            Self {
                a: laplacian(n),
                b: (0..n).map(|i| ((i * 7919) % 101) as f64 - 50.0).collect(),
                x0: (0..n).map(|i| ((i % 7) as f64) * 0.25).collect(),
                inv_diag: (0..n).map(|i| 0.4 + 0.1 * (i % 3) as f64).collect(),
                triangles: laplacian_triangles(n),
                hierarchy: three_level(n, Gamma::V, Dense::Lu),
                composite: composite(n),
            }
        }

        fn preconditioners(&self) -> [(&'static str, Preconditioner<'_>); 5] {
            let (forward, backward) = &self.triangles;
            [
                ("identity", Preconditioner::Identity),
                ("jacobi", Preconditioner::Jacobi(&self.inv_diag)),
                (
                    "triangular",
                    Preconditioner::Triangular { forward, backward },
                ),
                ("multigrid", Preconditioner::Multigrid(&self.hierarchy)),
                ("composite", Preconditioner::Composite(&self.composite)),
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
            each_pool(&[1, 3, 7], |threads| {
                let got = pcg(a, &self.b, x0, m, stop, maxiter, None, None).unwrap();
                assert_bitwise(&got, &want, &format!("{case}, {threads} threads"));
            });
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
        let got = pcg(
            zero.as_ref(),
            &[1.0; 2],
            None,
            &identity,
            stop,
            10,
            None,
            None,
        )
        .unwrap();
        assert_bitwise(&got, &want, "non-finite");
    }

    /// Column `j` of a row-major `k`-column block.
    fn column(block: &[f64], k: usize, j: usize) -> Vec<f64> {
        block.iter().skip(j).step_by(k).copied().collect()
    }

    #[test]
    fn block_columns_equal_single_column_runs_bitwise() {
        // Several chunks only at one width: the large case is the slow one.
        for (n, widths) in [(1000, &[1, 3, 9][..]), (3 * DOT_CHUNK + 5, &[9][..])] {
            let problem = Problem::new(n);
            let a = problem.a.as_ref();
            for &k in widths {
                let b = crate::testing::seeded(n * k, 21);
                for (name, m) in &problem.preconditioners() {
                    for iterations in [0, 1, 25] {
                        let want: Vec<Run> = (0..k)
                            .map(|j| {
                                let run = pcg(
                                    a,
                                    &column(&b, k, j),
                                    None,
                                    m,
                                    Stop::Never,
                                    iterations,
                                    None,
                                    None,
                                )
                                .unwrap();
                                assert_eq!(
                                    run.iterations, iterations,
                                    "{name}: the gate needs finite runs"
                                );
                                run
                            })
                            .collect();
                        each_pool(&[1, 3, 7], |threads| {
                            let mut steps = 0;
                            let mut last_r = Vec::new();
                            let x = pcg_block(
                                a,
                                &b,
                                k,
                                m,
                                iterations,
                                &mut BlockScratch::default(),
                                |r, _| {
                                    steps += 1;
                                    last_r = r.to_vec();
                                },
                            )
                            .unwrap();
                            assert_eq!(steps, iterations + 1);
                            for (j, run) in want.iter().enumerate() {
                                let case = format!(
                                    "{name}, n {n}, k {k}, {iterations} its, column {j}, {threads} threads"
                                );
                                assert_eq!(bits(&column(&x, k, j)), bits(&run.x), "{case}: x");
                                assert_eq!(bits(&column(&last_r, k, j)), bits(&run.r), "{case}: r");
                            }
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn block_trace_records_every_iterate() {
        let problem = Problem::new(1000);
        let (a, k) = (problem.a.as_ref(), 4);
        let b = crate::testing::seeded(1000 * k, 22);
        let m = Preconditioner::Jacobi(&problem.inv_diag);
        let mut trace = Vec::new();
        pcg_block(a, &b, k, &m, 12, &mut BlockScratch::default(), |r, x| {
            trace.push((r.to_vec(), x.to_vec()));
        })
        .unwrap();
        assert_eq!(trace.len(), 13);
        assert_eq!(
            (bits(&trace[0].0), trace[0].1.iter().all(|&v| v == 0.0)),
            (bits(&b), true)
        );
        for step in [1, 7] {
            for j in 0..k {
                let run = pcg(
                    a,
                    &column(&b, k, j),
                    None,
                    &m,
                    Stop::Never,
                    step,
                    None,
                    None,
                )
                .unwrap();
                assert_eq!(bits(&column(&trace[step].0, k, j)), bits(&run.r));
                assert_eq!(bits(&column(&trace[step].1, k, j)), bits(&run.x));
            }
        }
    }

    /// As the torch `BatchedPCGSolver`, a breakdown turns only its own column non-finite.
    #[test]
    fn block_breakdown_stays_in_its_column() {
        let a = laplacian(4);
        // Column 0 is zero: (r, w) = 0 and (d, q) = 0 give alpha = NaN.
        let b = [0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0];
        let x = pcg_block(
            a.as_ref(),
            &b,
            2,
            &Preconditioner::Identity,
            3,
            &mut BlockScratch::default(),
            |_, _| {},
        )
        .unwrap();
        assert!(column(&x, 2, 0).iter().all(|v| v.is_nan()));
        let want = pcg(
            a.as_ref(),
            &column(&b, 2, 1),
            None,
            &Preconditioner::Identity,
            Stop::Never,
            3,
            None,
            None,
        )
        .unwrap();
        assert_eq!(bits(&column(&x, 2, 1)), bits(&want.x));
    }

    #[test]
    fn block_operands_are_checked() {
        let a = laplacian(4);
        let short = pcg_block(
            a.as_ref(),
            &[1.0; 7],
            2,
            &Preconditioner::Identity,
            1,
            &mut BlockScratch::default(),
            |_, _| {},
        );
        assert!(matches!(short, Err(NativeError::Length { what: "b", .. })));
        let inv_diag = [1.0; 3];
        let jacobi = pcg_block(
            a.as_ref(),
            &[1.0; 8],
            2,
            &Preconditioner::Jacobi(&inv_diag),
            1,
            &mut BlockScratch::default(),
            |_, _| {},
        );
        assert!(matches!(
            jacobi,
            Err(NativeError::Length {
                what: "inv_diag",
                ..
            })
        ));
        let empty = pcg_block(
            a.as_ref(),
            &[],
            0,
            &Preconditioner::Identity,
            5,
            &mut BlockScratch::default(),
            |_, _| {},
        );
        assert_eq!(empty.unwrap(), Vec::<f64>::new());
        for bad in [f64::NAN, f64::INFINITY] {
            let mut b = [1.0; 8];
            b[5] = bad;
            let rejected = pcg_block(
                a.as_ref(),
                &b,
                2,
                &Preconditioner::Identity,
                1,
                &mut BlockScratch::default(),
                |_, _| {},
            );
            assert!(matches!(
                rejected,
                Err(NativeError::NonFinite { what: "B" })
            ));
        }
    }

    #[test]
    fn reused_scratch_leaves_block_runs_bitwise_unchanged() {
        // A larger solve first leaves stale blocks that the smaller ones then reuse.
        let problem = Problem::new(3 * DOT_CHUNK + 5);
        let a = problem.a.as_ref();
        let mut scratch = BlockScratch::default();
        for (name, m) in &problem.preconditioners() {
            for k in [9, 4] {
                let b = crate::testing::seeded(a.n_rows() * k, 7);
                let first = pcg_block(a, &b, k, m, 6, &mut scratch, |_, _| {}).unwrap();
                let again = pcg_block(a, &b, k, m, 6, &mut scratch, |_, _| {}).unwrap();
                assert_eq!(bits(&first), bits(&again), "{name}, k {k}");
            }
        }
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
        let run = pcg(a.as_ref(), &[0.0; 4], None, &m, stop, 10, None, None).unwrap();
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

    /// A deflation basis `z`, its image `a z` and the diagonal factor of `E = Z^T A Z`
    /// (exact where the columns are orthogonal), all row-major `(n, k)` / `(k, k)`.
    struct Basis {
        z: Vec<f64>,
        az: Vec<f64>,
        factor: Vec<f64>,
        k: usize,
    }

    impl Basis {
        fn new(a: &Csr, z: Vec<f64>, k: usize) -> Self {
            let n = z.len() / k;
            let mut az = vec![0.0; n * k];
            for j in 0..k {
                let column: Vec<f64> = (0..n).map(|i| z[i * k + j]).collect();
                for (i, v) in a.as_ref().mul(&column).into_iter().enumerate() {
                    az[i * k + j] = v;
                }
            }
            let mut factor = vec![0.0; k * k];
            for j in 0..k {
                let e: f64 = (0..n).map(|i| z[i * k + j] * az[i * k + j]).sum();
                factor[j * k + j] = e.sqrt();
            }
            Self { z, az, factor, k }
        }

        /// The `k` smallest eigenvectors of the 1-D Laplacian of `n` rows.
        fn sines(a: &Csr, k: usize) -> Self {
            let n = a.as_ref().n_rows();
            let z = (0..n * k)
                .map(|e| {
                    let (i, j) = ((e / k + 1) as f64, (e % k + 1) as f64);
                    (i * j * std::f64::consts::PI / (n + 1) as f64).sin()
                })
                .collect();
            Self::new(a, z, k)
        }

        /// `P b`, the right-hand side a deflated run solves for (`E` is the diagonal).
        fn project(&self, b: &[f64]) -> Vec<f64> {
            let k = self.k;
            let coefficients: Vec<f64> = (0..k)
                .map(|j| {
                    let zb: f64 = b
                        .iter()
                        .enumerate()
                        .map(|(i, bi)| self.z[i * k + j] * bi)
                        .sum();
                    zb / self.factor[j * k + j].powi(2)
                })
                .collect();
            (0..b.len())
                .map(|i| {
                    b[i] - (0..k)
                        .map(|j| self.az[i * k + j] * coefficients[j])
                        .sum::<f64>()
                })
                .collect()
        }

        fn deflation(&self) -> Deflation<'_> {
            Deflation::new(&self.az, &self.z, &self.factor, self.k).unwrap()
        }
    }

    #[test]
    fn exact_eigenvector_deflation_converges_in_at_most_n_minus_k_steps() {
        let (n, k) = (24, 3);
        let a = laplacian(n);
        let basis = Basis::sines(&a, k);
        let b: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 - 50.0).collect();
        let b = basis.project(&b);
        let stop = TOL.stop(norm(&b));
        let run = |deflation| {
            pcg(
                a.as_ref(),
                &b,
                None,
                &Preconditioner::Identity,
                stop,
                10 * n,
                None,
                deflation,
            )
            .unwrap()
        };
        let deflated = run(Some(basis.deflation()));
        assert_eq!(deflated.status, Status::Converged);
        assert!(deflated.iterations <= n - k, "{}", deflated.iterations);
    }

    #[test]
    fn deflated_runs_are_bitwise_equal_on_every_pool_size() {
        let (n, k) = (20_000, 4);
        let a = laplacian(n);
        let basis = Basis::new(&a, crate::testing::seeded(n * k, 5), k);
        let b: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 - 50.0).collect();
        let x0: Vec<f64> = (0..n).map(|i| ((i % 7) as f64) * 0.25).collect();
        let inv_diag = vec![0.5; n];
        let m = Preconditioner::Jacobi(&inv_diag);
        for x0 in [None, Some(x0.as_slice())] {
            let run = |threads| {
                on_pool(threads, || {
                    let stop = TOL.stop(norm(&b));
                    let deflation = Some(basis.deflation());
                    pcg(a.as_ref(), &b, x0, &m, stop, 25, None, deflation).unwrap()
                })
            };
            let one = run(1);
            for threads in [3, 7] {
                assert_bitwise(&run(threads), &one, &format!("{threads} threads"));
            }
        }
    }

    #[test]
    fn deflation_shapes_are_checked() {
        let (z, factor) = ([1.0; 6], [1.0; 4]);
        let rejects = |az: &[f64], factor: &[f64], k, what| {
            assert!(
                matches!(
                    Deflation::new(az, &z, factor, k),
                    Err(NativeError::Length { what: got, .. }) if got == what
                ),
                "{what}"
            );
        };
        rejects(&z, &factor, 0, "deflation columns");
        rejects(&z[..4], &factor, 2, "A Z");
        rejects(&z, &factor, 4, "Z");
        rejects(&z, &factor[..3], 2, "E factor");
        let a = laplacian(4);
        let deflation = Deflation::new(&z, &z, &factor, 2).unwrap();
        let short = pcg(
            a.as_ref(),
            &[1.0; 4],
            None,
            &Preconditioner::Identity,
            Stop::Never,
            10,
            None,
            Some(deflation),
        );
        assert!(matches!(short, Err(NativeError::Length { what: "Z", .. })));
    }
}
