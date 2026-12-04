//! The PCG loop as it was before fusion: six passes per iteration, each reduction through
//! [`crate::par::dot`]. The oracle the fused [`super::pcg`] must reproduce bitwise.
//!
//! # References
//!
//! - Hestenes, M. R., and Stiefel, E. (1952). Methods of conjugate gradients for solving
//!   linear systems. *Journal of Research of the National Bureau of Standards*, 49(6),
//!   409-436.
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
//!   §9.2.1, Algorithm 9.1 (preconditioned conjugate gradient).

use super::{Preconditioner, Run, Status, Stop};
use crate::csr::CsrRef;
use crate::par::{ROW_MIN, dot, norm};
use rayon::prelude::*;

/// The preconditioner apply of the unfused loop.
fn apply(m: &Preconditioner<'_>, r: &[f64], w: &mut [f64]) {
    match m {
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
            forward.substitute(w).unwrap();
            backward.substitute(w).unwrap();
        }
        Preconditioner::Multigrid(hierarchy) => w.copy_from_slice(&hierarchy.apply(r).unwrap()),
        Preconditioner::Composite(composite) => {
            w.copy_from_slice(&composite.apply_block(r, 1).unwrap());
        }
    }
}

/// [`super::pcg`] without `x_exact`, one pass per product, dot, norm and update.
#[allow(clippy::many_single_char_names)] // the algorithm's own names
pub(super) fn pcg(
    a: CsrRef<'_>,
    b: &[f64],
    x0: Option<&[f64]>,
    m: &Preconditioner<'_>,
    stop: Stop,
    maxiter: usize,
) -> Run {
    let n = a.n_rows();
    let (mut x, mut r) = match x0 {
        None => (vec![0.0; n], b.to_vec()),
        Some(x0) => (x0.to_vec(), a.residual(b, x0)),
    };
    let mut residual_norm = norm(&r);
    let mut residual_norms = vec![residual_norm];
    let mut energy_decrements = Vec::new();
    let mut w = vec![0.0; n];
    apply(m, &r, &mut w);
    let mut d = w.clone();
    let mut q = vec![0.0; n];
    a.mul_into(&d, &mut q);
    let mut rw_prev: Option<f64> = None;
    let mut iterations = 0;
    let status = loop {
        if stop.met(residual_norm) {
            break Status::Converged;
        }
        if iterations >= maxiter {
            break Status::MaxIterations;
        }
        if iterations > 0 {
            apply(m, &r, &mut w);
        }
        let rw = dot(&r, &w);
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
    Run {
        x,
        r,
        w,
        d,
        q,
        residual_norms,
        energy_decrements,
        error_norms: Vec::new(),
        rw: rw_prev,
        iterations,
        status,
    }
}
