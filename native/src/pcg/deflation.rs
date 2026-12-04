use crate::csr::check;
use crate::error::NativeError;
use crate::par::{column_sums, dense_dot, pass, serial};
use rayon::prelude::*;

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
    /// [`NativeError::Empty`] when `k` is zero; [`NativeError::Length`] when `az` and `z`
    /// differ in length, their length is not a multiple of `k` or `factor` does not have
    /// `k * k` entries.
    pub fn new(
        az: &'a [f64],
        z: &'a [f64],
        factor: &'a [f64],
        k: usize,
    ) -> Result<Self, NativeError> {
        if k == 0 {
            return Err(NativeError::Empty {
                what: "deflation basis",
            });
        }
        check("A Z", z.len(), az.len())?;
        check("Z", z.len() / k * k, z.len())?;
        check("E factor", k * k, factor.len())?;
        Ok(Self { az, z, factor, k })
    }

    pub(super) fn check(&self, n: usize) -> Result<(), NativeError> {
        check("Z", n * self.k, self.z.len())
    }
}

/// Rows per task of the deflation's thin products `Z^T q` and `q -= (A Z) c`. They cost `k`
/// flops per row, so [`DOT_CHUNK`] rows would leave only 3 tasks at n = 10 000; the fixed
/// size keeps `Z^T q` bitwise independent of the pool size.
const THIN_CHUNK: usize = 1024;

/// A deflation with its scratch: the `k` coefficients and one partial vector per
/// [`THIN_CHUNK`] rows.
pub(super) struct Projector<'a> {
    deflation: Deflation<'a>,
    coefficients: Vec<f64>,
    partials: Vec<f64>,
}

impl<'a> Projector<'a> {
    pub(super) fn new(deflation: Deflation<'a>, n: usize) -> Self {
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
    pub(super) fn project(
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
