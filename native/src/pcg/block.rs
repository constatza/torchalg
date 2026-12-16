use super::{DirectApply, Pointwise, Preconditioner};
use crate::csr::{CsrRef, check};
use crate::error::NativeError;
use crate::par::{
    Block, DOT_CHUNK, ROW_MIN, block_dot_chunk, block_partials, block_pass, block_row_min, chunks,
    column_sums,
};
use rayon::prelude::*;

/// A preconditioner during one block solve, with the buffers its apply reuses.
pub(super) enum BlockStage<'a> {
    /// Applied entry by entry where `w` is read, so no `w` block is stored: the update
    /// pass takes the next `(r, M r)` chunk partials, `k` per chunk, into `rw`, and the
    /// direction pass forms `M r` again, the same products to the bit.
    Ahead { m: Pointwise<'a>, rw: Vec<f64> },
    /// Applied k-wide at the start of each iteration, through one block workspace.
    Direct(DirectApply<'a>),
}

impl BlockStage<'_> {
    /// `w = M r` on the `k` columns of the block, nothing else.
    pub(super) fn precondition(
        &mut self,
        r: &[f64],
        w: &mut [f64],
        k: usize,
    ) -> Result<(), NativeError> {
        match self {
            BlockStage::Ahead { m, .. } => {
                let m = *m;
                w.par_chunks_mut(DOT_CHUNK * k)
                    .zip(r.par_chunks(DOT_CHUNK * k))
                    .enumerate()
                    .for_each(|(c, (w, r))| m.block_chunk(c * DOT_CHUNK, r, w, k));
            }
            BlockStage::Direct(direct) => direct.apply_block(r, w, k)?,
        }
        Ok(())
    }

    /// `w = M r` and `(r, w)` per column into `rw`, computed now.
    fn apply(
        &mut self,
        r: &[f64],
        w: &mut [f64],
        k: usize,
        partials: &mut [f64],
        rw: &mut [f64],
    ) -> Result<(), NativeError> {
        self.precondition(r, w, k)?;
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
            BlockStage::Direct(_) => {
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
            BlockStage::Direct(_) => scratch.zeros(len),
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
            BlockStage::Direct(_) => self.apply(r, w, k, partials, rw),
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
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.pcg_block`.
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
        BlockStage::Direct(_) => {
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
