//! Deterministic parallel kernels on one rayon pool sized to torch's thread count.
//!
//! Row kernels split rows freely: each output entry has one writer and each row sums in
//! storage order, so the split cannot change a result. Reductions are the only kernels
//! with a fixed split: [`DOT_CHUNK`]-entry chunks, each summed by [`dense_dot`], partials
//! added in chunk order. Every result is therefore bitwise the same on any thread count,
//! which plain rayon `.sum()` would not give even run to run (work stealing moves its
//! split points).
#![forbid(unsafe_code)]

use crate::error::NativeError;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, PoisonError};

/// Entries per reduction chunk. Fixed, so a dot's rounding never depends on the thread
/// count; it bounds a dot to `ceil(n / DOT_CHUNK)` tasks, which only bites where more
/// tasks would cost more in wake-ups than they save.
pub const DOT_CHUNK: usize = 4096;

/// Fewest rows a row kernel hands one task, so a small vector stays one inline task.
pub const ROW_MIN: usize = 2048;

/// A validated, positive pool size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Threads(NonZeroUsize);

impl Threads {
    /// `None` for zero.
    #[must_use]
    pub fn new(count: usize) -> Option<Self> {
        NonZeroUsize::new(count).map(Self)
    }

    /// One thread.
    pub const ONE: Self = Self(NonZeroUsize::MIN);
}

/// Every pool built, by size: building one per solve would cost more than a small solve,
/// and a caller alternating thread counts (torch's setting changed between calls) would
/// otherwise rebuild on every switch. The distinct sizes are bounded by the core count.
static POOLS: Mutex<Vec<(Threads, Arc<ThreadPool>)>> = Mutex::new(Vec::new());

/// The shared pool of `threads` threads.
///
/// # Errors
/// [`NativeError::ThreadPool`] when the OS refuses the threads.
pub fn pool(threads: Threads) -> Result<Arc<ThreadPool>, NativeError> {
    let mut pools = POOLS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, pool)) = pools.iter().find(|(size, _)| *size == threads) {
        return Ok(Arc::clone(pool));
    }
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(threads.0.get())
            .build()
            .map_err(|_| NativeError::ThreadPool {
                threads: threads.0.get(),
            })?,
    );
    pools.push((threads, Arc::clone(&pool)));
    Ok(pool)
}

/// Runs `op` on the shared pool of `threads` threads.
///
/// # Errors
/// [`NativeError::ThreadPool`] when the pool cannot start, or `op`'s own error.
pub fn install<T: Send>(
    threads: Threads,
    op: impl FnOnce() -> Result<T, NativeError> + Send,
) -> Result<T, NativeError> {
    pool(threads)?.install(op)
}

/// `a . b` over four interleaved partial sums, so the loop vectorizes.
#[must_use]
pub fn dense_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0.0; 4];
    let (ac, at) = a.split_at(a.len() / 4 * 4);
    let (bc, bt) = b.split_at(ac.len());
    for (x, y) in ac.chunks_exact(4).zip(bc.chunks_exact(4)) {
        for l in 0..4 {
            lanes[l] += x[l] * y[l];
        }
    }
    let tail = at.iter().zip(bt).fold(0.0, |s, (x, y)| s + x * y);
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + tail
}

/// `a . b` over fixed [`DOT_CHUNK`] chunks summed in chunk order; equal to
/// [`dense_dot`] up to [`DOT_CHUNK`] entries.
#[must_use]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    if a.len() <= DOT_CHUNK {
        return dense_dot(a, b);
    }
    dot_with(a, b, &mut vec![0.0; chunks(a.len())])
}

/// The number of [`DOT_CHUNK`] chunks, so of partials, of an `n`-entry reduction.
#[must_use]
pub fn chunks(n: usize) -> usize {
    n.div_ceil(DOT_CHUNK)
}

/// [`dot`] with its chunk partials written to `partials`, one per chunk, so a loop
/// reuses one buffer.
pub fn dot_with(a: &[f64], b: &[f64], partials: &mut [f64]) -> f64 {
    debug_assert_eq!(partials.len(), chunks(a.len()));
    if serial(partials.len()) {
        for (p, (x, y)) in partials
            .iter_mut()
            .zip(a.chunks(DOT_CHUNK).zip(b.chunks(DOT_CHUNK)))
        {
            *p = dense_dot(x, y);
        }
    } else {
        partials
            .par_iter_mut()
            .zip(a.par_chunks(DOT_CHUNK).zip(b.par_chunks(DOT_CHUNK)))
            .for_each(|(p, (x, y))| *p = dense_dot(x, y));
    }
    sum(partials)
}

/// Whether a loop over `chunks` reduction chunks runs as a plain loop: with one chunk or a
/// one-thread pool a parallel loop has nothing to split, and its overhead measured up to
/// 25 % of a PCG iteration at n = 2744.
#[must_use]
pub fn serial(chunks: usize) -> bool {
    chunks <= 1 || rayon::current_num_threads() == 1
}

/// Chunk partials added in chunk order, as every reduction here adds them; zero for none.
#[must_use]
pub fn sum(partials: &[f64]) -> f64 {
    partials.iter().copied().reduce(|s, p| s + p).unwrap_or(0.0)
}

/// `||v||` through [`dot`].
#[must_use]
pub fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A seeded, sign-mixed vector whose sums are rounding-sensitive.
    fn vector(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                #[allow(clippy::cast_precision_loss)]
                let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
                (unit - 0.5) * 10f64.powi(i32::try_from(state % 9).unwrap() - 4)
            })
            .collect()
    }

    #[test]
    fn dot_is_bitwise_equal_on_every_pool_size() {
        let (a, b) = (vector(50_000, 1), vector(50_000, 2));
        let one = install(Threads::ONE, || Ok(dot(&a, &b))).unwrap();
        for count in [2, 3, 7] {
            let many = install(Threads::new(count).unwrap(), || Ok(dot(&a, &b))).unwrap();
            assert_eq!(one.to_bits(), many.to_bits(), "{count} threads");
        }
    }

    #[test]
    fn short_dot_is_the_lane_dot() {
        let (a, b) = (vector(DOT_CHUNK, 3), vector(DOT_CHUNK, 4));
        assert_eq!(dot(&a, &b).to_bits(), dense_dot(&a, &b).to_bits());
    }

    #[test]
    fn long_dot_sums_chunks_in_order() {
        let (a, b) = (vector(3 * DOT_CHUNK + 5, 5), vector(3 * DOT_CHUNK + 5, 6));
        let expected = a
            .chunks(DOT_CHUNK)
            .zip(b.chunks(DOT_CHUNK))
            .map(|(x, y)| dense_dot(x, y))
            .reduce(|s, p| s + p)
            .unwrap();
        assert_eq!(dot(&a, &b).to_bits(), expected.to_bits());
    }

    #[test]
    fn pools_are_kept_per_size() {
        let (two, three) = (Threads::new(2).unwrap(), Threads::new(3).unwrap());
        let first = pool(two).unwrap();
        pool(three).unwrap();
        assert!(Arc::ptr_eq(&first, &pool(two).unwrap()));
    }

    #[test]
    fn zero_threads_are_rejected() {
        assert_eq!(Threads::new(0), None);
    }
}
