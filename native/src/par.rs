//! Deterministic parallel kernels on one rayon pool sized to torch's thread count.
//!
//! Row kernels split rows freely: each output entry has one writer and each row sums in
//! a fixed order of its own entries, so the split cannot change a result. Reductions are the only kernels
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

/// Interleaved partial sums per dot: [`dense_dot`], the CSR product row
/// (`crate::csr`) and the Gauss-Seidel row dot (`crate::gauss_seidel`) all split on it, each combining the lanes pairwise as
/// `(0 + 1) + (2 + 3)`, so the combine is written for four.
pub const LANES: usize = 4;

/// The [`LANES`] partial sums and the tail added pairwise as `(0 + 1) + (2 + 3)`, then
/// the tail: the one combine every lane kernel shares, so they round alike.
#[inline(always)]
#[allow(
    clippy::inline_always,
    reason = "a five-instruction combine that must fold into every lane kernel"
)]
#[must_use]
pub(crate) fn combine(lanes: [f64; LANES], tail: f64) -> f64 {
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + tail
}

/// `a . b` over [`LANES`] interleaved partial sums, so the loop vectorizes; `a` and `b`
/// have the same length.
#[must_use]
pub fn dense_dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0.0; LANES];
    let (ac, at) = a.as_chunks::<LANES>();
    let (bc, bt) = b.as_chunks::<LANES>();
    for (x, y) in ac.iter().zip(bc) {
        for l in 0..LANES {
            lanes[l] += x[l] * y[l];
        }
    }
    let tail = at.iter().zip(bt).fold(0.0, |s, (x, y)| s + x * y);
    combine(lanes, tail)
}

/// Columns a block kernel carries at once. A row-major `(n, k)` block is worked in
/// column groups of at most this width, each with its accumulators on the stack; one
/// group of `float64` is one 64-byte cache line of a block row. Columns are independent,
/// so the grouping never changes a column's result.
pub const GROUP: usize = 8;

/// The column groups of a `k`-column block: `(first column, width)`, width in
/// `1..=GROUP`.
pub fn groups(k: usize) -> impl Iterator<Item = (usize, usize)> + Clone {
    (0..k).step_by(GROUP).map(move |s| (s, GROUP.min(k - s)))
}

/// Fewest rows a block row kernel hands one task: [`ROW_MIN`] entries' worth of a
/// `k`-column block.
#[must_use]
pub fn block_row_min(k: usize) -> usize {
    min_len(ROW_MIN, k)
}

/// Fewest items a task takes when each costs `per_item` of a `budget` of work, at least
/// one; a zero `per_item` counts as one.
#[must_use]
pub fn min_len(budget: usize, per_item: usize) -> usize {
    (budget / per_item.max(1)).max(1)
}

/// Runs `$body` with the const `$width` bound to the runtime column-group width `$w`
/// (`1..=GROUP`), so group kernels keep their accumulators in fixed-size arrays.
macro_rules! with_width {
    ($w:expr, $width:ident => $body:expr) => {
        match $w {
            1 => {
                const $width: usize = 1;
                $body
            }
            2 => {
                const $width: usize = 2;
                $body
            }
            3 => {
                const $width: usize = 3;
                $body
            }
            4 => {
                const $width: usize = 4;
                $body
            }
            5 => {
                const $width: usize = 5;
                $body
            }
            6 => {
                const $width: usize = 6;
                $body
            }
            7 => {
                const $width: usize = 7;
                $body
            }
            8 => {
                const $width: usize = 8;
                $body
            }
            other => unreachable!("column groups are 1..=8 wide, got {other}"),
        }
    };
}
pub(crate) use with_width;

/// [`dense_dot`] of `a` against `W` columns at once: `b(m)` is entry `m` of every column.
/// Each column keeps [`dense_dot`]'s lanes, tail and combine, so column `j` is bitwise
/// `dense_dot(a, b_j)`.
#[must_use]
pub fn dot_group<const W: usize>(a: &[f64], b: impl Fn(usize) -> [f64; W]) -> [f64; W] {
    dot_pairs(a.len(), |m| [a[m]; W], b)
}

/// `W` dots of length `len` at once, `a(m)` and `b(m)` entry `m` of every column: column
/// `j` is bitwise [`dense_dot`] of `a_j` and `b_j`, the same lanes, tail and combine.
#[must_use]
pub fn dot_pairs<const W: usize>(
    len: usize,
    a: impl Fn(usize) -> [f64; W],
    b: impl Fn(usize) -> [f64; W],
) -> [f64; W] {
    let mut lanes = [[0.0; W]; LANES];
    let body = len - len % LANES;
    for m in (0..body).step_by(LANES) {
        for (l, lane) in lanes.iter_mut().enumerate() {
            let (x, y) = (a(m + l), b(m + l));
            for j in 0..W {
                lane[j] += x[j] * y[j];
            }
        }
    }
    let mut tail = [0.0; W];
    for m in body..len {
        let (x, y) = (a(m), b(m));
        for j in 0..W {
            tail[j] += x[j] * y[j];
        }
    }
    std::array::from_fn(|j| combine(std::array::from_fn(|l| lanes[l][j]), tail[j]))
}

/// `W` consecutive entries of a row-major block, `start` the first one's flat index.
///
/// # Panics
/// When the block ends before `start + W`.
#[must_use]
pub fn entries<const W: usize>(block: &[f64], start: usize) -> [f64; W] {
    block[start..start + W]
        .try_into()
        .expect("a W-entry slice is a W-entry array")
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
    pass((a, b), partials, |_, (x, y)| dense_dot(x, y))
}

/// Operands a [`pass`] splits on [`DOT_CHUNK`] boundaries: a slice by chunk, [`Slots`]
/// by entry, a pair chunk by chunk.
pub(crate) trait Chunks: Send + Sized {
    /// One chunk.
    type Chunk: Send;

    /// The chunks in order, for a plain loop.
    fn sequential(self) -> impl Iterator<Item = Self::Chunk>;

    /// The chunks as a parallel iterator.
    fn parallel(self) -> impl IndexedParallelIterator<Item = Self::Chunk>;
}

impl<'a> Chunks for &'a [f64] {
    type Chunk = &'a [f64];

    fn sequential(self) -> impl Iterator<Item = Self::Chunk> {
        self.chunks(DOT_CHUNK)
    }

    fn parallel(self) -> impl IndexedParallelIterator<Item = Self::Chunk> {
        self.par_chunks(DOT_CHUNK)
    }
}

impl<'a> Chunks for &'a mut [f64] {
    type Chunk = &'a mut [f64];

    fn sequential(self) -> impl Iterator<Item = Self::Chunk> {
        self.chunks_mut(DOT_CHUNK)
    }

    fn parallel(self) -> impl IndexedParallelIterator<Item = Self::Chunk> {
        self.par_chunks_mut(DOT_CHUNK)
    }
}

/// One entry per chunk, such as a second partial a [`pass`] writes beside its own.
pub(crate) struct Slots<'a>(pub &'a mut [f64]);

impl<'a> Chunks for Slots<'a> {
    type Chunk = &'a mut f64;

    fn sequential(self) -> impl Iterator<Item = Self::Chunk> {
        self.0.iter_mut()
    }

    fn parallel(self) -> impl IndexedParallelIterator<Item = Self::Chunk> {
        self.0.par_iter_mut()
    }
}

impl<A: Chunks, B: Chunks> Chunks for (A, B) {
    type Chunk = (A::Chunk, B::Chunk);

    fn sequential(self) -> impl Iterator<Item = Self::Chunk> {
        self.0.sequential().zip(self.1.sequential())
    }

    fn parallel(self) -> impl IndexedParallelIterator<Item = Self::Chunk> {
        self.0.parallel().zip(self.1.parallel())
    }
}

/// A row-major block of `.1` columns split into [`DOT_CHUNK`]-row chunks, so chunk `c`
/// of every block operand holds the same rows; `.1` must be positive.
pub(crate) struct Block<T>(pub T, pub usize);

impl<'a> Chunks for Block<&'a [f64]> {
    type Chunk = &'a [f64];

    fn sequential(self) -> impl Iterator<Item = Self::Chunk> {
        self.0.chunks(DOT_CHUNK * self.1)
    }

    fn parallel(self) -> impl IndexedParallelIterator<Item = Self::Chunk> {
        self.0.par_chunks(DOT_CHUNK * self.1)
    }
}

impl<'a> Chunks for Block<&'a mut [f64]> {
    type Chunk = &'a mut [f64];

    fn sequential(self) -> impl Iterator<Item = Self::Chunk> {
        self.0.chunks_mut(DOT_CHUNK * self.1)
    }

    fn parallel(self) -> impl IndexedParallelIterator<Item = Self::Chunk> {
        self.0.par_chunks_mut(DOT_CHUNK * self.1)
    }
}

/// [`pass`] over the [`DOT_CHUNK`]-row chunks of `k`-column block operands: `body(c,
/// chunk c, partials of chunk c)` writes one dot partial per column, and `sums[j]` adds
/// column `j`'s partials in chunk order. Column `j` is therefore bitwise the one-column
/// [`pass`] on any pool size. `partials` holds `k` entries per chunk; `k` is positive.
pub(crate) fn block_pass<C: Chunks>(
    operands: C,
    k: usize,
    partials: &mut [f64],
    sums: &mut [f64],
    body: impl Fn(usize, C::Chunk, &mut [f64]) + Sync,
) {
    block_partials(operands, k, partials, body);
    column_sums(partials, k, sums);
}

/// [`block_pass`] that leaves the partials for a later [`column_sums`].
pub(crate) fn block_partials<C: Chunks>(
    operands: C,
    k: usize,
    partials: &mut [f64],
    body: impl Fn(usize, C::Chunk, &mut [f64]) + Sync,
) {
    if serial(partials.len() / k) {
        for (c, (chunk, partial)) in operands
            .sequential()
            .zip(partials.chunks_mut(k))
            .enumerate()
        {
            body(c, chunk, partial);
        }
    } else {
        operands
            .parallel()
            .zip(partials.par_chunks_mut(k))
            .enumerate()
            .for_each(|(c, (chunk, partial))| body(c, chunk, partial));
    }
}

/// Column `j`'s chunk partials, `k` per chunk, added in chunk order as [`sum`] adds them.
pub fn column_sums(partials: &[f64], k: usize, sums: &mut [f64]) {
    for (j, out) in sums.iter_mut().enumerate() {
        *out = sum_strided(partials, j, k);
    }
}

fn sum_strided(partials: &[f64], j: usize, k: usize) -> f64 {
    partials
        .iter()
        .skip(j)
        .step_by(k)
        .copied()
        .reduce(|s, p| s + p)
        .unwrap_or(0.0)
}

/// `(a_j, b_j)` for every column `j` of the `k`-column chunks `a` and `b` into
/// `partials`: [`dense_dot`] per column.
pub fn block_dot_chunk(a: &[f64], b: &[f64], k: usize, partials: &mut [f64]) {
    let rows = a.len() / k;
    for (s, w) in groups(k) {
        with_width!(w, W => {
            let dots = dot_pairs::<W>(rows, |m| entries(a, m * k + s), |m| entries(b, m * k + s));
            partials[s..s + W].copy_from_slice(&dots);
        });
    }
}

/// Runs `body(k, chunk k)` over the chunks of `operands`, writing the dot partial each
/// returns to `partials[k]`, and adds the partials in chunk order: one fused pass of a
/// reduction, bitwise the same on any pool size. A plain loop when [`serial`].
pub(crate) fn pass<C: Chunks>(
    operands: C,
    partials: &mut [f64],
    body: impl Fn(usize, C::Chunk) -> f64 + Sync,
) -> f64 {
    if serial(partials.len()) {
        for (k, (chunk, partial)) in operands.sequential().zip(partials.iter_mut()).enumerate() {
            *partial = body(k, chunk);
        }
    } else {
        operands
            .parallel()
            .zip(partials.par_iter_mut())
            .enumerate()
            .for_each(|(k, (chunk, partial))| *partial = body(k, chunk));
    }
    sum(partials)
}

/// Chunk `k` of `v`.
#[must_use]
pub fn chunk(v: &[f64], k: usize) -> &[f64] {
    let start = k * DOT_CHUNK;
    &v[start..v.len().min(start + DOT_CHUNK)]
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
    use crate::testing::{each_pool, on_pool, rough};

    /// A seeded, sign-mixed vector whose sums are rounding-sensitive.
    fn vector(n: usize, seed: u64) -> Vec<f64> {
        rough(n, seed, 9)
    }

    #[test]
    fn install_runs_on_a_pool_of_exactly_its_size() {
        for count in [1, 2, 3] {
            let threads = Threads::new(count).expect("positive");
            let seen = install(threads, || Ok(rayon::current_num_threads())).expect("pool starts");
            assert_eq!(seen, count);
        }
    }

    #[test]
    fn dot_is_bitwise_equal_on_every_pool_size() {
        let (a, b) = (vector(50_000, 1), vector(50_000, 2));
        let one = on_pool(1, || dot(&a, &b));
        each_pool(&[2, 3, 7], |count| {
            assert_eq!(one.to_bits(), dot(&a, &b).to_bits(), "{count} threads");
        });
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
