//! Seeded data, fixtures and pool helpers shared by the crate's tests.
#![allow(clippy::cast_precision_loss)]

use crate::csr::{Csr, Order};
use crate::par::{Threads, install};

/// The seeded 64-bit linear congruential generator every test draws from.
pub(crate) struct Lcg(u64);

impl Lcg {
    /// A generator starting from `seed`.
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Advances and returns the new state.
    pub(crate) fn next_state(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// A draw in `[0, 1)` from the next state's top 53 bits.
    pub(crate) fn unit(&mut self) -> f64 {
        unit(self.next_state())
    }
}

/// `state`'s top 53 bits as a value in `[0, 1)`.
pub(crate) fn unit(state: u64) -> f64 {
    (state >> 11) as f64 / (1_u64 << 53) as f64
}

/// `n` seeded, sign-mixed values spread over `decades` decades centred on 1, so their
/// sums are rounding-sensitive.
pub(crate) fn rough(n: usize, seed: u64, decades: u64) -> Vec<f64> {
    let mut lcg = Lcg::new(seed);
    let half = i32::try_from(decades / 2).unwrap();
    (0..n)
        .map(|_| {
            let state = lcg.next_state();
            (unit(state) - 0.5) * 10f64.powi(i32::try_from(state % decades).unwrap() - half)
        })
        .collect()
}

/// `n` seeded values in `[-0.5, 0.5)`.
pub(crate) fn seeded(n: usize, seed: u64) -> Vec<f64> {
    let mut lcg = Lcg::new(seed);
    (0..n).map(|_| lcg.unit() - 0.5).collect()
}

/// CSR `(crow, col, values)` of a nonsymmetric, diagonally dominant 5-point matrix on an
/// `nx x ny` grid, row-major, with seeded values.
pub(crate) fn grid(nx: usize, ny: usize, seed: u64) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let n = nx * ny;
    let noise = seeded(5 * n, seed);
    let (mut crow, mut col, mut values) = (vec![0_u32], Vec::new(), Vec::new());
    for row in 0..n {
        let (i, j) = (row % nx, row / nx);
        let neighbours = [
            (j > 0).then(|| row - nx),
            (i > 0).then(|| row - 1),
            Some(row),
            (i + 1 < nx).then_some(row + 1),
            (j + 1 < ny).then_some(row + nx),
        ];
        for c in neighbours.into_iter().flatten() {
            col.push(u32::try_from(c).unwrap());
            let v = noise[values.len()];
            values.push(if c == row { 4.0 + v } else { v - 1.0 });
        }
        crow.push(u32::try_from(col.len()).unwrap());
    }
    (crow, col, values)
}

/// The 1-D Laplacian `tridiag(-1, 2, -1)` of `n` rows.
pub(crate) fn laplacian(n: usize) -> Csr {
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

/// The bit patterns of `v`, so a comparison is bitwise and NaN-safe.
pub(crate) fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `op` on the shared pool of `threads` threads.
pub(crate) fn on_pool<T: Send>(threads: usize, op: impl FnOnce() -> T + Send) -> T {
    install(Threads::new(threads).unwrap(), || Ok(op())).unwrap()
}

/// `check(threads)` on the shared pool of each size in `counts`, in turn.
pub(crate) fn each_pool(counts: &[usize], check: impl Fn(usize) + Send + Sync) {
    for &threads in counts {
        on_pool(threads, || check(threads));
    }
}
