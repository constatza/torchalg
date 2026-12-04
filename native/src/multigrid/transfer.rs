use crate::csr::{Csr, check};
use crate::error::NativeError;
use crate::par::{DOT_CHUNK, dense_dot, dot_group, entries, groups, with_width};
use rayon::prelude::*;

/// A row-major dense matrix whose product rows are each one [`dense_dot`].
pub(super) struct RowMajor {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) values: Vec<f64>,
}

impl RowMajor {
    pub(super) fn new(
        what: &'static str,
        rows: usize,
        cols: usize,
        values: Vec<f64>,
    ) -> Result<Self, NativeError> {
        check(what, rows.saturating_mul(cols), values.len())?;
        Ok(Self { rows, cols, values })
    }

    pub(super) fn row(&self, i: usize) -> &[f64] {
        &self.values[i * self.cols..(i + 1) * self.cols]
    }

    /// `combine(out_i, row_i . x)` per row; each task takes at least [`DOT_CHUNK`]
    /// entries' worth of rows.
    pub(super) fn product(
        &self,
        x: &[f64],
        out: &mut [f64],
        combine: impl Fn(&mut f64, f64) + Sync,
    ) {
        out.par_iter_mut()
            .enumerate()
            .with_min_len((DOT_CHUNK / self.cols.max(1)).max(1))
            .for_each(|(i, o)| combine(o, dense_dot(self.row(i), x)));
    }

    /// [`Self::product`] on a row-major `k`-column block, each column bitwise its own
    /// product: each row is read once for all columns.
    pub(super) fn product_block(
        &self,
        x: &[f64],
        out: &mut [f64],
        k: usize,
        combine: impl Fn(&mut f64, f64) + Sync,
    ) {
        out.par_chunks_mut(k)
            .enumerate()
            .with_min_len((DOT_CHUNK / self.cols.saturating_mul(k).max(1)).max(1))
            .for_each(|(i, o)| {
                let row = self.row(i);
                for (s, w) in groups(k) {
                    with_width!(w, W => {
                        let dots = dot_group::<W>(row, |m| entries(x, m * k + s));
                        for j in 0..W {
                            combine(&mut o[s + j], dots[j]);
                        }
                    });
                }
            });
    }
}

/// A dense `n x c` basis `Phi`: prolongation `Phi e` and restriction `Phi^T r`, as
/// `DenseTransferOperator` applies them. `Phi^T` is kept as its own row-major copy, so
/// both products read contiguous rows.
pub struct DenseTransfer {
    pub(super) phi: RowMajor,
    pub(super) phi_t: RowMajor,
}

/// Rows of `Phi` transposed per tile. Within a tile, column `j` reads one cache line per
/// row and the next 7 columns reuse those lines, so the live read set is about 64 lines
/// (4 KiB) whatever `c` is, and each destination column gets one contiguous 512 B write
/// run. Untiled alternatives lose: a j-outer loop re-walks all `n` rows per column, a
/// working set of `n` lines (about 3 MiB at n = 50176) evicted before reuse, and an
/// i-outer loop writes `c` streams `n * 8` bytes apart, which map to one L1 set and
/// conflict when `n * 8` is a multiple of the 4 KiB set period. Residual: a power-of-two
/// `c >= 128` maps a tile's rows to few L1 sets, so reads then hit L2, still amortized
/// per line.
const TRANSPOSE_TILE: usize = 64;

impl DenseTransfer {
    /// Copies the row-major `n x c` basis (the one copy of `phi`) and builds its
    /// transpose with sequential reads of `phi`.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `phi` is not `n * c` long.
    pub fn new(n: usize, c: usize, phi: &[f64]) -> Result<Self, NativeError> {
        check("dense prolongation", n.saturating_mul(c), phi.len())?;
        let mut transposed = vec![0.0; phi.len()];
        for (tile, rows) in phi.chunks(TRANSPOSE_TILE * c.max(1)).enumerate() {
            let first = tile * TRANSPOSE_TILE;
            for j in 0..c {
                for (i, row) in rows.chunks_exact(c).enumerate() {
                    transposed[j * n + first + i] = row[j];
                }
            }
        }
        Ok(Self {
            phi: RowMajor::new("dense prolongation", n, c, phi.to_vec())?,
            phi_t: RowMajor::new("dense restriction", c, n, transposed)?,
        })
    }
}

/// The transfers between a level and the next.
pub enum Transfer {
    /// CSR prolongation `P` (`n x n_next`) and restriction `R` (`n_next x n`).
    Sparse {
        /// The prolongation.
        p: Csr,
        /// The restriction.
        r: Csr,
    },
    /// One dense basis, `P = Phi` and `R = Phi^T`.
    Dense(DenseTransfer),
}

impl Transfer {
    /// Checks the transfer against a level of `n` rows; returns the next level's size.
    pub(super) fn chain(&self, n: usize) -> Result<usize, NativeError> {
        match self {
            Transfer::Sparse { p, r } => {
                let (p, r) = (p.as_ref(), r.as_ref());
                check("prolongation rows", n, p.n_rows())?;
                check("restriction columns", n, r.n_cols())?;
                check("restriction rows", p.n_cols(), r.n_rows())?;
                Ok(p.n_cols())
            }
            Transfer::Dense(dense) => {
                check("prolongation rows", n, dense.phi.rows)?;
                Ok(dense.phi.cols)
            }
        }
    }

    /// Rows of the next level.
    pub(super) fn coarse_n(&self) -> usize {
        match self {
            Transfer::Sparse { p, .. } => p.as_ref().n_cols(),
            Transfer::Dense(dense) => dense.phi.cols,
        }
    }

    /// `out = R residual` on a row-major `k`-column block.
    pub(super) fn restrict(&self, residual: &[f64], out: &mut [f64], k: usize) {
        match (self, k) {
            (Transfer::Sparse { r, .. }, 1) => r.as_ref().mul_into(residual, out),
            (Transfer::Sparse { r, .. }, _) => r.as_ref().mul_rows_block_into(0, residual, k, out),
            (Transfer::Dense(dense), 1) => dense.phi_t.product(residual, out, |o, v| *o = v),
            (Transfer::Dense(dense), _) => {
                dense.phi_t.product_block(residual, out, k, |o, v| *o = v);
            }
        }
    }

    /// `x = x + P e` on a row-major `k`-column block, each row's product added as soon as
    /// it is summed.
    pub(super) fn prolongate_add(&self, e: &[f64], x: &mut [f64], k: usize) {
        match (self, k) {
            (Transfer::Sparse { p, .. }, 1) => p.as_ref().mul_add_into(e, x),
            (Transfer::Sparse { p, .. }, _) => p.as_ref().mul_add_block_into(e, k, x),
            (Transfer::Dense(dense), 1) => dense.phi.product(e, x, |o, v| *o += v),
            (Transfer::Dense(dense), _) => dense.phi.product_block(e, x, k, |o, v| *o += v),
        }
    }
}
