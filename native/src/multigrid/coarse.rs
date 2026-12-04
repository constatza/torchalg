use super::transfer::RowMajor;
use crate::csr::check;
use crate::error::NativeError;
use crate::par::{DOT_CHUNK, dense_dot, dot_group, entries, groups, min_len, with_width};
use rayon::prelude::*;

/// Pivoted dense LU factors of the coarsest matrix, as LAPACK `getrf` returns them, cut
/// into the column blocks [`Lu::substitute`] reads.
pub struct Lu {
    pub(super) n: usize,
    /// One per [`SUBSTITUTION_BLOCK`] columns, in column order.
    blocks: Vec<FactorBlock>,
    /// 0-based row swaps, applied in order.
    pivots: Vec<usize>,
}

/// The factors in columns `start..start + width`, each part row-major `width` wide: the
/// diagonal tile (rows of the block), the lower panel (every later row) and the upper
/// panel (every earlier row). A substitution step streams one panel front to back
/// instead of one short segment per row of the `n`-wide factors: 1882 rows cold, 4
/// threads, 317 against 422 us.
struct FactorBlock {
    start: usize,
    width: usize,
    diagonal: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

impl Lu {
    /// Validates the row-major `n x n` factors (unit lower `L` below the diagonal, `U` on
    /// and above it); `pivots` are LAPACK's 1-based row swaps.
    ///
    /// # Errors
    /// [`NativeError::Length`] on a shape mismatch, [`NativeError::Pivot`] on a pivot
    /// outside `1..=n`.
    pub fn new(n: usize, lu: &[f64], pivots: &[i32]) -> Result<Self, NativeError> {
        check("coarse lu", n.saturating_mul(n), lu.len())?;
        check("coarse pivots", n, pivots.len())?;
        let pivots = pivots
            .iter()
            .enumerate()
            .map(|(position, &p)| match usize::try_from(p) {
                Ok(p) if (1..=n).contains(&p) => Ok(p - 1),
                _ => Err(NativeError::Pivot { position }),
            })
            .collect::<Result<_, _>>()?;
        let rows = |rows: std::ops::Range<usize>, columns: std::ops::Range<usize>| {
            rows.flat_map(|i| &lu[i * n + columns.start..i * n + columns.end])
                .copied()
                .collect()
        };
        let blocks = (0..n)
            .step_by(SUBSTITUTION_BLOCK)
            .map(|start| {
                let end = (start + SUBSTITUTION_BLOCK).min(n);
                FactorBlock {
                    start,
                    width: end - start,
                    diagonal: rows(start..end, start..end),
                    lower: rows(end..n, start..end),
                    upper: rows(0..start, start..end),
                }
            })
            .collect();
        Ok(Self { n, blocks, pivots })
    }

    /// `getrs` into `b`: the row swaps, then the unit-lower and upper substitutions.
    pub(super) fn solve_into(&self, rhs: &[f64], b: &mut [f64]) {
        b.copy_from_slice(rhs);
        for (i, &p) in self.pivots.iter().enumerate() {
            b.swap(i, p);
        }
        self.substitute(b, 1);
    }

    /// [`Self::solve_into`] on a row-major `k`-column block, each column bitwise its own
    /// solve: the factors are read once for all columns.
    pub(super) fn solve_block_into(&self, rhs: &[f64], b: &mut [f64], k: usize) {
        b.copy_from_slice(rhs);
        for (i, &p) in self.pivots.iter().enumerate() {
            for j in 0..k {
                b.swap(i * k + j, p * k + j);
            }
        }
        self.substitute(b, k);
    }

    /// The unit-lower then the upper substitution on the row-major `k`-column block `b`,
    /// one column block at a time: the block's rows run in order on its diagonal tile,
    /// then every later row (earlier, going up) subtracts its panel row's dot, split over
    /// the pool. A row's dots are over fixed column blocks in a fixed order, so the
    /// result is bitwise the same on any pool size; only the summation order differs from
    /// `getrs`. Row dots over the whole `n`-wide factors on one thread held a 1882-row
    /// solve to 1.99 against LAPACK's 1.16 ms.
    fn substitute(&self, b: &mut [f64], k: usize) {
        // An empty block has no rows to solve; `par_chunks_mut(0)` would panic.
        if k == 0 {
            return;
        }
        let min_len = min_len(DOT_CHUNK, SUBSTITUTION_BLOCK * k);
        for block in &self.blocks {
            let (j0, w) = (block.start, block.width);
            for r in 0..w {
                let (done, at) = b.split_at_mut((j0 + r) * k);
                let row = &block.diagonal[r * w..r * w + r];
                row_dots(row, &done[j0 * k..], k, |j, dot| at[j] -= dot);
            }
            let (done, later) = b.split_at_mut((j0 + w) * k);
            let solved = &done[j0 * k..];
            later
                .par_chunks_mut(k)
                .zip(block.lower.par_chunks(w))
                .with_min_len(min_len)
                .for_each(|(out, row)| row_dots(row, solved, k, |j, dot| out[j] -= dot));
        }
        for block in self.blocks.iter().rev() {
            let (j0, w) = (block.start, block.width);
            for r in (0..w).rev() {
                let (head, after) = b.split_at_mut((j0 + r + 1) * k);
                let row = &block.diagonal[r * w..(r + 1) * w];
                let (pivot, at) = (row[r], &mut head[(j0 + r) * k..]);
                row_dots(&row[r + 1..], after, k, |j, dot| {
                    at[j] = (at[j] - dot) / pivot;
                });
            }
            let (earlier, solved) = b.split_at_mut(j0 * k);
            let solved = &solved[..w * k];
            earlier
                .par_chunks_mut(k)
                .zip(block.upper.par_chunks(w))
                .with_min_len(min_len)
                .for_each(|(out, row)| row_dots(row, solved, k, |j, dot| out[j] -= dot));
        }
    }
}

/// Columns of one factor block of the coarse substitution ([`Lu::substitute`]); 128 and
/// 256 timed alike at 784-1882 rows, 32 and 64 lost (more serial steps and fork-joins).
pub(super) const SUBSTITUTION_BLOCK: usize = 128;

/// `f(j, row . column j of b)` for each column of the row-major `k`-column block `b`,
/// whose first `row.len()` rows are read; column `j` is bitwise [`dense_dot`].
fn row_dots(row: &[f64], b: &[f64], k: usize, mut f: impl FnMut(usize, f64)) {
    if k == 1 {
        f(0, dense_dot(row, &b[..row.len()]));
        return;
    }
    for (s, w) in groups(k) {
        with_width!(w, W => {
            let dots = dot_group::<W>(row, |m| entries(b, m * k + s));
            for (j, dot) in dots.into_iter().enumerate() {
                f(s + j, dot);
            }
        });
    }
}

/// `inverse @ rhs` with a row-major `n x n` (pseudo-)inverse of the coarsest matrix.
pub struct Inverse(pub(super) RowMajor);

impl Inverse {
    /// Validates the shape.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `values` is not `n * n` long.
    pub fn new(n: usize, values: &[f64]) -> Result<Self, NativeError> {
        Ok(Self(RowMajor::new(
            "coarse inverse",
            n,
            n,
            values.to_vec(),
        )?))
    }

    pub(super) fn solve_into(&self, rhs: &[f64], out: &mut [f64]) {
        self.0.product(rhs, out, |o, v| *o = v);
    }

    /// [`Self::solve_into`] on a row-major `k`-column block, each column bitwise its own
    /// product.
    pub(super) fn solve_block_into(&self, rhs: &[f64], out: &mut [f64], k: usize) {
        self.0.product_block(rhs, out, k, |o, v| *o = v);
    }
}

/// The direct solve of the coarsest level.
pub enum Coarse {
    /// `getrs` with the exported LU factors.
    Lu(Lu),
    /// One product with the exported (pseudo-)inverse.
    Inverse(Inverse),
}

impl Coarse {
    pub(super) fn n(&self) -> usize {
        match self {
            Coarse::Lu(lu) => lu.n,
            Coarse::Inverse(inverse) => inverse.0.rows,
        }
    }

    pub(super) fn solve_into(&self, rhs: &[f64], out: &mut [f64]) {
        match self {
            Coarse::Lu(lu) => lu.solve_into(rhs, out),
            Coarse::Inverse(inverse) => inverse.solve_into(rhs, out),
        }
    }

    pub(super) fn solve_block_into(&self, rhs: &[f64], out: &mut [f64], k: usize) {
        if k == 1 {
            return self.solve_into(rhs, out);
        }
        match self {
            Coarse::Lu(lu) => lu.solve_block_into(rhs, out, k),
            Coarse::Inverse(inverse) => inverse.solve_block_into(rhs, out, k),
        }
    }
}
