//! Strength-of-connection graphs of a CSR matrix, with the exact floating-point
//! expression order of the torch kernels they replace.
//!
//! # References
//!
//! - Vaněk, P., Mandel, J., and Brezina, M. (1996). Algebraic multigrid by smoothed
//!   aggregation for second and fourth order elliptic problems. *Computing*, 56(3),
//!   179-196. The strong-coupling test
//!   `|a_ij| >= θ sqrt(|a_ii a_jj|)`, which [`node_strength`] evaluates squared.
#![forbid(unsafe_code)]

use crate::aggregation;
use crate::csr::{CsrRef, Order, Pattern};
use crate::error::NativeError;
use faer::Index;

/// Diagonal magnitudes below this are read as 1.0 (the torch kernel's constant).
const NEAR_ZERO_DIAGONAL_TOL: f64 = 1e-14;

/// Stored value on the diagonal of row `i`, or `0.0` when none is stored.
fn stored_diagonal<I: Index>(a: CsrRef<'_, I>, i: usize) -> f64 {
    a.structure()
        .diagonal_split(i)
        .diagonal
        .map_or(0.0, |p| a.values()[p])
}

/// The pattern of the stored entries `strong(i, j, position)` keeps, `(i, j)` the entry's
/// row and column and `position` its index into the values, rows and columns in storage
/// order.
fn keep_where<I: Index>(
    a: CsrRef<'_, I>,
    mut strong: impl FnMut(usize, usize, usize) -> bool,
) -> Pattern {
    let structure = a.structure();
    let n = structure.n_rows();
    let mut out_crow = Vec::with_capacity(n + 1);
    let mut out_col = Vec::new();
    out_crow.push(0);
    for i in 0..n {
        let start = structure.range(i).start;
        for (offset, c) in structure.row(i).iter().enumerate() {
            let j = c.zx();
            if strong(i, j, start + offset) {
                out_col.push(j);
            }
        }
        out_crow.push(out_col.len());
    }
    Pattern {
        crow: out_crow,
        col: out_col,
    }
}

/// The strong off-diagonal pattern: entries `|a_ij| / sqrt(d_i d_j) >= theta` with `d` the
/// diagonal magnitude (1.0 when below the tolerance), excluding the diagonal and zero values.
///
/// # Errors
/// An invalid CSR structure or a `values` length other than the stored count.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.strength_of_connection`.
pub fn strength_of_connection<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
    values: &[f64],
    theta: f64,
) -> Result<Pattern, NativeError> {
    let a = CsrRef::new((n, n), crow, col, values, Order::Sorted)?;
    let safe: Vec<f64> = (0..n)
        .map(|i| {
            let d = stored_diagonal(a, i).abs();
            if d > NEAR_ZERO_DIAGONAL_TOL { d } else { 1.0 }
        })
        .collect();
    Ok(keep_where(a, |i, j, p| {
        let v = a.values()[p];
        if i == j || v == 0.0 {
            return false;
        }
        v.abs() / (safe[i] * safe[j]).sqrt() >= theta
    }))
}

/// The strong node pattern: entries `a_ij^2 >= theta_sq * d_i * d_j` with `d_i = sqrt(a_ii^2)`
/// (zero when no diagonal is stored), excluding the diagonal and zero squares.
///
/// `theta_sq` is `theta ** 2` computed by the caller so both paths share its rounding.
///
/// # Errors
/// An invalid CSR structure or a `values` length other than the stored count.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.node_strength`.
pub fn node_strength<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
    values: &[f64],
    theta_sq: f64,
) -> Result<Pattern, NativeError> {
    let a = CsrRef::new((n, n), crow, col, values, Order::Sorted)?;
    let diag: Vec<f64> = (0..n)
        .map(|i| {
            let d = stored_diagonal(a, i);
            (d * d).sqrt()
        })
        .collect();
    Ok(keep_where(a, |i, j, p| {
        let square = a.values()[p] * a.values()[p];
        // `square`, not the value: a tiny value whose square underflows is dropped.
        if i == j || square == 0.0 {
            return false;
        }
        square >= theta_sq * diag[i] * diag[j]
    }))
}

/// Aggregate index per node of the strength graph of `values`, without materializing
/// the graph for the caller.
///
/// # Errors
/// An invalid CSR structure or a `values` length other than the stored count.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.strength_aggregation`.
pub fn strength_aggregation<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
    values: &[f64],
    theta: f64,
) -> Result<Vec<i64>, NativeError> {
    let graph = strength_of_connection(n, crow, col, values, theta)?;
    // A sub-pattern of the validated matrix, so it is not validated again.
    Ok(aggregation::aggregate(n, |i| graph.row(i)))
}

#[cfg(test)]
mod tests {
    use super::*;

    // 3 nodes: strong 0-1 coupling, weak 1-2 coupling.
    const CROW: [u32; 4] = [0, 2, 5, 7];
    const COL: [u32; 7] = [0, 1, 0, 1, 2, 1, 2];
    const VALUES: [f64; 7] = [2.0, -1.0, -1.0, 2.0, -0.01, -0.01, 2.0];

    #[test]
    fn weak_entries_are_dropped() {
        let g = strength_of_connection(3, &CROW, &COL, &VALUES, 0.25).unwrap();
        assert_eq!(g.crow, [0, 1, 2, 2]);
        assert_eq!(g.col, [1, 0]);
    }

    #[test]
    fn node_strength_matches_squared_form() {
        let g = node_strength(3, &CROW, &COL, &VALUES, 0.0625).unwrap();
        assert_eq!(g.crow, [0, 1, 2, 2]);
    }

    #[test]
    fn fused_aggregation_marks_isolated() {
        let agg = strength_aggregation(3, &CROW, &COL, &VALUES, 0.25).unwrap();
        assert_eq!(agg, [0, 0, -1]);
    }
}
