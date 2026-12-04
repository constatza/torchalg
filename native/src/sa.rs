//! The smoothed-aggregation prolongation `P = P0 - ω D⁻¹ A P0`.
//!
//! A port of `torchalg.sparse.preconditioners.amg.aggregation._torch_smoothed_prolongation`
//! in its operation order: the product `A P0` ([`crate::galerkin::product`], summed as
//! torch sums it), row `i` scaled by `ω / d_i` with `d_i` replaced by `1` when
//! `|d_i| <= near_zero`, then the scaled product subtracted from `P0` over the union of
//! the two patterns, columns ascending and cancelled entries kept.
//!
//! # References
//!
//! - Vaněk, P., Mandel, J., and Brezina, M. (1996). Algebraic multigrid by smoothed
//!   aggregation for second and fourth order elliptic problems. *Computing*, 56(3),
//!   179-196. Prolongation smoothing
//!   `P = (I - ω D⁻¹ A) P0`.
#![forbid(unsafe_code)]

use crate::csr::{Csr, CsrRef, check};
use crate::csr_diagonal;
use crate::error::NativeError;
use crate::galerkin;
use faer::Index;
use std::cmp::Ordering;

/// One row of `P0 - s u`: the merge of the tentative row `(t_col, t_val)` with the
/// scaled product row `(u_col, u_val)`, both with ascending columns.
fn merge_row<I: Index>(
    (t_col, t_val): (&[I], &[f64]),
    (u_col, u_val): (&[I], &[f64]),
    scale: f64,
    col: &mut Vec<I>,
    values: &mut Vec<f64>,
) {
    let (mut t, mut u) = (0, 0);
    while t < t_col.len() || u < u_col.len() {
        let order = match (t_col.get(t), u_col.get(u)) {
            (Some(a), Some(b)) => a.cmp(b),
            (Some(_), None) => Ordering::Less,
            (None, _) => Ordering::Greater,
        };
        match order {
            Ordering::Less => {
                col.push(t_col[t]);
                values.push(t_val[t]);
                t += 1;
            }
            Ordering::Greater => {
                col.push(u_col[u]);
                values.push(-(u_val[u] * scale));
                u += 1;
            }
            Ordering::Equal => {
                col.push(t_col[t]);
                values.push(t_val[t] - u_val[u] * scale);
                t += 1;
                u += 1;
            }
        }
    }
}

/// `P0 - ω D⁻¹ A P0` for the square CSR `a` and tentative prolongation `tentative`.
///
/// # Errors
/// [`NativeError::Length`] when `a` is not square or `tentative` does not have one row per
/// row of `a`; [`NativeError::UnsortedRow`] when a row of `tentative` does not strictly
/// ascend; [`NativeError::IndexOverflow`] when the result's stored count does not fit
/// `I`; otherwise as [`galerkin::product`].
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.smoothed_prolongation`.
pub fn smoothed_prolongation<I: Index>(
    a: CsrRef<'_, I>,
    tentative: CsrRef<'_, I>,
    omega: f64,
    near_zero: f64,
) -> Result<Csr<I>, NativeError> {
    let n = a.n_rows();
    check("columns", n, a.n_cols())?;
    // Checks `tentative` has one row per row of `a` before its rows are read.
    let update = galerkin::product(a, tentative)?;
    let t = tentative.structure();
    if let Some(row) = (0..n).find(|&row| !t.row(row).is_sorted_by(|a, b| a < b)) {
        return Err(NativeError::UnsortedRow { row });
    }
    let update = update.as_ref();
    let u = update.structure();
    let capacity = u.col().len() + t.col().len();
    // The signed maximum of an unsigned width, as faer bounds stored counts.
    if capacity > I::MAX.zx() / 2 {
        return Err(NativeError::IndexOverflow);
    }
    let diagonal = csr_diagonal::of(a);
    let mut crow = Vec::with_capacity(n + 1);
    let mut col = Vec::with_capacity(capacity);
    let mut values = Vec::with_capacity(capacity);
    crow.push(I::truncate(0));
    for (row, d) in diagonal.into_iter().enumerate() {
        let scale = omega / if d.abs() > near_zero { d } else { 1.0 };
        merge_row(
            (t.row(row), &tentative.values()[t.range(row)]),
            (u.row(row), &update.values()[u.range(row)]),
            scale,
            &mut col,
            &mut values,
        );
        crow.push(I::truncate(col.len()));
    }
    Ok(Csr::trusted(tentative.n_cols(), crow, col, values))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::Order;

    #[test]
    fn smooths_a_path_and_keeps_the_union_pattern() {
        // A = 1-D Laplacian [[2, -1, 0], [-1, 2, -1], [0, -1, 2]], P0 = [[1], [1], [0]].
        let a = CsrRef::new(
            (3, 3),
            &[0_u32, 2, 5, 7],
            &[0, 1, 0, 1, 2, 1, 2],
            &[2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0],
            Order::Sorted,
        )
        .unwrap();
        let p0 = CsrRef::new(
            (3, 1),
            &[0_u32, 1, 2, 2],
            &[0, 0],
            &[1.0, 1.0],
            Order::Sorted,
        )
        .unwrap();

        let (crow, col, values) = smoothed_prolongation(a, p0, 0.5, 1e-14)
            .unwrap()
            .into_parts();

        // A P0 = [1, 1, -1]; scale 0.5 / 2 = 0.25: P = [1 - 0.25, 1 - 0.25, 0.25].
        assert_eq!(crow, vec![0, 1, 2, 3]);
        assert_eq!(col, vec![0, 0, 0]);
        assert_eq!(values, vec![0.75, 0.75, 0.25]);
    }

    #[test]
    fn a_missing_diagonal_scales_by_omega() {
        // A = [[0, 1], [1, 0]] stores no diagonal: d = 0 reads as 1.
        let a = CsrRef::new((2, 2), &[0_u32, 1, 2], &[1, 0], &[1.0, 1.0], Order::Sorted).unwrap();
        let p0 = CsrRef::new((2, 2), &[0_u32, 1, 2], &[0, 1], &[1.0, 1.0], Order::Sorted).unwrap();

        let (_, col, values) = smoothed_prolongation(a, p0, 0.5, 1e-14)
            .unwrap()
            .into_parts();

        assert_eq!(col, vec![0, 1, 0, 1]);
        assert_eq!(values, vec![1.0, -0.5, -0.5, 1.0]);
    }

    #[test]
    fn rejects_an_unsorted_tentative_row() {
        let a = CsrRef::new((1, 1), &[0_u32, 1], &[0], &[1.0], Order::Sorted).unwrap();
        let p0 = CsrRef::new((1, 2), &[0_u32, 2], &[1, 0], &[1.0, 1.0], Order::Any).unwrap();

        assert_eq!(
            smoothed_prolongation(a, p0, 0.5, 1e-14).map(|_| ()),
            Err(NativeError::UnsortedRow { row: 0 })
        );
    }
}
