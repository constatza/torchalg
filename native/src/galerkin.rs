//! Sparse × sparse products of AMG setup: `A P` and the Galerkin coarse operator `Pᵀ A P`.
//!
//! faer multiplies column-major matrices, and a CSR matrix's arrays read as CSC are its
//! transpose, so the CSR product `C = A B` runs as the CSC product `Cᵀ = Bᵀ Aᵀ` with no
//! copy. faer builds each column of `Cᵀ`, a row of `C`, by Gustavson's method: for each
//! stored `a_ik` in storage order it adds `b_kj a_ik` onto a zeroed accumulator. That is
//! the order torch's CPU sparse products sum in, on columns sorted ascending, so the
//! values match torch's bit for bit whenever the operands' rows are sorted. faer sorts
//! each output row's columns and keeps entries that cancel to zero, as torch does.
//! `Par::Seq`: rows are independent, but faer's parallel split needs its rayon feature,
//! which stays off (one pool, `crate::par`).
//!
//! # References
//!
//! - Gustavson, F. G. (1978). Two fast algorithms for sparse matrices: multiplication
//!   and permuted transposition. *ACM Transactions on Mathematical Software*, 4(3),
//!   250-269. The row-by-row sparse product into a dense accumulator.
#![forbid(unsafe_code)]

use crate::csr::{Csr, CsrRef, check, faer_shape};
use crate::error::NativeError;
use faer::sparse::linalg::matmul::sparse_sparse_matmul;
use faer::sparse::{
    FaerError, SparseColMat, SparseColMatRef, SparseRowMatRef, SymbolicSparseRowMatRef,
};
use faer::{Index, Par};

/// A validated CSR matrix as a faer row-major view; columns may come in any order.
fn view<I: Index>(a: CsrRef<'_, I>) -> Result<SparseRowMatRef<'_, I, f64>, NativeError> {
    let shape = (a.n_rows(), a.n_cols());
    faer_shape::<I>(shape)?;
    let structure = a.structure();
    // Cannot panic: `a` passed `validate` and `faer_shape`, which is all faer asserts.
    let symbolic = SymbolicSparseRowMatRef::new_unsorted_checked(
        shape.0,
        shape.1,
        structure.crow(),
        None,
        structure.col(),
    );
    Ok(SparseRowMatRef::new(symbolic, a.values()))
}

fn faer_error(what: &'static str) -> impl FnOnce(FaerError) -> NativeError {
    move |e| match e {
        FaerError::IndexOverflow => NativeError::IndexOverflow,
        _ => NativeError::Allocation { what },
    }
}

/// The CSC product `lhs rhs` returned as the CSR arrays of its transpose: with `lhs = Bᵀ`
/// and `rhs = Aᵀ` that is the CSR product `A B`.
fn transposed_product<I: Index>(
    lhs: SparseColMatRef<'_, I, f64>,
    rhs: SparseColMatRef<'_, I, f64>,
) -> Result<Csr<I>, NativeError> {
    let product: SparseColMat<I, f64> =
        sparse_sparse_matmul(lhs, rhs, 1.0, Par::Seq).map_err(faer_error("sparse product"))?;
    let (symbolic, values) = product.into_parts();
    let (n_cols, _, crow, col_nnz, col) = symbolic.into_parts();
    // faer's product builds its column pointer without per-column counts.
    debug_assert!(col_nnz.is_none());
    Ok(Csr::trusted(n_cols, crow, col, values))
}

/// `A B` of CSR operands, as CSR with ascending columns.
///
/// # Errors
/// [`NativeError::Length`] when `a`'s columns do not match `b`'s rows;
/// [`NativeError::Dimension`] when a dimension does not fit `I`; [`NativeError::IndexOverflow`]
/// or [`NativeError::Allocation`] when the product does not fit.
pub fn product<I: Index>(a: CsrRef<'_, I>, b: CsrRef<'_, I>) -> Result<Csr<I>, NativeError> {
    check("rows of the right operand", a.n_cols(), b.n_rows())?;
    transposed_product(view(b)?.transpose(), view(a)?.transpose())
}

/// The Galerkin coarse operator `Pᵀ (A P)` of CSR operands, as CSR with ascending columns.
///
/// Row `i` sums `p_ji (A P)_j` over the rows `j` of `P`'s column `i` in ascending order,
/// the order torch's product with the coalesced `Pᵀ` takes.
///
/// # Errors
/// As [`product`], and [`NativeError::Length`] when `a` is not square.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.galerkin`.
pub fn galerkin<I: Index>(a: CsrRef<'_, I>, p: CsrRef<'_, I>) -> Result<Csr<I>, NativeError> {
    check("columns", a.n_rows(), a.n_cols())?;
    let ap = product(a, p)?;
    // P column-major: each column's rows ascending, duplicates merged as torch coalesces.
    let p_by_column = view(p)?
        .to_col_major()
        .map_err(faer_error("prolongation transpose"))?;
    transposed_product(view(ap.as_ref())?.transpose(), p_by_column.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::Order;

    fn dense(a: &Csr<u32>, n_cols: usize) -> Vec<Vec<f64>> {
        let a = a.as_ref();
        let s = a.structure();
        (0..a.n_rows())
            .map(|row| {
                let mut out = vec![0.0; n_cols];
                for (c, v) in s.row(row).iter().zip(&a.values()[s.range(row)]) {
                    out[*c as usize] += v;
                }
                out
            })
            .collect()
    }

    #[test]
    fn product_matches_dense_and_sorts_columns() {
        // A = [[2, -1, 0], [-1, 2, -1], [0, -1, 2]] with row 1 stored out of order.
        let (crow, col, val) = (
            [0_u32, 2, 5, 7],
            [0_u32, 1, 2, 0, 1, 1, 2],
            [2.0, -1.0, -1.0, -1.0, 2.0, -1.0, 2.0],
        );
        let a = CsrRef::new((3, 3), &crow, &col, &val, Order::Any).unwrap();
        // P = [[1, 0], [1, 0], [0, 1]]
        let p = CsrRef::new(
            (3, 2),
            &[0_u32, 1, 2, 3],
            &[0, 0, 1],
            &[1.0, 1.0, 1.0],
            Order::Any,
        )
        .unwrap();

        let ap = product(a, p).unwrap();

        assert_eq!(
            dense(&ap, 2),
            vec![vec![1.0, 0.0], vec![1.0, -1.0], vec![-1.0, 2.0]]
        );
        let (crow, col, _) = ap.into_parts();
        assert_eq!(crow, vec![0, 1, 3, 5]);
        assert_eq!(col, vec![0, 0, 1, 0, 1]);
    }

    #[test]
    fn galerkin_keeps_cancelled_entries() {
        // A = [[1, 1], [1, 1]], P = I: P^T A P = A; then P = [[1], [-1]] cancels to [[0]].
        let a = CsrRef::new((2, 2), &[0_u32, 2, 4], &[0, 1, 0, 1], &[1.0; 4], Order::Any).unwrap();
        let p = CsrRef::new((2, 1), &[0_u32, 1, 2], &[0, 0], &[1.0, -1.0], Order::Any).unwrap();

        let (crow, col, values) = galerkin(a, p).unwrap().into_parts();

        assert_eq!((crow, col, values), (vec![0, 1], vec![0], vec![0.0]));
    }

    #[test]
    fn product_rejects_mismatched_operands() {
        let a = CsrRef::new((1, 2), &[0_u32, 0], &[], &[], Order::Any).unwrap();
        let b = CsrRef::new((3, 1), &[0_u32, 0, 0, 0], &[], &[], Order::Any).unwrap();

        assert!(matches!(product(a, b), Err(NativeError::Length { .. })));
    }
}
