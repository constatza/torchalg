#![allow(clippy::cast_precision_loss)]

use super::*;
use crate::csr::{Csr, Order};
use crate::gauss_seidel::{GaussSeidel, NaturalGaussSeidel};
use std::sync::Arc;

/// The Gauss-Seidel smoother of `tridiag(-1, 2, -1)` of size `n`.
fn laplacian(n: usize) -> GaussSeidel<u32> {
    let (crow, col, values) = crate::testing::laplacian(n).into_parts();
    GaussSeidel::new(n, crow, col, &values, 1e-14).unwrap()
}

/// Weighted Jacobi with `omega = 2 / 3` on `tridiag(-1, 2, -1)` of size `n`.
pub(crate) fn jacobi(n: usize) -> Jacobi {
    Jacobi::new(crate::testing::laplacian(n), &vec![1.0 / 3.0; n]).unwrap()
}

/// Prolongation and restriction aggregating runs of 8 rows.
fn transfers(n: usize) -> (Csr, Csr) {
    let coarse = n.div_ceil(8);
    let index = |i: usize| u32::try_from(i).unwrap();
    let crow: Vec<u32> = (0..=n).map(index).collect();
    let to_coarse: Vec<u32> = (0..n).map(|i| index(i / 8)).collect();
    let p = Csr::new((n, coarse), &crow, &to_coarse, &vec![1.0; n], Order::Any).unwrap();
    let r_crow: Vec<u32> = (0..=coarse).map(|j| index((8 * j).min(n))).collect();
    let r_col: Vec<u32> = (0..n).map(index).collect();
    let r = Csr::new((coarse, n), &r_crow, &r_col, &vec![0.125; n], Order::Any).unwrap();
    (p, r)
}

/// A dense `n x ceil(n / 8)` basis: the runs-of-8 aggregates plus a small fill.
pub(crate) fn basis(n: usize) -> (usize, Vec<f64>) {
    let c = n.div_ceil(8);
    let phi = (0..n * c)
        .map(|at| {
            let (i, j) = (at / c, at % c);
            f64::from(u8::from(i / 8 == j)) + 0.01 * ((i + 3 * j) % 7) as f64
        })
        .collect();
    (c, phi)
}

/// The smoother and transfer kind of one fine level.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    /// Gauss-Seidel with the sparse runs-of-8 transfers.
    GaussSeidelSparse,
    /// Weighted Jacobi with the sparse runs-of-8 transfers.
    JacobiSparse,
    /// Gauss-Seidel with the dense [`basis`].
    GaussSeidelDense,
    /// Weighted Jacobi with the dense [`basis`].
    JacobiDense,
    /// Forward/backward Gauss-Seidel with the sparse runs-of-8 transfers.
    ForwardBackwardSparse,
}

/// One fine level of `n` rows of `kind`.
pub(crate) fn level(n: usize, kind: Kind) -> FineLevel {
    let sparse = || {
        let (p, r) = transfers(n);
        Transfer::Sparse { p, r }
    };
    let dense = || {
        let (c, phi) = basis(n);
        Transfer::Dense(DenseTransfer::new(n, c, &phi).unwrap())
    };
    let (smoother, transfer) = match kind {
        Kind::GaussSeidelSparse => (Smoother::GaussSeidel(laplacian(n)), sparse()),
        Kind::JacobiSparse => (Smoother::Jacobi(jacobi(n)), sparse()),
        Kind::GaussSeidelDense => (Smoother::GaussSeidel(laplacian(n)), dense()),
        Kind::JacobiDense => (Smoother::Jacobi(jacobi(n)), dense()),
        Kind::ForwardBackwardSparse => {
            let (crow, col, values) = crate::testing::laplacian(n).into_parts();
            let gs = NaturalGaussSeidel::new(n, crow, col, &values, 1e-14).unwrap();
            (Smoother::ForwardBackwardGaussSeidel(gs), sparse())
        }
    };
    FineLevel::new(smoother, transfer)
}

/// The dense coarsest solve of [`three_level`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum Dense {
    /// LU factors with row swaps.
    Lu,
    /// An explicit inverse.
    Inverse,
}

/// Two Gauss-Seidel levels of `n` and `ceil(n / 8)` rows over a dense coarsest level
/// of `ceil(n / 64)`, solved as `dense` says.
pub(crate) fn three_level(n: usize, gamma: Gamma, dense_solve: Dense) -> Hierarchy {
    three_level_of(n, gamma, dense_solve, [Kind::GaussSeidelSparse; 2])
}

/// [`three_level`] with the two fine levels of `kinds`.
pub(crate) fn three_level_of(
    n: usize,
    gamma: Gamma,
    dense_solve: Dense,
    kinds: [Kind; 2],
) -> Hierarchy {
    hierarchy_of(n, gamma, dense_solve, &kinds)
}

/// Fine levels of `kinds`, of `n` rows and each next one `ceil(m / 8)` of the last `m`, over
/// the dense coarsest level below them, solved as `dense_solve` says.
pub(crate) fn hierarchy_of(
    n: usize,
    gamma: Gamma,
    dense_solve: Dense,
    kinds: &[Kind],
) -> Hierarchy {
    let sizes: Vec<usize> = std::iter::successors(Some(n), |m| Some(m.div_ceil(8)))
        .take(kinds.len() + 1)
        .collect();
    let nc = sizes[kinds.len()];
    let dense: Vec<f64> = (0..nc * nc)
        .map(|k| match (k / nc, k % nc) {
            (i, j) if i == j => 2.0 + (i % 5) as f64,
            (i, j) => 0.1 * ((i + 2 * j) % 3) as f64 - 0.1,
        })
        .collect();
    let coarsest = match dense_solve {
        Dense::Lu => {
            let pivots: Vec<i32> = (0..nc)
                .map(|i| i32::try_from(if i % 2 == 0 { (i + 2).min(nc) } else { i + 1 }).unwrap())
                .collect();
            Coarse::Lu(Lu::new(nc, &dense, &pivots).unwrap())
        }
        Dense::Inverse => Coarse::Inverse(Inverse::new(nc, &dense).unwrap()),
    };
    let levels = sizes
        .iter()
        .zip(kinds)
        .map(|(&size, &kind)| level(size, kind))
        .collect();
    Hierarchy::new(levels, coarsest, gamma, 1, 2).unwrap()
}

/// A symmetrized composite `B_0, B_1, B_0` over `tridiag(-1, 2, -1)` of size `n`: a
/// Gauss-Seidel V-cycle with the coarse LU and a W-cycle with the inverse, so that PCG
/// still converges on it.
pub(crate) fn composite(n: usize) -> Composite {
    let components = vec![
        Arc::new(three_level(n, Gamma::V, Dense::Lu)),
        Arc::new(three_level(n, Gamma::W, Dense::Inverse)),
    ];
    Composite::new(crate::testing::laplacian(n), components, &[0, 1, 0]).unwrap()
}
