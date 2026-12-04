#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use super::coarse::SUBSTITUTION_BLOCK;
use super::*;
use crate::csr::{Csr, Order};
use crate::gauss_seidel::{AtomicScratch, GaussSeidel, Sweep};
use crate::par::{DOT_CHUNK, dense_dot, dot, norm};
use crate::testing::{bits, on_pool};
use std::sync::Arc;
use testing::Dense;

const TOL: f64 = 1e-14;
// A = tridiag(-1, 2, -1) on 4 rows; P aggregates pairs, R = P^T.
const CROW: [u32; 5] = [0, 2, 5, 8, 10];
const COL: [u32; 10] = [0, 1, 0, 1, 2, 1, 2, 3, 2, 3];
const VALUES: [f64; 10] = [2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0];

fn gauss_seidel() -> GaussSeidel<u32> {
    GaussSeidel::new(4, &CROW, &COL, &VALUES, TOL).unwrap()
}

fn csr(shape: (usize, usize), crow: &[u32], col: &[u32], values: &[f64]) -> Csr {
    Csr::new(shape, crow, col, values, Order::Any).unwrap()
}

fn transfers() -> (Csr, Csr) {
    (
        csr((4, 2), &[0, 1, 2, 3, 4], &[0, 0, 1, 1], &[1.0; 4]),
        csr((2, 4), &[0, 2, 4], &[0, 1, 2, 3], &[1.0; 4]),
    )
}

fn gauss_seidel_level(p: Csr, r: Csr) -> FineLevel {
    FineLevel::new(
        Smoother::GaussSeidel(gauss_seidel()),
        Transfer::Sparse { p, r },
    )
}

fn two_level(gamma: Gamma, n_pre: usize, n_post: usize) -> Hierarchy {
    let (p, r) = transfers();
    // R A P = [[2, -1], [-1, 2]]; getrf: no swap, L21 = -1/2, U = [[2, -1], [0, 3/2]].
    let lu = Lu::new(2, &[2.0, -1.0, -0.5, 1.5], &[1, 2]).unwrap();
    let level = gauss_seidel_level(p, r);
    Hierarchy::new(vec![level], Coarse::Lu(lu), gamma, n_pre, n_post).unwrap()
}

#[test]
fn coarse_lu_solves_the_galerkin_system() {
    let lu = Lu::new(2, &[2.0, -1.0, -0.5, 1.5], &[1, 2]).unwrap();
    let mut x = [0.0; 2];
    lu.solve_into(&[1.0, 1.0], &mut x);
    assert!((x[0] - 1.0).abs() < 1e-15 && (x[1] - 1.0).abs() < 1e-15);
}

#[test]
fn lu_replays_row_swaps() {
    // A = [[0, 1], [2, 3]]: getrf swaps rows 1 and 2, L21 = 0, U = [[2, 3], [0, 1]].
    let lu = Lu::new(2, &[2.0, 3.0, 0.0, 1.0], &[2, 2]).unwrap();
    // A x = [1, 5] has x = [1, 1].
    let mut x = [0.0; 2];
    lu.solve_into(&[1.0, 5.0], &mut x);
    assert!((x[0] - 1.0).abs() < 1e-15 && (x[1] - 1.0).abs() < 1e-15);
}

/// `getrs` as plain row dots over the `n`-wide factors, the substitution order
/// before the column blocks.
fn row_dot_solve(n: usize, factors: &[f64], pivots: &[i32], rhs: &[f64]) -> Vec<f64> {
    let mut b = rhs.to_vec();
    for (i, &p) in pivots.iter().enumerate() {
        b.swap(i, usize::try_from(p).unwrap() - 1);
    }
    for i in 0..n {
        b[i] -= crate::par::dense_dot(&factors[i * n..i * n + i], &b[..i]);
    }
    for i in (0..n).rev() {
        let row = &factors[i * n..(i + 1) * n];
        b[i] = (b[i] - crate::par::dense_dot(&row[i + 1..], &b[i + 1..])) / row[i];
    }
    b
}

#[test]
fn blocked_lu_matches_row_dots_and_is_bitwise_across_pools_and_columns() {
    // Three column blocks, the last one partial, and swaps reaching across blocks.
    let n = 2 * SUBSTITUTION_BLOCK + 37;
    let mut factors = crate::testing::seeded(n * n, 3);
    for (i, f) in factors.iter_mut().enumerate() {
        *f = if i / n == i % n {
            4.0 + *f
        } else {
            *f / n as f64
        };
    }
    let pivots: Vec<i32> = (0..n)
        .map(|i| i32::try_from((i * 7 + 3) % (n - i) + i + 1).unwrap())
        .collect();
    let lu = Lu::new(n, &factors, &pivots).unwrap();
    let rhs = crate::testing::seeded(n, 4);
    let want = row_dot_solve(n, &factors, &pivots, &rhs);
    let solve = |threads| {
        on_pool(threads, || {
            let mut x = vec![0.0; n];
            lu.solve_into(&rhs, &mut x);
            x
        })
    };
    let got = solve(1);
    let error = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f64::max);
    assert!(error <= 1e-14 * want.iter().fold(0.0, |m: f64, w| m.max(w.abs())));
    for threads in [3, 7] {
        assert_eq!(bits(&solve(threads)), bits(&got), "{threads} threads");
    }
    for k in [3, 9] {
        let block: Vec<f64> = (0..n * k)
            .map(|e| rhs[e / k] * (1.0 + (e % k) as f64))
            .collect();
        let mut out = vec![0.0; n * k];
        on_pool(3, || lu.solve_block_into(&block, &mut out, k));
        for j in 0..k {
            let column: Vec<f64> = block.iter().skip(j).step_by(k).copied().collect();
            let mut one = vec![0.0; n];
            lu.solve_into(&column, &mut one);
            let got: Vec<f64> = out.iter().skip(j).step_by(k).copied().collect();
            assert_eq!(bits(&got), bits(&one), "k {k}, column {j}");
        }
    }
    // An empty block is a no-op, not a zero-width chunking panic.
    lu.solve_block_into(&[], &mut [], 0);
}

#[test]
fn v_cycle_without_smoothing_is_the_coarse_correction() {
    // x = P (R A P)^-1 R b with b = 1: R b = [2, 2], coarse solution [2, 2].
    let h = two_level(Gamma::V, 0, 0);
    assert_eq!(h.apply(&[1.0; 4]).unwrap(), vec![2.0; 4]);
}

#[test]
fn w_cycle_makes_two_corrections() {
    // Second correction: r = b - A [2,2,2,2] = [-1, 1, 1, -1], R r = [0, 0].
    let h = two_level(Gamma::W, 0, 0);
    assert_eq!(h.apply(&[1.0; 4]).unwrap(), vec![2.0; 4]);
}

#[test]
fn smoothed_cycle_matches_the_hand_assembled_one() {
    let hierarchy = two_level(Gamma::V, 1, 2);
    let rhs = [1.0, -2.0, 0.5, 3.0];
    let (gs, (p, r)) = (gauss_seidel(), transfers());
    let x = gs.smooth(&rhs, None, 1, None).unwrap();
    let ax = gs.matrix().mul(&x);
    let residual: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
    let mut correction = vec![0.0; 2];
    hierarchy
        .coarsest
        .solve_into(&r.as_ref().mul(&residual), &mut correction);
    let x: Vec<f64> = x
        .iter()
        .zip(p.as_ref().mul(&correction))
        .map(|(x, p)| x + p)
        .collect();
    let want = gs.smooth(&rhs, Some(&x), 2, None).unwrap();
    assert_eq!(hierarchy.apply(&rhs).unwrap(), want);
}

/// `PreparedJacobi.smooth_from_zero` (`x` `None`) or `.smooth`, in torch's operation
/// order: `x + scale * (rhs - A x)`, from zero first `scale * rhs`.
fn torch_jacobi(level: &Jacobi, rhs: &[f64], x: Option<&[f64]>, steps: usize) -> Vec<f64> {
    let (mut x, sweeps) = match (x, steps) {
        (Some(x), _) => (x.to_vec(), steps),
        (None, 0) => return vec![0.0; rhs.len()],
        (None, _) => (
            level.scale.iter().zip(rhs).map(|(s, b)| s * b).collect(),
            steps - 1,
        ),
    };
    for _ in 0..sweeps {
        let ax = level.a.as_ref().mul(&x);
        let scaled: Vec<f64> = rhs
            .iter()
            .zip(&ax)
            .zip(&level.scale)
            .map(|((b, a), s)| s * (b - a))
            .collect();
        x = x.iter().zip(&scaled).map(|(x, s)| x + s).collect();
    }
    x
}

#[test]
fn jacobi_smoothing_is_the_torch_sweep() {
    let jacobi = testing::jacobi(5);
    let rhs = [1.0, -2.0, 0.5, 3.0, 0.25];
    let start = [0.5, 0.0, -1.0, 2.0, 1.0];
    let mut residual = vec![f64::NAN; 5];
    for steps in 0..4 {
        let mut x = vec![f64::NAN; 5];
        jacobi.smooth(&rhs, &mut x, 1, Start::Zero, steps, &mut residual);
        assert_eq!(
            x,
            torch_jacobi(&jacobi, &rhs, None, steps),
            "{steps} from zero"
        );
        let mut x = start.to_vec();
        jacobi.smooth(&rhs, &mut x, 1, Start::Current, steps, &mut residual);
        assert_eq!(
            x,
            torch_jacobi(&jacobi, &rhs, Some(&start), steps),
            "{steps}"
        );
    }
}

/// Two nodes of two dofs: `D_I^+` row-major per node.
const BLOCK_INVERSE: [f64; 8] = [0.5, 0.25, -0.125, 0.75, 1.5, -0.5, 0.25, 0.125];

fn block_level() -> BlockGaussSeidel {
    BlockGaussSeidel::new(
        csr((4, 4), &CROW, &COL, &VALUES),
        BLOCK_INVERSE.to_vec(),
        2,
        gauss_seidel(),
    )
    .unwrap()
}

#[test]
fn block_smoother_rejects_a_zero_block_size() {
    assert!(matches!(
        BlockGaussSeidel::new(
            csr((4, 4), &CROW, &COL, &VALUES),
            BLOCK_INVERSE.to_vec(),
            0,
            gauss_seidel(),
        ),
        Err(NativeError::Empty { what: "block size" })
    ));
}

/// `D^+ rhs` by node, one column of the block at a time, then the plain sweeps.
fn scale_then_sweep(level: &BlockGaussSeidel, rhs: &[f64], k: usize, steps: usize) -> Vec<f64> {
    let mut scaled = vec![0.0; rhs.len()];
    for (node, inverse) in BLOCK_INVERSE.chunks(4).enumerate() {
        for i in 0..2 {
            for j in 0..k {
                scaled[(2 * node + i) * k + j] = (0..2)
                    .map(|c| inverse[2 * i + c] * rhs[(2 * node + c) * k + j])
                    .sum();
            }
        }
    }
    let mut x = vec![0.0; rhs.len()];
    let mut carried = vec![0.0; rhs.len()];
    level
        .sweeps
        .smooth_block_into(
            &scaled,
            &mut x,
            k,
            Start::Zero,
            steps,
            &mut carried,
            &mut AtomicScratch::new(),
        )
        .unwrap();
    x
}

#[test]
fn block_smoothing_is_the_scaled_right_hand_side_swept() {
    let level = block_level();
    for k in [1, 3] {
        let rhs = crate::testing::seeded(4 * k, 5);
        for steps in 1..4 {
            let mut x = vec![f64::NAN; 4 * k];
            let (mut scaled, mut carried) = (vec![f64::NAN; 4 * k], vec![f64::NAN; 4 * k]);
            level.smooth(
                &rhs,
                &mut x,
                k,
                Start::Zero,
                steps,
                &mut scaled,
                &mut carried,
                &mut AtomicScratch::new(),
            );
            assert_eq!(
                bits(&x),
                bits(&scale_then_sweep(&level, &rhs, k, steps)),
                "k = {k}, {steps} steps"
            );
        }
    }
}

#[test]
fn block_level_residual_is_on_the_level_matrix() {
    let (p, r) = transfers();
    let level = FineLevel::new(
        Smoother::BlockGaussSeidel(block_level()),
        Transfer::Sparse { p, r },
    );
    assert_eq!(level.n(), 4);
    let x = [1.0, 2.0, 3.0, 4.0];
    let mut residual = [0.0; 4];
    level.a().residual_into(&[0.0; 4], &x, &mut residual);
    assert_eq!(residual.to_vec(), vec![0.0, 0.0, 0.0, -5.0]);
}

#[test]
fn dense_transfer_applies_the_basis_and_its_transpose() {
    let (n, k) = (19, 1);
    let (c, phi) = testing::basis(n);
    let transfer = Transfer::Dense(DenseTransfer::new(n, c, phi.clone()).unwrap());
    assert_eq!(transfer.chain(n), Ok(c));
    let r = crate::testing::seeded(n, 3);
    let mut coarse = vec![f64::NAN; c];
    transfer.restrict(&r, &mut coarse, k);
    for (j, got) in coarse.iter().enumerate() {
        let want: f64 = (0..n).map(|i| phi[i * c + j] * r[i]).sum();
        assert!((got - want).abs() < TOL, "restrict row {j}");
    }
    let start = crate::testing::seeded(n, 4);
    let mut x = start.clone();
    transfer.prolongate_add(&coarse, &mut x, k);
    for (i, got) in x.iter().enumerate() {
        let pe: f64 = (0..c).map(|j| phi[i * c + j] * coarse[j]).sum();
        assert!((got - (start[i] + pe)).abs() < TOL, "prolongate row {i}");
    }
}

#[test]
fn jacobi_dense_cycle_matches_the_hand_assembled_one() {
    // tridiag(-1, 2, -1) on 16 rows, dense basis to 2 rows, coarse solve by inverse.
    let (n, c) = (16, 2);
    let (_, phi) = testing::basis(n);
    let a = crate::testing::laplacian(n);
    let ap: Vec<f64> = (0..c)
        .flat_map(|j| {
            a.as_ref()
                .mul(&(0..n).map(|i| phi[i * c + j]).collect::<Vec<_>>())
        })
        .collect();
    // Phi^T A Phi, then its 2 x 2 inverse.
    let g = |i: usize, j: usize| (0..n).map(|m| phi[m * c + i] * ap[j * n + m]).sum::<f64>();
    let det = g(0, 0) * g(1, 1) - g(0, 1) * g(1, 0);
    let inverse = [g(1, 1) / det, -g(0, 1) / det, -g(1, 0) / det, g(0, 0) / det];
    let level = testing::level(n, testing::Kind::JacobiDense);
    let h = Hierarchy::new(
        vec![level],
        Coarse::Inverse(Inverse::new(c, inverse.to_vec()).unwrap()),
        Gamma::V,
        2,
        2,
    )
    .unwrap();
    let jacobi = testing::jacobi(n);
    let rhs = crate::testing::seeded(n, 5);
    let x = torch_jacobi(&jacobi, &rhs, None, 2);
    let residual = a.as_ref().residual(&rhs, &x);
    let restricted: Vec<f64> = (0..c)
        .map(|j| (0..n).map(|i| phi[i * c + j] * residual[i]).sum())
        .collect();
    let e: Vec<f64> = (0..c)
        .map(|i| (0..c).map(|j| inverse[i * c + j] * restricted[j]).sum())
        .collect();
    let x: Vec<f64> = (0..n)
        .map(|i| x[i] + (0..c).map(|j| phi[i * c + j] * e[j]).sum::<f64>())
        .collect();
    let want = torch_jacobi(&jacobi, &rhs, Some(&x), 2);
    let got = h.apply(&rhs).unwrap();
    assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < TOL));
}

#[test]
fn rejects_jacobi_and_dense_transfer_shapes() {
    let rectangular = csr((2, 4), &[0, 2, 4], &[0, 1, 2, 3], &[1.0; 4]);
    assert!(matches!(
        Jacobi::new(rectangular, vec![1.0; 2]),
        Err(NativeError::Length {
            what: "jacobi matrix columns",
            ..
        })
    ));
    assert!(matches!(
        Jacobi::new(crate::testing::laplacian(4), vec![1.0; 3]),
        Err(NativeError::Length {
            what: "jacobi scale",
            ..
        })
    ));
    assert!(matches!(
        DenseTransfer::new(4, 2, vec![1.0; 7]),
        Err(NativeError::Length {
            what: "dense prolongation",
            ..
        })
    ));
    let (_, phi) = testing::basis(8);
    let level = FineLevel::new(
        Smoother::Jacobi(testing::jacobi(4)),
        Transfer::Dense(DenseTransfer::new(8, 1, phi).unwrap()),
    );
    let lu = Lu::new(1, &[1.0], &[1]).unwrap();
    assert_eq!(
        Hierarchy::new(vec![level], Coarse::Lu(lu), Gamma::V, 1, 1).err(),
        Some(NativeError::Length {
            what: "prolongation rows",
            expected: 4,
            got: 8
        })
    );
}

#[test]
fn coarse_inverse_matches_the_coarse_lu() {
    // (R A P)^-1 = [[2, -1], [-1, 2]]^-1 = [[2, 1], [1, 2]] / 3.
    let third = 1.0 / 3.0;
    let inverse = Inverse::new(2, vec![2.0 * third, third, third, 2.0 * third]).unwrap();
    let two_level_lu = two_level(Gamma::V, 1, 2);
    let (p, r) = transfers();
    let level = gauss_seidel_level(p, r);
    let with_inverse =
        Hierarchy::new(vec![level], Coarse::Inverse(inverse), Gamma::V, 1, 2).unwrap();
    let rhs = [1.0, -2.0, 0.5, 3.0];
    let (got, want) = (
        with_inverse.apply(&rhs).unwrap(),
        two_level_lu.apply(&rhs).unwrap(),
    );
    assert!(got.iter().zip(&want).all(|(g, w)| (g - w).abs() < 1e-14));
}

#[test]
fn rejects_levels_that_do_not_chain() {
    let p = csr((4, 1), &[0, 1, 2, 3, 4], &[0; 4], &[1.0; 4]);
    let r = csr((1, 4), &[0, 4], &[0, 1, 2, 3], &[1.0; 4]);
    let lu = Lu::new(2, &[1.0, 0.0, 0.0, 1.0], &[1, 2]).unwrap();
    let level = gauss_seidel_level(p, r);
    assert_eq!(
        Hierarchy::new(vec![level], Coarse::Lu(lu), Gamma::V, 1, 1).err(),
        Some(NativeError::Length {
            what: "coarsest matrix",
            expected: 1,
            got: 2
        })
    );
}

#[test]
fn rejects_out_of_range_pivots_and_coarse_shapes() {
    assert_eq!(
        Lu::new(1, &[1.0], &[0]).err(),
        Some(NativeError::Pivot { position: 0 })
    );
    assert_eq!(
        Lu::new(usize::MAX, &[], &[]).err(),
        Some(NativeError::Length {
            what: "coarse lu",
            expected: usize::MAX,
            got: 0
        })
    );
    assert_eq!(
        Inverse::new(2, vec![1.0; 3]).err(),
        Some(NativeError::Length {
            what: "coarse inverse",
            expected: 4,
            got: 3
        })
    );
}

/// The allocating cycle as it was before workspaces: the oracle `apply_into` must
/// reproduce bitwise.
fn reference_cycle(h: &Hierarchy, depth: usize, rhs: &[f64]) -> Vec<f64> {
    let Some(level) = h.fine.get(depth) else {
        return match &h.coarsest {
            Coarse::Lu(lu) => {
                let mut b = vec![0.0; lu.n];
                lu.solve_into(rhs, &mut b);
                b
            }
            Coarse::Inverse(inverse) => (0..inverse.0.rows)
                .map(|i| dense_dot(inverse.0.row(i), rhs))
                .collect(),
        };
    };
    let smooth = |x: Option<&[f64]>, steps| match &level.smoother {
        Smoother::GaussSeidel(gs) => gs.smooth(rhs, x, steps, None).unwrap(),
        Smoother::ForwardBackwardGaussSeidel(gs) => {
            let (direction, start, mut out) = match x {
                None => (Sweep::Forward, Start::Zero, vec![0.0; rhs.len()]),
                Some(x) => (Sweep::Backward, Start::Current, x.to_vec()),
            };
            gs.sweep_into(
                direction,
                rhs,
                &mut out,
                start,
                steps,
                &mut vec![0.0; rhs.len()],
                &mut AtomicScratch::new(),
            )
            .unwrap();
            out
        }
        Smoother::Jacobi(jacobi) => torch_jacobi(jacobi, rhs, x, steps),
        Smoother::BlockGaussSeidel(block) => {
            let mut scaled = vec![0.0; rhs.len()];
            block.scale(rhs, 1, &mut scaled);
            block.sweeps.smooth(&scaled, x, steps, None).unwrap()
        }
    };
    let mut x = smooth(None, h.n_pre);
    let coarse_solve = |rhs: &[f64]| match h.gamma {
        Gamma::K { threshold } if depth + 1 < h.fine.len() => {
            reference_inner_krylov(h, threshold, depth + 1, rhs)
        }
        Gamma::V | Gamma::W | Gamma::K { .. } => reference_cycle(h, depth + 1, rhs),
    };
    for _ in 0..h.gamma.corrections() {
        let residual = level.a().residual(rhs, &x);
        let coarse = match &level.transfer {
            Transfer::Sparse { p, r } => {
                let coarse = coarse_solve(&r.as_ref().mul(&residual));
                p.as_ref().mul(&coarse)
            }
            Transfer::Dense(dense) => {
                let restricted: Vec<f64> = (0..dense.phi_t.rows)
                    .map(|j| dense_dot(dense.phi_t.row(j), &residual))
                    .collect();
                let coarse = coarse_solve(&restricted);
                (0..dense.phi.rows)
                    .map(|i| dense_dot(dense.phi.row(i), &coarse))
                    .collect()
            }
        };
        for (xi, pe) in x.iter_mut().zip(coarse) {
            *xi += pe;
        }
    }
    smooth(Some(&x), h.n_post)
}

/// The torch `KCycle._inner_krylov` with allocating vectors: the oracle of the fused
/// inner steps.
fn reference_inner_krylov(h: &Hierarchy, threshold: f64, depth: usize, rhs: &[f64]) -> Vec<f64> {
    let a = h.fine[depth].a();
    let scaled = |s: f64, v: &[f64]| v.iter().map(|v| s * v).collect::<Vec<_>>();
    let c = reference_cycle(h, depth, rhs);
    let v = a.mul(&c);
    let (rho1, alpha1) = (dot(&c, &v), dot(&c, rhs));
    let step_v = scaled(alpha1 / rho1, &v);
    let tilde: Vec<f64> = rhs.iter().zip(&step_v).map(|(b, sv)| b - sv).collect();
    if norm(&tilde) <= threshold * norm(rhs) {
        return scaled(alpha1 / rho1, &c);
    }
    let d = reference_cycle(h, depth, &tilde);
    let w = a.mul(&d);
    let (gamma, beta, alpha2) = (dot(&d, &v), dot(&d, &w), dot(&d, &tilde));
    let rho2 = beta - gamma * gamma / rho1;
    let along_c = scaled(alpha1 / rho1 - gamma * alpha2 / (rho1 * rho2), &c);
    let along_d = scaled(alpha2 / rho2, &d);
    along_c.iter().zip(&along_d).map(|(x, y)| x + y).collect()
}

/// Every combination of smoother and transfer, on hierarchies whose dense basis sits
/// on the middle level (a finest dense basis of `3 * DOT_CHUNK` rows is 150 MB).
const CASES: [(Gamma, Dense, [testing::Kind; 2]); 9] = [
    (Gamma::V, Dense::Lu, [testing::Kind::GaussSeidelSparse; 2]),
    (
        Gamma::K { threshold: 0.25 },
        Dense::Lu,
        [testing::Kind::GaussSeidelSparse; 2],
    ),
    // Every inner solve takes both steps, then stops after one.
    (
        Gamma::K { threshold: 0.0 },
        Dense::Inverse,
        [testing::Kind::JacobiSparse, testing::Kind::JacobiDense],
    ),
    (
        Gamma::K { threshold: 1e6 },
        Dense::Lu,
        [
            testing::Kind::JacobiSparse,
            testing::Kind::GaussSeidelSparse,
        ],
    ),
    (
        Gamma::W,
        Dense::Inverse,
        [testing::Kind::GaussSeidelSparse; 2],
    ),
    (
        Gamma::W,
        Dense::Inverse,
        [testing::Kind::JacobiSparse, testing::Kind::JacobiDense],
    ),
    (
        Gamma::V,
        Dense::Lu,
        [testing::Kind::JacobiSparse, testing::Kind::GaussSeidelDense],
    ),
    (
        Gamma::W,
        Dense::Lu,
        [
            testing::Kind::ForwardBackwardSparse,
            testing::Kind::GaussSeidelSparse,
        ],
    ),
    (
        Gamma::K { threshold: 0.25 },
        Dense::Inverse,
        [testing::Kind::ForwardBackwardSparse; 2],
    ),
];

#[test]
fn workspace_cycles_equal_the_allocating_cycle_bitwise() {
    let n = 3 * DOT_CHUNK + 5;
    let rhs: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 - 50.0).collect();
    for (gamma, dense, kinds) in CASES {
        let h = testing::three_level_of(n, gamma, dense, kinds);
        let want = bits(&reference_cycle(&h, 0, &rhs));
        let mut work = h.workspace();
        for threads in [1, 3, 7] {
            let got = on_pool(threads, || {
                let mut out = vec![f64::NAN; n];
                // Twice through one workspace: a stale workspace must not leak in.
                h.apply_into(&mut work, &rhs, &mut out).unwrap();
                h.apply_into(&mut work, &rhs, &mut out).unwrap();
                out
            });
            assert_eq!(bits(&got), want, "{gamma:?}, {kinds:?}, {threads} threads");
        }
        assert_eq!(bits(&h.apply(&rhs).unwrap()), want);
    }
}

#[test]
fn block_cycle_columns_equal_one_column_cycles_bitwise() {
    let n = 3 * DOT_CHUNK + 5;
    for (gamma, dense, kinds) in CASES {
        let h = testing::three_level_of(n, gamma, dense, kinds);
        for k in [1, 2, 8, 9, 16] {
            let rhs = crate::testing::seeded(n * k, 11);
            let want: Vec<Vec<u64>> = (0..k)
                .map(|j| {
                    let column: Vec<f64> = rhs.iter().skip(j).step_by(k).copied().collect();
                    bits(&h.apply(&column).unwrap())
                })
                .collect();
            let mut work = h.block_workspace(k);
            for threads in [1, 3, 7] {
                let got = on_pool(threads, || {
                    let mut out = vec![f64::NAN; n * k];
                    // Twice through one workspace: a stale workspace must not leak in.
                    h.apply_block_into(&mut work, &rhs, &mut out, k).unwrap();
                    h.apply_block_into(&mut work, &rhs, &mut out, k).unwrap();
                    out
                });
                for (j, want) in want.iter().enumerate() {
                    let column: Vec<f64> = got.iter().skip(j).step_by(k).copied().collect();
                    assert_eq!(
                        &bits(&column),
                        want,
                        "{gamma:?}, {kinds:?}, k {k}, column {j}, {threads} threads"
                    );
                }
            }
        }
    }
}

#[test]
fn nested_k_cycles_equal_the_allocating_cycle_bitwise() {
    let n = 3 * DOT_CHUNK + 5;
    let rhs = crate::testing::seeded(n, 14);
    let kinds = [testing::Kind::GaussSeidelSparse; 3];
    let mut results = Vec::new();
    for threshold in [0.0, 0.25, 1e6] {
        let h = testing::hierarchy_of(n, Gamma::K { threshold }, Dense::Lu, &kinds);
        let want = bits(&reference_cycle(&h, 0, &rhs));
        let mut work = h.workspace();
        for threads in [1, 3, 7] {
            let got = on_pool(threads, || {
                let mut out = vec![f64::NAN; n];
                h.apply_into(&mut work, &rhs, &mut out).unwrap();
                h.apply_into(&mut work, &rhs, &mut out).unwrap();
                out
            });
            assert_eq!(bits(&got), want, "threshold {threshold}, {threads} threads");
        }
        results.push(want);
    }
    let v = testing::hierarchy_of(n, Gamma::V, Dense::Lu, &kinds);
    results.push(bits(&v.apply(&rhs).unwrap()));
    // Two steps (threshold 0), one step (1e6) and the V-cycle's plain coarse correction
    // differ, so both branches of the inner solve ran.
    let [two, _, one, v] = &results[..] else {
        unreachable!("three thresholds and the V-cycle")
    };
    assert!(two != one && one != v && two != v);
}

#[test]
fn rejects_a_v_cycle_workspace_for_a_k_cycle() {
    let n = 64;
    let k_cycle = testing::three_level(n, Gamma::K { threshold: 0.25 }, Dense::Lu);
    let v_cycle = testing::three_level(n, Gamma::V, Dense::Lu);
    let mut out = vec![0.0; n];
    assert_eq!(
        k_cycle.apply_into(&mut v_cycle.workspace(), &vec![1.0; n], &mut out),
        Err(NativeError::Length {
            what: "workspace K-cycle scratch",
            expected: 1,
            got: 0
        })
    );
    assert!(matches!(
        k_cycle.apply_block_into(
            &mut k_cycle.workspace(),
            &vec![1.0; 2 * n],
            &mut [0.0; 128],
            2
        ),
        Err(NativeError::Length {
            what: "workspace columns",
            ..
        })
    ));
}

#[test]
fn block_cycle_rejects_a_workspace_of_another_width() {
    let h = two_level(Gamma::V, 1, 1);
    let mut out = [0.0; 8];
    assert_eq!(
        h.apply_block_into(&mut h.block_workspace(3), &[1.0; 8], &mut out, 2),
        Err(NativeError::Length {
            what: "workspace columns",
            expected: 2,
            got: 3
        })
    );
    assert!(matches!(
        h.apply_block(&[1.0; 7], 2),
        Err(NativeError::Length { what: "rhs", .. })
    ));
}

#[test]
fn rejects_another_hierarchys_workspace() {
    let h = two_level(Gamma::V, 1, 1);
    let other = testing::three_level(64, Gamma::V, Dense::Lu);
    let mut out = [0.0; 4];
    assert_eq!(
        h.apply_into(&mut other.workspace(), &[1.0; 4], &mut out),
        Err(NativeError::Length {
            what: "workspace levels",
            expected: 1,
            got: 2
        })
    );
    let mut short = [0.0; 3];
    assert!(matches!(
        h.apply_into(&mut h.workspace(), &[1.0; 4], &mut short),
        Err(NativeError::Length { what: "out", .. })
    ));
}

/// The torch composite literally: `x = x + cycle_j(rhs - A x)` from `x = 0`, the first
/// product included, through allocating applies.
fn reference_composite(c: &Composite, rhs: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; rhs.len()];
    for &j in std::iter::once(&c.first).chain(&c.rest) {
        let correction = c.components[j]
            .apply(&c.a.as_ref().residual(rhs, &x))
            .unwrap();
        x = x.iter().zip(&correction).map(|(x, e)| x + e).collect();
    }
    x
}

#[test]
fn composite_equals_the_unfused_composite_bitwise() {
    let n = 3 * DOT_CHUNK + 5;
    let c = testing::composite(n);
    let rhs = crate::testing::seeded(n, 12);
    let want = bits(&reference_composite(&c, &rhs));
    let mut work = c.workspace();
    for threads in [1, 3, 7] {
        let got = on_pool(threads, || {
            let mut out = vec![f64::NAN; n];
            // Twice through one workspace: a stale workspace must not leak in.
            c.apply_into(&mut work, &rhs, &mut out).unwrap();
            c.apply_into(&mut work, &rhs, &mut out).unwrap();
            out
        });
        assert_eq!(bits(&got), want, "{threads} threads");
    }
}

#[test]
fn composite_block_columns_equal_one_column_applies_bitwise() {
    let n = 3 * DOT_CHUNK + 5;
    let c = testing::composite(n);
    for k in [1, 3, 9] {
        let rhs = crate::testing::seeded(n * k, 13);
        let want: Vec<Vec<u64>> = (0..k)
            .map(|j| {
                let column: Vec<f64> = rhs.iter().skip(j).step_by(k).copied().collect();
                bits(&c.apply_block(&column, 1).unwrap())
            })
            .collect();
        let mut work = c.block_workspace(k);
        for threads in [1, 3, 7] {
            let got = on_pool(threads, || {
                let mut out = vec![f64::NAN; n * k];
                c.apply_block_into(&mut work, &rhs, &mut out, k).unwrap();
                out
            });
            for (j, want) in want.iter().enumerate() {
                let column: Vec<f64> = got.iter().skip(j).step_by(k).copied().collect();
                assert_eq!(&bits(&column), want, "k {k}, column {j}, {threads} threads");
            }
        }
    }
}

#[test]
fn composite_rejects_bad_orders_sizes_and_workspaces() {
    let component = || Arc::new(testing::three_level(64, Gamma::V, Dense::Lu));
    let a = || crate::testing::laplacian(64);
    for (order, position) in [(&[][..], 0), (&[0, 1][..], 1)] {
        assert!(matches!(
            Composite::new(a(), vec![component()], order),
            Err(NativeError::CompositeOrder { position: p }) if p == position
        ));
    }
    assert!(matches!(
        Composite::new(crate::testing::laplacian(65), vec![component()], &[0]),
        Err(NativeError::Length {
            what: "composite component rows",
            ..
        })
    ));
    let c = Composite::new(a(), vec![component()], &[0, 0]).unwrap();
    let mut out = [0.0; 64];
    assert!(matches!(
        c.apply_into(&mut c.block_workspace(2), &[1.0; 64], &mut out),
        Err(NativeError::Length {
            what: "workspace rows",
            ..
        })
    ));
    assert!(matches!(
        c.apply_into(&mut c.workspace(), &[1.0; 63], &mut out),
        Err(NativeError::Length { what: "rhs", .. })
    ));
}

#[test]
fn rejects_a_short_rhs() {
    assert_eq!(
        two_level(Gamma::V, 1, 1).apply(&[1.0; 3]),
        Err(NativeError::Length {
            what: "rhs",
            expected: 4,
            got: 3
        })
    );
}

fn basis(n: usize, c: usize) -> Vec<f64> {
    (0..n * c)
        .map(|i| (i as f64).sin() + 1.0 / (1.0 + i as f64))
        .collect()
}

#[test]
fn dense_transfer_stores_phi_and_its_transpose_bitwise() {
    for (n, c) in [(37, 5), (9, 1), (130, 3), (0, 4), (4, 0)] {
        let phi = basis(n, c);
        let dense = DenseTransfer::new(n, c, phi.clone()).unwrap();
        let reference: Vec<f64> = (0..c)
            .flat_map(|j| (0..n).map(move |i| (i, j)))
            .map(|(i, j)| phi[i * c + j])
            .collect();
        assert_eq!(bits(&dense.phi.values), bits(&phi));
        assert_eq!(bits(&dense.phi_t.values), bits(&reference));
    }
}

#[test]
fn dense_transfer_rejects_a_wrong_length_basis() {
    assert!(DenseTransfer::new(4, 3, vec![0.0; 11]).is_err());
}
