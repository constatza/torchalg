//! The Krylov loop of the restarted Arnoldi spectral-radius estimate.
//!
//! A literal port of the torch loop in `torchalg.utils.spectral._torch_krylov` with
//! modified Gram-Schmidt: per step one product `w = A v_j`, then for each basis vector in
//! order one dot `h_ij = (v_i, w)` and one update `w = w - h_ij v_i`, then
//! `h_{j+1,j} = ||w||` and `v_{j+1} = w / ||w||` (`w` unscaled when the norm is zero).
//! The sequential projection order is what makes it modified Gram-Schmidt, so it is kept;
//! only the summation order of the products and dots differs from torch. The caller keeps
//! the start draw, the breakdown scan, the small eigenproblem and the restarts.
#![forbid(unsafe_code)]

use crate::csr::{CsrRef, check};
use crate::error::{NativeError, zeros};
use crate::par::{DOT_CHUNK, ROW_MIN, chunks, dense_dot, serial, sum};
use rayon::prelude::*;

/// The Arnoldi basis and Hessenberg matrix, both row-major.
#[derive(Debug, PartialEq)]
pub struct Krylov {
    /// `steps + 1` basis vectors of length `n`, one per row.
    pub basis: Vec<f64>,
    /// The `(steps + 1) x steps` upper Hessenberg matrix.
    pub hessenberg: Vec<f64>,
}

/// Runs `steps` Arnoldi steps of the square `a` from the unit vector `first`.
///
/// Each step makes `j + 2` passes over `w` instead of `2 j + 3`: the product takes
/// `(v_0, w)`, each update `w -= h_ij v_i` takes the next `(v_{i+1}, w)`, and the last
/// update takes `(w, w)`. A pass computes its dot as [`crate::par::dot`] does, one
/// [`dense_dot`] partial per [`DOT_CHUNK`] chunk as soon as the chunk's entries are
/// final, partials added in chunk order, so the result is bitwise that of separate
/// passes on any pool size.
///
/// # Errors
/// [`NativeError::Length`] when `a` is not square or `first` does not have one entry per
/// row; [`NativeError::Allocation`] when the basis or Hessenberg size overflows or cannot
/// be allocated.
pub fn arnoldi(a: CsrRef<'_>, first: &[f64], steps: usize) -> Result<Krylov, NativeError> {
    let n = a.n_rows();
    check("columns", n, a.n_cols())?;
    check("first", n, first.len())?;
    let rows = steps.checked_add(1);
    let mut basis = zeros("arnoldi basis", rows.and_then(|r| r.checked_mul(n)))?;
    let mut hessenberg = zeros("hessenberg", rows.and_then(|r| r.checked_mul(steps)))?;
    basis[..n].copy_from_slice(first);
    let mut w = vec![0.0; n];
    let mut partials = vec![0.0; chunks(n)];
    for j in 0..steps {
        let (done, rest) = basis.split_at_mut((j + 1) * n);
        // Sliced by index, not `chunks_exact(n)`, which panics on an empty matrix.
        let vector = |i: usize| &done[i * n..(i + 1) * n];
        let current = vector(j);
        let mut coefficient = pass(&mut w, &mut partials, |k, w| {
            a.mul_rows_into(k * DOT_CHUNK, current, w);
            dense_dot(chunk(vector(0), k), w)
        });
        for i in 0..=j {
            hessenberg[i * steps + j] = coefficient;
            let projected = vector(i);
            let next = (i < j).then(|| vector(i + 1));
            coefficient = pass(&mut w, &mut partials, |k, w| {
                w.par_iter_mut()
                    .zip(chunk(projected, k))
                    .with_min_len(ROW_MIN)
                    .for_each(|(x, v)| *x -= coefficient * v);
                next.map_or_else(|| dense_dot(w, w), |next| dense_dot(chunk(next, k), w))
            });
        }
        let length = coefficient.sqrt();
        hessenberg[(j + 1) * steps + j] = length;
        let scale = if length == 0.0 { 1.0 } else { length };
        rest[..n]
            .par_iter_mut()
            .zip(&w)
            .with_min_len(ROW_MIN)
            .for_each(|(out, x)| *out = x / scale);
    }
    Ok(Krylov { basis, hessenberg })
}

/// Chunk `k` of `v`.
fn chunk(v: &[f64], k: usize) -> &[f64] {
    let start = k * DOT_CHUNK;
    &v[start..v.len().min(start + DOT_CHUNK)]
}

/// Runs `body(k, chunk k of w)` over the [`DOT_CHUNK`] chunks of `w`, each returning its
/// dot partial, and adds the partials in chunk order.
fn pass(
    w: &mut [f64],
    partials: &mut [f64],
    body: impl Fn(usize, &mut [f64]) -> f64 + Sync,
) -> f64 {
    if serial(partials.len()) {
        for (k, (w, partial)) in w.chunks_mut(DOT_CHUNK).zip(partials.iter_mut()).enumerate() {
            *partial = body(k, w);
        }
    } else {
        w.par_chunks_mut(DOT_CHUNK)
            .zip(partials.par_iter_mut())
            .enumerate()
            .for_each(|(k, (w, partial))| *partial = body(k, w));
    }
    sum(partials)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csr::{Csr, Order};
    use crate::par::{Threads, dot, install, norm};

    /// The unfused loop: one pass per dot, per update and for the norm.
    fn reference(a: CsrRef<'_>, first: &[f64], steps: usize) -> Krylov {
        let n = a.n_rows();
        let mut basis = vec![0.0; (steps + 1) * n];
        let mut hessenberg = vec![0.0; (steps + 1) * steps];
        basis[..n].copy_from_slice(first);
        let mut w = vec![0.0; n];
        for j in 0..steps {
            let (done, rest) = basis.split_at_mut((j + 1) * n);
            a.mul_into(&done[j * n..], &mut w);
            for i in 0..=j {
                let vector = &done[i * n..(i + 1) * n];
                let coefficient = dot(vector, &w);
                w.par_iter_mut()
                    .zip(vector)
                    .with_min_len(ROW_MIN)
                    .for_each(|(x, v)| *x -= coefficient * v);
                hessenberg[i * steps + j] = coefficient;
            }
            let length = norm(&w);
            hessenberg[(j + 1) * steps + j] = length;
            let scale = if length == 0.0 { 1.0 } else { length };
            rest[..n]
                .par_iter_mut()
                .zip(&w)
                .with_min_len(ROW_MIN)
                .for_each(|(out, x)| *out = x / scale);
        }
        Krylov { basis, hessenberg }
    }

    /// A seeded, sign-mixed unit vector whose sums are rounding-sensitive.
    fn rough_unit(n: usize) -> Vec<f64> {
        let mut state = 9_u64;
        let raw: Vec<f64> = (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                #[allow(clippy::cast_precision_loss)]
                let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
                (unit - 0.5) * 10f64.powi(i32::try_from(state % 7).unwrap() - 3)
            })
            .collect();
        let length = norm(&raw);
        raw.iter().map(|x| x / length).collect()
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn fused_equals_the_unfused_loop_bitwise() {
        // One chunk, a partial last chunk, and several full ones.
        for n in [100, 3 * DOT_CHUNK + 17] {
            let a = laplacian(n);
            let first = rough_unit(n);
            let want = install(Threads::ONE, || Ok(reference(a.as_ref(), &first, 7))).unwrap();
            for count in [1, 3, 7] {
                let got = install(Threads::new(count).unwrap(), || {
                    arnoldi(a.as_ref(), &first, 7)
                })
                .unwrap();
                assert_eq!(
                    bits(&got.basis),
                    bits(&want.basis),
                    "n {n}, {count} threads"
                );
                assert_eq!(
                    bits(&got.hessenberg),
                    bits(&want.hessenberg),
                    "n {n}, {count} threads"
                );
            }
        }
    }

    /// 1-D Laplacian of `n` rows.
    fn laplacian(n: usize) -> Csr {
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

    fn unit(n: usize) -> Vec<f64> {
        let raw: Vec<f64> = (0_u32..).take(n).map(|i| 1.0 + f64::from(i % 7)).collect();
        let length = norm(&raw);
        raw.iter().map(|x| x / length).collect()
    }

    #[test]
    fn basis_is_orthonormal() {
        let (n, steps) = (40, 8);
        let k = arnoldi(laplacian(n).as_ref(), &unit(n), steps).unwrap();
        for i in 0..=steps {
            for j in 0..=steps {
                let g = dot(&k.basis[i * n..(i + 1) * n], &k.basis[j * n..(j + 1) * n]);
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((g - want).abs() < 1e-12, "({i}, {j}) = {g}");
            }
        }
    }

    #[test]
    fn hessenberg_reproduces_the_product() {
        // A V_m = V_{m+1} H: column j of A v_j equals sum_i h_ij v_i.
        let (n, steps) = (30, 6);
        let a = laplacian(n);
        let k = arnoldi(a.as_ref(), &unit(n), steps).unwrap();
        for j in 0..steps {
            let mut av = vec![0.0; n];
            a.as_ref().mul_into(&k.basis[j * n..(j + 1) * n], &mut av);
            for (row, &got) in av.iter().enumerate() {
                let want: f64 = (0..=steps)
                    .map(|i| k.hessenberg[i * steps + j] * k.basis[i * n + row])
                    .sum();
                assert!((got - want).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn zero_norm_leaves_the_vector_unscaled() {
        // The identity exhausts the Krylov space after one step: w = 0, h_10 = 0.
        let n = 5;
        let ids: Vec<u32> = (0..=5).collect();
        let a = Csr::new((n, n), &ids, &ids[..n], &[1.0; 5], Order::Any).unwrap();
        let k = arnoldi(a.as_ref(), &unit(n), 2).unwrap();
        assert!(k.hessenberg[2].abs() < 1e-15);
        assert!(k.basis[n..2 * n].iter().all(|x| x.abs() < 1e-15));
    }

    #[test]
    fn wrong_start_length_is_rejected() {
        assert!(arnoldi(laplacian(4).as_ref(), &[1.0; 3], 2).is_err());
    }

    #[test]
    fn non_square_is_rejected() {
        let a = Csr::new((2, 3), &[0, 1, 2], &[0, 2], &[1.0, 1.0], Order::Any).unwrap();
        assert!(arnoldi(a.as_ref(), &[1.0, 0.0], 1).is_err());
    }

    #[test]
    fn empty_matrix_gives_a_zero_hessenberg() {
        let a = Csr::<u32>::new((0, 0), &[0], &[], &[], Order::Any).unwrap();
        let k = arnoldi(a.as_ref(), &[], 3).unwrap();
        assert_eq!(
            k,
            Krylov {
                basis: vec![],
                hessenberg: vec![0.0; 12]
            }
        );
    }

    #[test]
    fn unallocatable_step_counts_are_rejected() {
        for steps in [usize::MAX, usize::MAX / 4] {
            assert_eq!(
                arnoldi(laplacian(4).as_ref(), &unit(4), steps),
                Err(NativeError::Allocation {
                    what: "arnoldi basis"
                })
            );
        }
    }
}
