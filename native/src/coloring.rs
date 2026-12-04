//! Greedy graph colouring of a square CSR pattern, the ordering of multicolour
//! Gauss-Seidel.
//!
//! Rows `i` and `j` are adjacent when `a_ij` or `a_ji` is stored, so a colour class is an
//! independent set of the symmetrized graph: no row of one class reads another row of the
//! same class, in either direction. Each row in ascending order takes the smallest colour
//! none of its already coloured neighbours holds (first fit), so the count is at most one
//! more than the largest degree, and a row of colour `c` has a neighbour of every colour
//! below `c`. On a 5-point grid in row-major order this is the red-black ordering.
//!
//! # References
//!
//! - Saad, Y. (2003). *Iterative Methods for Sparse Linear Systems* (2nd ed.). SIAM.
//!   §3.3.3, Algorithm 3.6: the greedy multicolouring; §12.4: multicolour orderings for
//!   parallel relaxation (§12.4.1 red-black, §12.4.3 general sparse matrices).
//! - Adams, M. F. (2001). A distributed memory unstructured Gauss-Seidel algorithm for
//!   multigrid smoothers. In *Proceedings of the 2001 ACM/IEEE Conference on
//!   Supercomputing (SC '01)*. doi:10.1145/582034.582038. Gauss-Seidel smoothing made
//!   parallel by updating independent sets of rows at once.
#![forbid(unsafe_code)]

use crate::csr::{Order, Structure, accumulate, validate};
use crate::error::NativeError;
use faer::Index;

/// [`greedy`] on the raw arrays of an `n x n` CSR pattern, columns in any order.
///
/// # Errors
/// The first violated CSR invariant.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.greedy_coloring`.
pub fn greedy_csr<I: Index>(n: usize, crow: &[I], col: &[I]) -> Result<Vec<usize>, NativeError> {
    Ok(greedy(validate((n, n), crow, col, Order::Any)?))
}

/// A row not yet coloured.
const UNCOLOURED: usize = usize::MAX;

/// One colour per row of the square pattern `a`, from 0, first fit in row order.
#[must_use]
pub fn greedy<I: Index>(a: Structure<'_, I>) -> Vec<usize> {
    let n = a.n_rows();
    // The transposed pattern: row `j` lists every `i` that stores `a_ij`.
    let mut tcrow = vec![0; n + 1];
    for &c in a.col() {
        tcrow[c.zx() + 1] += 1;
    }
    accumulate(&mut tcrow);
    let mut next = tcrow.clone();
    let mut tcol = vec![0; a.col().len()];
    for row in 0..n {
        for &c in a.row(row) {
            tcol[next[c.zx()]] = row;
            next[c.zx()] += 1;
        }
    }
    let mut colour = vec![UNCOLOURED; n];
    // `taken[c] == row` marks colour `c` as held by a neighbour of `row`; no reset needed.
    let mut taken: Vec<usize> = Vec::new();
    for row in 0..n {
        let neighbours = a
            .row(row)
            .iter()
            .map(|c| c.zx())
            .chain(tcol[tcrow[row]..tcrow[row + 1]].iter().copied());
        for j in neighbours {
            let c = colour[j];
            if c != UNCOLOURED {
                taken[c] = row;
            }
        }
        let first = taken.iter().position(|&t| t != row).unwrap_or(taken.len());
        if first == taken.len() {
            taken.push(UNCOLOURED);
        }
        colour[row] = first;
    }
    colour
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{grid, laplacian};

    fn colours(n: usize, crow: &[u32], col: &[u32]) -> Vec<usize> {
        greedy(validate((n, n), crow, col, Order::Sorted).unwrap())
    }

    #[test]
    fn grid_takes_the_red_black_ordering() {
        let (crow, col, _) = grid(7, 5, 1);
        let got = colours(35, &crow, &col);
        let want: Vec<usize> = (0..35).map(|i| (i / 7 + i % 7) % 2).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn tridiagonal_alternates() {
        assert_eq!(
            greedy(laplacian(6).as_ref().structure()),
            [0, 1, 0, 1, 0, 1]
        );
    }

    #[test]
    fn one_sided_entries_still_separate_rows() {
        // Row 2 stores a_20 only; row 0 stores nothing off the diagonal. Rows 0 and 2 are
        // still adjacent, and row 1 (isolated) reuses colour 0.
        let got = colours(3, &[0, 1, 2, 4], &[0, 1, 0, 2]);
        assert_eq!(got, [0, 0, 1]);
    }

    #[test]
    fn every_class_is_independent() {
        // A dense-ish nonsymmetric pattern: row i stores i, (3i + 1) % n and (5i + 2) % n.
        let n = 40;
        let mut crow = vec![0_u32];
        let mut col = Vec::new();
        for i in 0..n {
            let mut row = vec![i, (3 * i + 1) % n, (5 * i + 2) % n];
            row.sort_unstable();
            row.dedup();
            col.extend(row.iter().map(|&c| u32::try_from(c).unwrap()));
            crow.push(u32::try_from(col.len()).unwrap());
        }
        let colour = colours(n, &crow, &col);
        for i in 0..n {
            for &j in &col[crow[i] as usize..crow[i + 1] as usize] {
                let j = j as usize;
                assert!(
                    i == j || colour[i] != colour[j],
                    "{i} and {j} share a colour"
                );
            }
        }
    }
}
