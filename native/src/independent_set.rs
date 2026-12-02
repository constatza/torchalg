//! Greedy independent set of the compatible-relaxation coarsening.
//!
//! # References
//!
//! - Brandt, A., Brannick, J., Kahl, K., and Livshits, I. (2011). An algebraic distances
//!   measure of AMG strength of connection. arXiv:1106.5990. Algorithm 1: each stage adds
//!   an independent set of the slow-to-converge candidates to the coarse set.
//! - Brandt, A., Brannick, J., Kahl, K., and Livshits, I. (2015). Bootstrap algebraic
//!   multigrid: status report, open problems, and outlook. *Numerical Mathematics: Theory,
//!   Methods and Applications*, 8(1), 112-135. arXiv:1406.1819. Algorithm 2.1, the same
//!   compatible-relaxation coarsening loop.
#![forbid(unsafe_code)]

use crate::csr::{self, Order};
use crate::error::NativeError;
use faer::Index;

/// Greedy independent set over the eligible nodes, visited in `order`.
///
/// A literal port of the sequential loop: an eligible node is selected and removed
/// from consideration together with its neighbours in `(crow, col)`; only row `i` of
/// the adjacency is read, so the graph acts as undirected.
///
/// # Errors
/// An `eligible` of length other than `n`, a CSR violation of `(crow, col)` (columns in
/// any order), or an `order` entry outside `0..n`.
pub fn independent_set<I: Index>(
    n: usize,
    order: &[usize],
    eligible: &[bool],
    crow: &[I],
    col: &[I],
) -> Result<Vec<bool>, NativeError> {
    csr::check("eligible", n, eligible.len())?;
    let graph = csr::validate((n, n), crow, col, Order::Any)?;
    if let Some(position) = order.iter().position(|&i| i >= n) {
        return Err(NativeError::Order { position });
    }
    let mut open = eligible.to_vec();
    let mut selected = vec![false; n];
    for &i in order {
        if !open[i] {
            continue;
        }
        selected[i] = true;
        open[i] = false;
        for c in graph.row(i) {
            open[c.zx()] = false;
        }
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_graph_visiting_the_middle_first_blocks_both_ends() {
        let crow = [0_u32, 1, 3, 4];
        let col = [1_u32, 0, 2, 1];
        let got = independent_set(3, &[1, 0, 2], &[true; 3], &crow, &col).unwrap();
        assert_eq!(got, vec![false, true, false]);
    }

    #[test]
    fn ineligible_nodes_are_skipped() {
        let crow = [0_u32, 1, 3, 4];
        let col = [1_u32, 0, 2, 1];
        let got = independent_set(3, &[1, 0, 2], &[true, false, true], &crow, &col).unwrap();
        assert_eq!(got, vec![true, false, true]);
    }

    #[test]
    fn rejects_out_of_range_order() {
        assert_eq!(
            independent_set(1, &[1], &[true], &[0_u32, 0], &[]),
            Err(NativeError::Order { position: 0 })
        );
    }
}
