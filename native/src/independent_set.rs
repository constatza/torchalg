//! Coarse-point independent set of one compatible-relaxation stage.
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
//! - Brannick, J., and Falgout, R. D. (2010). Compatible relaxation and coarsening in
//!   algebraic multigrid. *SIAM J. Sci. Comput.*, 32(3), 1393-1416. Algorithm 3.1 step
//!   3.1f: candidates are weighted by their fine neighbours, as AD11 Sec. 4.2 prescribes.
#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::csr::{self, Order};
use crate::error::NativeError;
use faer::Index;

/// Heap entry: the heaviest weight first, the lowest node on ties.
#[derive(Clone, Copy, PartialEq)]
struct Candidate {
    weight: f64,
    node: usize,
}

impl Eq for Candidate {}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.weight
            .total_cmp(&other.weight)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Independent set of the eligible candidates, weighted like a classical AMG first pass.
///
/// Brannick and Falgout's step 3.1f as `PyAMG`'s `cr_helper` runs it, on the graph
/// `(crow, col)` restricted to the `fine` points (Brandt et al., arXiv:1106.5990, eq. 4.4):
/// each eligible node weighs its fine neighbours plus its `measure`; the heaviest open node
/// (lowest index on ties) is selected, its fine neighbours close, and every open node next
/// to one of those neighbours gains one. Only row `i` of the graph is read, so it acts as
/// undirected. A node with weight `0` is never selected.
///
/// # Errors
/// A `measure`, `eligible` or `fine` of length other than `n`, or a CSR violation of
/// `(crow, col)` (columns in any order).
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.independent_set`.
pub fn independent_set<I: Index>(
    n: usize,
    measure: &[f64],
    eligible: &[bool],
    fine: &[bool],
    crow: &[I],
    col: &[I],
) -> Result<Vec<bool>, NativeError> {
    csr::check("measure", n, measure.len())?;
    csr::check("eligible", n, eligible.len())?;
    csr::check("fine", n, fine.len())?;
    let graph = csr::validate((n, n), crow, col, Order::Any)?;
    let fine_neighbours = |i: usize| graph.row(i).iter().map(|c| c.zx()).filter(|&j| fine[j]);
    let mut weight = vec![0.0_f64; n];
    let mut heap = BinaryHeap::new();
    for node in (0..n).filter(|&i| eligible[i]) {
        #[expect(clippy::cast_precision_loss, reason = "a row degree is far below 2^52")]
        let degree = fine_neighbours(node).count() as f64;
        weight[node] = degree + measure[node];
        heap.push(Candidate {
            weight: weight[node],
            node,
        });
    }
    let mut selected = vec![false; n];
    while let Some(Candidate { weight: w, node }) = heap.pop() {
        // A stale entry: the node closed or gained weight after this push.
        if w <= 0.0 || weight[node].to_bits() != w.to_bits() {
            continue;
        }
        selected[node] = true;
        weight[node] = 0.0;
        let removed: Vec<usize> = fine_neighbours(node).collect();
        for &j in &removed {
            weight[j] = 0.0;
        }
        for &j in &removed {
            for k in fine_neighbours(j) {
                if weight[k] != 0.0 {
                    weight[k] += 1.0;
                    heap.push(Candidate {
                        weight: weight[k],
                        node: k,
                    });
                }
            }
        }
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PATH5_CROW: [u32; 6] = [0, 1, 3, 5, 7, 8];
    const PATH5_COL: [u32; 8] = [1, 0, 2, 1, 3, 2, 4, 3];

    #[test]
    fn fine_neighbours_outweigh_a_larger_measure() {
        let measure = [1.0, 0.5, 0.5, 0.5, 0.5];
        let got =
            independent_set(5, &measure, &[true; 5], &[true; 5], &PATH5_CROW, &PATH5_COL).unwrap();
        assert_eq!(got, vec![false, true, false, true, false]);
    }

    #[test]
    fn ties_go_to_the_lowest_node() {
        let got = independent_set(
            2,
            &[0.5; 2],
            &[true; 2],
            &[true; 2],
            &[0_u32, 1, 2],
            &[1_u32, 0],
        )
        .unwrap();
        assert_eq!(got, vec![true, false]);
    }

    #[test]
    fn coarse_neighbours_add_no_weight() {
        let crow = [0_u32, 1, 3, 5, 6];
        let col = [1_u32, 0, 2, 1, 3, 2];
        let fine = [true, true, true, false];
        let measure = [0.5, 0.5, 0.9, 0.0];
        let got = independent_set(4, &measure, &fine, &fine, &crow, &col).unwrap();
        assert_eq!(got, vec![false, true, false, false]);
    }

    #[test]
    fn ineligible_nodes_are_never_selected() {
        let measure = [0.5; 5];
        let eligible = [true, false, true, false, true];
        let got =
            independent_set(5, &measure, &eligible, &[true; 5], &PATH5_CROW, &PATH5_COL).unwrap();
        assert_eq!(got, vec![true, false, true, false, true]);
    }

    #[test]
    fn rejects_a_short_measure() {
        assert_eq!(
            independent_set(1, &[], &[true], &[true], &[0_u32, 0], &[]),
            Err(NativeError::Length {
                what: "measure",
                expected: 1,
                got: 0
            })
        );
    }
}
