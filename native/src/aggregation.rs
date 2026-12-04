//! Greedy three-pass aggregation of Vanek, Mandel and Brezina (1996).
//!
//! # References
//!
//! - Vaněk, P., Mandel, J., and Brezina, M. (1996). Algebraic multigrid by smoothed
//!   aggregation for second and fourth order elliptic problems. *Computing*, 56(3),
//!   179-196. The three-pass aggregation.
#![forbid(unsafe_code)]

use crate::csr::{self, Order};
use crate::error::NativeError;
use faer::Index;
use std::cmp::Ordering;

/// A node's state before the last pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mark {
    /// In no aggregate yet.
    Unmarked,
    /// In aggregate `k` (1-based): a seed or a neighbour it claimed.
    Member(i64),
    /// Attached in pass 2 to the aggregate `k` (1-based) of a marked neighbour.
    Attached(i64),
    /// A node without neighbours.
    Isolated,
}

/// Aggregate index of every node of a strength graph; `-1` marks an isolated node.
///
/// A literal port of the sequential algorithm: pass 1 seeds an aggregate at every
/// unmarked node none of whose neighbours is marked, pass 2 attaches each remaining
/// node to the aggregate of its first marked neighbour, pass 3 turns every leftover
/// node into a seed that claims its unmarked neighbours and numbers every node 0-based.
///
/// The reference renumbers in place as pass 3 goes, so a claim reads a node already
/// renumbered to aggregate 0 as unmarked and overwrites it, and a later node it claims
/// is renumbered one below the seed's aggregate. Both quirks are kept.
///
/// Pass 2 takes the first marked neighbour in storage order, so the result depends on
/// each row's column order. [`Order::Sorted`] requires ascending columns (the canonical
/// order); [`Order::Any`] walks the columns as stored, as the reference does on a `SciPy`
/// product whose columns are left in accumulation order.
///
/// # Errors
/// An invalid CSR structure of `(crow, col)` for an `n x n` matrix, or under
/// [`Order::Sorted`] a row whose columns do not strictly ascend.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.standard_aggregation`.
pub fn standard_aggregation<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
    order: Order,
) -> Result<Vec<i64>, NativeError> {
    let graph = csr::validate((n, n), crow, col, order)?;
    Ok(aggregate(n, |i| graph.row(i)))
}

/// [`standard_aggregation`] of a graph already known valid, by each node's neighbours.
pub(crate) fn aggregate<'g, I: Index + 'g>(
    n: usize,
    neighbors: impl Fn(usize) -> &'g [I],
) -> Vec<i64> {
    let mut mark = vec![Mark::Unmarked; n];
    let seeded = seed_pass(&mut mark, &neighbors);
    attach_pass(&mut mark, &neighbors);
    number_pass(mark, &neighbors, seeded)
}

/// Pass 1: seeds an aggregate at every unmarked node none of whose neighbours is marked,
/// claiming those neighbours, and marks nodes without neighbours isolated. Returns the
/// number of aggregates seeded.
fn seed_pass<'g, I: Index + 'g>(mark: &mut [Mark], neighbors: impl Fn(usize) -> &'g [I]) -> i64 {
    let mut next_aggregate = 1i64;
    for i in 0..mark.len() {
        if mark[i] != Mark::Unmarked {
            continue;
        }
        let around = neighbors(i);
        if around.is_empty() {
            mark[i] = Mark::Isolated;
        } else if around.iter().all(|&j| mark[j.zx()] == Mark::Unmarked) {
            mark[i] = Mark::Member(next_aggregate);
            for &j in around {
                mark[j.zx()] = Mark::Member(next_aggregate);
            }
            next_aggregate += 1;
        }
    }
    next_aggregate - 1
}

/// Pass 2: attaches each still unmarked node to the aggregate of its first member
/// neighbour.
fn attach_pass<'g, I: Index + 'g>(mark: &mut [Mark], neighbors: impl Fn(usize) -> &'g [I]) {
    for i in 0..mark.len() {
        if mark[i] != Mark::Unmarked {
            continue;
        }
        let member = neighbors(i).iter().find_map(|&j| {
            if let Mark::Member(k) = mark[j.zx()] {
                Some(k)
            } else {
                None
            }
        });
        if let Some(k) = member {
            mark[i] = Mark::Attached(k);
        }
    }
}

/// Pass 3: numbers every node 0-based, each leftover node seeding aggregate
/// `next_seed`, `next_seed + 1`, ... in node order and claiming its neighbours.
fn number_pass<'g, I: Index + 'g>(
    mut mark: Vec<Mark>,
    neighbors: impl Fn(usize) -> &'g [I],
    mut next_seed: i64,
) -> Vec<i64> {
    let mut number = vec![0i64; mark.len()];
    for i in 0..mark.len() {
        number[i] = match mark[i] {
            Mark::Member(k) | Mark::Attached(k) => k - 1,
            Mark::Isolated => -1,
            Mark::Unmarked => {
                let seed = next_seed;
                for &j in neighbors(i) {
                    let j = j.zx();
                    match j.cmp(&i) {
                        Ordering::Less if number[j] == 0 => number[j] = seed,
                        // The reference stores the 0-based `seed` where pass 3 expects a
                        // 1-based number; a `seed` of 0 reads as still unmarked.
                        Ordering::Greater if mark[j] == Mark::Unmarked && seed > 0 => {
                            mark[j] = Mark::Member(seed);
                        }
                        // A self-loop, or a neighbour already numbered or marked.
                        Ordering::Less | Ordering::Equal | Ordering::Greater => {}
                    }
                }
                next_seed += 1;
                seed
            }
        };
    }
    number
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Lcg;

    /// Path 0 - 1 - 2 - 3 - 4 without diagonal.
    fn path() -> (Vec<u32>, Vec<u32>) {
        (vec![0, 1, 3, 5, 7, 8], vec![1, 0, 2, 1, 3, 2, 4, 3])
    }

    #[test]
    fn path_splits_into_seeded_groups() {
        let (crow, col) = path();
        // pass 1: node 0 seeds {0, 1}; node 2 sees marked 1; node 3 seeds {2, 3, 4}.
        let state = standard_aggregation(5, &crow, &col, Order::Sorted).unwrap();
        assert_eq!(state, vec![0, 0, 1, 1, 1]);
    }

    #[test]
    fn isolated_node_is_minus_one() {
        let state = standard_aggregation::<u32>(3, &[0, 1, 2, 2], &[1, 0], Order::Sorted).unwrap();
        assert_eq!(state, vec![0, 0, -1]);
    }

    /// The sequential reference with signed sentinels: 0 unmarked, `-n` isolated.
    fn reference(n: usize, crow: &[u32], col: &[u32]) -> Vec<i64> {
        let neighbors = |i: usize| &col[crow[i] as usize..crow[i + 1] as usize];
        let isolated_marker = -i64::try_from(n).unwrap();
        let mut state = vec![0i64; n];
        let mut next_aggregate = 1i64;
        for i in 0..n {
            if state[i] != 0 {
                continue;
            }
            let around = neighbors(i);
            if around.is_empty() {
                state[i] = isolated_marker;
            } else if around.iter().all(|&j| state[j as usize] == 0) {
                state[i] = next_aggregate;
                for &j in around {
                    state[j as usize] = next_aggregate;
                }
                next_aggregate += 1;
            }
        }
        for i in 0..n {
            if state[i] != 0 {
                continue;
            }
            if let Some(&j) = neighbors(i).iter().find(|&&j| state[j as usize] > 0) {
                state[i] = -state[j as usize];
            }
        }
        next_aggregate -= 1;
        for i in 0..n {
            let current = state[i];
            if current > 0 {
                state[i] = current - 1;
            } else if current == isolated_marker {
                state[i] = -1;
            } else if current < 0 {
                state[i] = -current - 1;
            } else {
                state[i] = next_aggregate;
                for &j in neighbors(i) {
                    if state[j as usize] == 0 {
                        state[j as usize] = next_aggregate;
                    }
                }
                next_aggregate += 1;
            }
        }
        state
    }

    /// A seeded directed graph: each row keeps each other node with probability `1 / k`.
    fn random_graph(n: usize, k: u64, seed: u64) -> (Vec<u32>, Vec<u32>) {
        let mut lcg = Lcg::new(seed);
        let mut next = || lcg.next_state() >> 33;
        let (mut crow, mut col) = (vec![0_u32], Vec::new());
        for i in 0..n {
            for j in 0..n {
                if j != i && next() % k == 0 {
                    col.push(u32::try_from(j).unwrap());
                }
            }
            crow.push(u32::try_from(col.len()).unwrap());
        }
        (crow, col)
    }

    #[test]
    fn marks_equal_the_signed_sentinel_reference() {
        // Sparse directed graphs leave isolated targets and pass-3 leftovers.
        for seed in 0..400 {
            for (n, k) in [(6, 3), (9, 5), (12, 8), (20, 12)] {
                let (crow, col) = random_graph(n, k, seed);
                assert_eq!(
                    standard_aggregation(n, &crow, &col, Order::Sorted).unwrap(),
                    reference(n, &crow, &col),
                    "seed {seed}, n {n}"
                );
            }
        }
    }

    /// Edges 0-1, 1-2, 2-4, 3-4: pass 1 seeds {0, 1} at node 0 and {3, 4} at node 3, and
    /// node 2 is left for pass 2 between members 1 and 4.
    fn bridge() -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let crow = vec![0, 1, 3, 5, 6, 8];
        let ascending = vec![1, 0, 2, 1, 4, 4, 2, 3];
        let row_two_reversed = vec![1, 0, 2, 4, 1, 4, 2, 3];
        (crow, ascending, row_two_reversed)
    }

    #[test]
    fn stored_order_attaches_to_the_first_stored_member() {
        let (crow, ascending, reversed) = bridge();
        assert_eq!(
            standard_aggregation(5, &crow, &ascending, Order::Sorted).unwrap(),
            vec![0, 0, 0, 1, 1]
        );
        assert_eq!(
            standard_aggregation(5, &crow, &reversed, Order::Any).unwrap(),
            vec![0, 0, 1, 1, 1]
        );
        assert_eq!(
            standard_aggregation(5, &crow, &reversed, Order::Any).unwrap(),
            reference(5, &crow, &reversed)
        );
    }

    #[test]
    fn sorted_order_rejects_an_unsorted_row() {
        let (crow, _, reversed) = bridge();
        assert_eq!(
            standard_aggregation(5, &crow, &reversed, Order::Sorted),
            Err(NativeError::UnsortedRow { row: 2 })
        );
    }

    #[test]
    fn rejects_a_bad_row_pointer() {
        assert_eq!(
            standard_aggregation::<u32>(2, &[0, 3, 1], &[0], Order::Sorted),
            Err(NativeError::RowPointer { row: 0 })
        );
    }
}
