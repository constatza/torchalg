//! Greedy three-pass aggregation of Vanek, Mandel and Brezina (1996).
#![forbid(unsafe_code)]

use crate::csr::{self, Order};
use crate::error::NativeError;
use faer::Index;

/// Aggregate index of every node of a strength graph; `-1` marks an isolated node.
///
/// A literal port of the sequential algorithm: pass 1 seeds an aggregate at every
/// unmarked node none of whose neighbours is marked, pass 2 attaches each remaining
/// node to the aggregate of its first marked neighbour, pass 3 turns every leftover
/// node into a seed that claims its unmarked neighbours. Isolated nodes carry the
/// marker `-n` until the last pass rewrites it to `-1`.
///
/// # Errors
/// An invalid CSR structure of `(crow, col)` for an `n x n` matrix.
pub fn standard_aggregation<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
) -> Result<Vec<i64>, NativeError> {
    let graph = csr::validate((n, n), crow, col, Order::Sorted)?;
    let neighbors = |i: usize| graph.row(i);
    let isolated_marker = -i64::try_from(n).map_err(|_| NativeError::IndexOverflow)?;
    let mut state = vec![0i64; n]; // 0 = unmarked
    let mut next_aggregate = 1i64;

    for i in 0..n {
        if state[i] != 0 {
            continue;
        }
        let around = neighbors(i);
        if around.is_empty() {
            state[i] = isolated_marker;
        } else if around.iter().all(|&j| state[j.zx()] == 0) {
            state[i] = next_aggregate;
            for &j in around {
                state[j.zx()] = next_aggregate;
            }
            next_aggregate += 1;
        }
    }

    for i in 0..n {
        if state[i] != 0 {
            continue;
        }
        if let Some(&j) = neighbors(i).iter().find(|&&j| state[j.zx()] > 0) {
            state[i] = -state[j.zx()];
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
                if state[j.zx()] == 0 {
                    state[j.zx()] = next_aggregate;
                }
            }
            next_aggregate += 1;
        }
    }
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Path 0 - 1 - 2 - 3 - 4 without diagonal.
    fn path() -> (Vec<u32>, Vec<u32>) {
        (vec![0, 1, 3, 5, 7, 8], vec![1, 0, 2, 1, 3, 2, 4, 3])
    }

    #[test]
    fn path_splits_into_seeded_groups() {
        let (crow, col) = path();
        // pass 1: node 0 seeds {0, 1}; node 2 sees marked 1; node 3 seeds {2, 3, 4}.
        let state = standard_aggregation(5, &crow, &col).unwrap();
        assert_eq!(state, vec![0, 0, 1, 1, 1]);
    }

    #[test]
    fn isolated_node_is_minus_one() {
        let state = standard_aggregation::<u32>(3, &[0, 1, 2, 2], &[1, 0]).unwrap();
        assert_eq!(state, vec![0, 0, -1]);
    }

    #[test]
    fn rejects_a_bad_row_pointer() {
        assert_eq!(
            standard_aggregation::<u32>(2, &[0, 3, 1], &[0]),
            Err(NativeError::RowPointer { row: 0 })
        );
    }
}
