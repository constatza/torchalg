//! Depth-`d` graph reach: the off-diagonal pattern of the boolean matrix power.
//!
//! # References
//!
//! - Brandt, A., Brannick, J., Kahl, K., and Livshits, I. (2011). An algebraic distances
//!   measure of AMG strength of connection. arXiv:1106.5990. Eq. (4.2): the neighborhood
//!   `V_i` from the graph of `A^d`, which Remark 4.3 builds from the graph of `A` without
//!   forming `A^d`; eq. (4.5): the least-squares interpolation candidates
//!   `C ∩ V_{d_LS, i}` that [`ls_candidates`] returns.
#![forbid(unsafe_code)]

use crate::csr::{self, Order, Pattern, Structure};
use crate::error::NativeError;
use faer::Index;
use rayon::prelude::*;
use std::cell::RefCell;

/// Rows one parallel task expands: a depth-3 row walks hundreds of nodes, so blocks stay
/// small enough to balance across the pool. Any split gives the same output (each row's
/// reach is sorted on its own and blocks are concatenated in row order).
const ROW_BLOCK: usize = 64;

/// Off-diagonal pattern of `pattern(A) ^ depth`, `pattern(A)` taken off-diagonal.
///
/// Entry `(i, j)` is stored when a walk of exactly `depth` off-diagonal edges leads
/// from `i` to `j` and `i != j`. Walks, not shortest paths: on a bipartite graph the
/// reach at depth 2 holds no direct neighbours, as in the boolean matrix power. A
/// `depth` of 0 is treated as 1. Rows run in parallel on the current rayon pool; the
/// result is the same on any thread count.
///
/// # Errors
/// An invalid CSR structure of `(crow, col)` for an `n x n` matrix.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.depth_neighborhood`.
pub fn depth_neighborhood<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
    depth: usize,
) -> Result<Pattern, NativeError> {
    let graph = csr::validate((n, n), crow, col, Order::Sorted)?;
    let rows: Vec<usize> = (0..n).collect();
    Ok(reach_rows(graph, n, &rows, depth, |row, c| c != row))
}

/// Least-squares interpolation candidates: for each fine row (`coarse_mask` false), in
/// ascending order, the coarse columns of its [`depth_neighborhood`] row.
///
/// Returns `(local_row, col)` pairs sorted by row then column, `local_row` the row's rank
/// among the fine rows: the pairs `depth_neighborhood` followed by a fine-row,
/// coarse-column filter yields, without storing the coarse rows' reach or the fine columns.
///
/// # Errors
/// An invalid CSR structure, or a `coarse_mask` whose length is not `n`.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.ls_candidates`.
pub fn ls_candidates<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
    coarse_mask: &[bool],
    depth: usize,
) -> Result<(Vec<usize>, Vec<usize>), NativeError> {
    csr::check("coarse_mask", n, coarse_mask.len())?;
    let graph = csr::validate((n, n), crow, col, Order::Sorted)?;
    let fine: Vec<usize> = (0..n).filter(|&row| !coarse_mask[row]).collect();
    let reach = reach_rows(graph, n, &fine, depth, |row, c| c != row && coarse_mask[c]);
    let local_row = (0..fine.len())
        .flat_map(|local| std::iter::repeat_n(local, reach.crow[local + 1] - reach.crow[local]))
        .collect();
    Ok((local_row, reach.col))
}

/// Each of `rows`' depth-`depth` reach, kept where `keep(row, column)` holds, columns
/// ascending: a CSR over `rows` in the given order.
fn reach_rows<I: Index>(
    graph: Structure<'_, I>,
    n: usize,
    rows: &[usize],
    depth: usize,
    keep: impl Fn(usize, usize) -> bool + Sync,
) -> Pattern {
    let blocks: Vec<(Vec<usize>, Vec<usize>)> = rows
        .par_chunks(ROW_BLOCK)
        .map(|block| {
            WALK.with_borrow_mut(|walk| {
                walk.fit(n);
                let mut counts = Vec::with_capacity(block.len());
                let mut cols = Vec::new();
                for &row in block {
                    let start = cols.len();
                    let reach = walk.reach(graph, row, depth);
                    cols.extend(reach.iter().copied().filter(|&c| keep(row, c)));
                    cols[start..].sort_unstable();
                    counts.push(cols.len() - start);
                }
                (counts, cols)
            })
        })
        .collect();
    let mut out = Pattern {
        crow: Vec::with_capacity(rows.len() + 1),
        col: Vec::with_capacity(blocks.iter().map(|(_, cols)| cols.len()).sum()),
    };
    let mut stored = 0;
    out.crow.push(stored);
    for (counts, cols) in blocks {
        for count in counts {
            stored += count;
            out.crow.push(stored);
        }
        out.col.extend(cols);
    }
    out
}

thread_local! {
    /// One walk buffer per pool thread, reused across blocks and calls: a per-split
    /// buffer would allocate and zero an `n`-sized mark on every rayon split. The mark
    /// keeps the largest `n` seen on that thread.
    static WALK: RefCell<Walk> = const { RefCell::new(Walk::new()) };
}

/// One thread's walk buffers, reused across its rows.
struct Walk {
    mark: Vec<usize>, // generation that last queued the node
    generation: usize,
    frontier: Vec<usize>,
    next: Vec<usize>,
}

impl Walk {
    const fn new() -> Self {
        Self {
            mark: Vec::new(),
            generation: 0,
            frontier: Vec::new(),
            next: Vec::new(),
        }
    }

    /// Covers nodes `0..n`. Old marks stay below every later generation, so a reused
    /// buffer needs no clearing.
    fn fit(&mut self, n: usize) {
        if self.mark.len() < n {
            self.mark.resize(n, 0);
        }
    }

    /// Nodes a walk of exactly `depth.max(1)` off-diagonal edges reaches from `row`, each
    /// once, in first-reached order (`row` itself included when a walk returns to it).
    fn reach<I: Index>(&mut self, graph: Structure<'_, I>, row: usize, depth: usize) -> &[usize] {
        self.frontier.clear();
        self.frontier.push(row);
        for _ in 0..depth.max(1) {
            self.generation += 1;
            expand(
                graph,
                &self.frontier,
                &mut self.next,
                &mut self.mark,
                self.generation,
            );
            std::mem::swap(&mut self.frontier, &mut self.next);
        }
        &self.frontier
    }
}

/// One walk step: `next` becomes every off-diagonal neighbour of the `frontier` nodes,
/// each once, in first-reached order; `mark` records `generation` on each.
fn expand<I: Index>(
    graph: Structure<'_, I>,
    frontier: &[usize],
    next: &mut Vec<usize>,
    mark: &mut [usize],
    generation: usize,
) {
    next.clear();
    for &node in frontier {
        for &c in graph.row(node) {
            let c = c.zx();
            if c == node || mark[c] == generation {
                continue;
            }
            mark[c] = generation;
            next.push(c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Path 0 - 1 - 2 - 3 with a stored diagonal.
    fn path() -> (Vec<u32>, Vec<u32>) {
        (vec![0, 2, 5, 8, 10], vec![0, 1, 0, 1, 2, 1, 2, 3, 2, 3])
    }

    #[test]
    fn depth_one_is_the_off_diagonal_pattern() {
        let (crow, col) = path();
        let r = depth_neighborhood(4, &crow, &col, 1).unwrap();
        assert_eq!(r.crow, vec![0, 1, 3, 5, 6]);
        assert_eq!(r.col, vec![1, 0, 2, 1, 3, 2]);
    }

    #[test]
    fn depth_two_holds_walks_not_neighbours() {
        let (crow, col) = path();
        let r = depth_neighborhood(4, &crow, &col, 2).unwrap();
        // row 1 reaches 1 (dropped) and 3; row 0 reaches 0 (dropped) and 2.
        assert_eq!(r.crow, vec![0, 1, 2, 3, 4]);
        assert_eq!(r.col, vec![2, 3, 0, 1]);
    }

    #[test]
    fn isolated_node_has_an_empty_row() {
        let r = depth_neighborhood::<u32>(2, &[0, 0, 1], &[1], 3);
        assert_eq!(r.unwrap().crow, vec![0, 0, 0]);
    }

    #[test]
    fn ls_candidates_keep_fine_rows_and_coarse_columns() {
        let (crow, col) = path();
        // coarse {0, 3}: fine rows 1, 2 (local 0, 1); depth 1 reaches 0, 2 and 1, 3.
        let pairs = ls_candidates(4, &crow, &col, &[true, false, false, true], 1).unwrap();
        assert_eq!(pairs, (vec![0, 1], vec![0, 3]));
    }

    #[test]
    fn ls_candidates_follow_walks_of_exactly_depth_edges() {
        let (crow, col) = path();
        // depth 2 from 1 reaches 1 (dropped) and 3; from 2 reaches 0 and 2 (dropped).
        let pairs = ls_candidates(4, &crow, &col, &[true, false, false, true], 2).unwrap();
        assert_eq!(pairs, (vec![0, 1], vec![3, 0]));
    }

    #[test]
    fn ls_candidates_match_the_filtered_neighbourhood() {
        let (crow, col) = path();
        let mask = [false, true, false, true];
        let reach = depth_neighborhood(4, &crow, &col, 3).unwrap();
        let mut expected = (Vec::new(), Vec::new());
        for (local, row) in (0..4).filter(|&r| !mask[r]).enumerate() {
            for &c in reach.row(row).iter().filter(|&&c| mask[c]) {
                expected.0.push(local);
                expected.1.push(c);
            }
        }
        assert_eq!(ls_candidates(4, &crow, &col, &mask, 3).unwrap(), expected);
    }

    #[test]
    fn ls_candidates_reject_a_short_mask() {
        let (crow, col) = path();
        assert!(matches!(
            ls_candidates(4, &crow, &col, &[true], 1),
            Err(NativeError::Length {
                what: "coarse_mask",
                ..
            })
        ));
    }

    #[test]
    fn depth_neighborhood_is_the_same_on_any_thread_count() {
        // 300-node ring with chords: several row blocks, rows of varied reach.
        let n = 300usize;
        let mut crow = vec![0u32];
        let mut col = Vec::new();
        for i in 0..n {
            let mut row = vec![(i + n - 1) % n, i, (i + 1) % n, (i * 7) % n];
            row.sort_unstable();
            row.dedup();
            col.extend(row.iter().map(|&c| u32::try_from(c).unwrap()));
            crow.push(u32::try_from(col.len()).unwrap());
        }
        let run = |threads| {
            crate::par::install(crate::par::Threads::new(threads).unwrap(), || {
                depth_neighborhood(n, &crow, &col, 3)
            })
            .unwrap()
        };
        assert_eq!(run(1), run(6));
    }

    #[test]
    fn rejects_a_bad_row_pointer() {
        assert_eq!(
            depth_neighborhood::<u32>(2, &[0, 3, 1], &[0], 1),
            Err(NativeError::RowPointer { row: 0 })
        );
    }
}
