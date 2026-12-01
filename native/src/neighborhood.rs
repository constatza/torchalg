//! Depth-`d` graph reach: the off-diagonal pattern of the boolean matrix power.
#![forbid(unsafe_code)]

use crate::csr::{self, Order, Pattern, Structure};
use crate::error::NativeError;
use faer::Index;

/// Off-diagonal pattern of `pattern(A) ^ depth`, `pattern(A)` taken off-diagonal.
///
/// Entry `(i, j)` is stored when a walk of exactly `depth` off-diagonal edges leads
/// from `i` to `j` and `i != j`. Walks, not shortest paths: on a bipartite graph the
/// reach at depth 2 holds no direct neighbours, as in the boolean matrix power. A
/// `depth` of 0 is treated as 1.
///
/// # Errors
/// An invalid CSR structure of `(crow, col)` for an `n x n` matrix.
pub fn depth_neighborhood<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
    depth: usize,
) -> Result<Pattern, NativeError> {
    let graph = csr::validate((n, n), crow, col, Order::Sorted)?;
    let mut mark = vec![0usize; n]; // generation that last queued the node
    let mut generation = 0;
    let mut frontier: Vec<usize> = Vec::new();
    let mut next: Vec<usize> = Vec::new();
    let mut out = Pattern {
        crow: Vec::with_capacity(n + 1),
        col: Vec::new(),
    };
    out.crow.push(0);
    for row in 0..n {
        frontier.clear();
        frontier.push(row);
        for _ in 0..depth.max(1) {
            generation += 1;
            expand(graph, &frontier, &mut next, &mut mark, generation);
            std::mem::swap(&mut frontier, &mut next);
        }
        let start = out.col.len();
        out.col
            .extend(frontier.iter().copied().filter(|&c| c != row));
        out.col[start..].sort_unstable();
        out.crow.push(out.col.len());
    }
    Ok(out)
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
    fn rejects_a_bad_row_pointer() {
        assert_eq!(
            depth_neighborhood::<u32>(2, &[0, 3, 1], &[0], 1),
            Err(NativeError::RowPointer { row: 0 })
        );
    }
}
