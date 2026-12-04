//! `BootCMatch` locally-dominant-edge matching: the torch round loop, sequentially.
//!
//! # References
//!
//! - Halappanavar, M. (2009). *Algorithms for Vertex-Weighted Matching in Graphs*.
//!   Doctoral thesis, Old Dominion University. Algorithms 20-22: the pointer-based
//!   locally dominant edge matching, ties going to the lowest-numbered heaviest end point
//!   (Algorithm 20).
//! - D'Ambra, P., Filippone, S., and Vassilevski, P. S. (2018). `BootCMatch`: a software
//!   package for bootstrap AMG based on graph weighted matching. *ACM Transactions on
//!   Mathematical Software*, 44(4), Article 39.
#![forbid(unsafe_code)]

use crate::csr::{CsrRef, Order};
use crate::error::NativeError;
use faer::Index;
use std::cmp::Ordering;

/// Round-based matching over the stored entries of a CSR weight matrix: each vertex's
/// partner, `None` for a vertex that stays unmatched.
///
/// Each round every active vertex `v` points at the lowest column among its heaviest
/// edges to active vertices (self-loops ignored); mutual pointers are matched. A vertex
/// whose heaviest weight is not finite (no candidate, an infinite weight, or a NaN) is
/// deactivated, exactly as the torch loop's `isfinite(row_max)` does.
///
/// The rounds are the torch loop's, run on a worklist. Deactivating a vertex that is
/// not `v`'s target leaves `v`'s candidate unchanged: that vertex's weight was below
/// the maximum, or tied with it at a higher column, and it was not NaN (a NaN would
/// have deactivated `v`). So a round recomputes only the vertices whose target was
/// deactivated in the round before, and a new mutual pair has at least one recomputed
/// end, because two unchanged pointers that were not mutual stay so. The vertices
/// pointing at each target are kept in an intrusive list, each vertex in the list of
/// its current target only.
///
/// # Errors
/// A CSR violation (columns in any order) of an `n x n` matrix, `n = fine_only.len()`.
/// [`NativeError::MatchingStalled`] when a round deactivates no vertex, which can only
/// happen on a pointer cycle of non-symmetric weights: with symmetric weights the
/// heaviest remaining edge is always mutual. The torch loop would repeat that round
/// forever.
/// Cost (W, Q, D, complexity): see `torchalg.utils.native.bootcmatch_matching`.
pub fn matching<I: Index>(
    crow: &[I],
    col: &[I],
    values: &[f64],
    fine_only: &[bool],
) -> Result<Vec<Option<usize>>, NativeError> {
    let n = fine_only.len();
    let a = CsrRef::new((n, n), crow, col, values, Order::Any)?;
    let mut rounds = Rounds::new(fine_only);
    let mut dirty: Vec<usize> = (0..n).filter(|&v| rounds.active[v]).collect();
    let mut removed: Vec<usize> = Vec::new();
    while rounds.remaining > 0 {
        if dirty.is_empty() {
            return Err(NativeError::MatchingStalled {
                active: rounds.remaining,
            });
        }
        rounds.point(a, &dirty);
        rounds.pair(&dirty, &mut removed);
        rounds.requeue(&removed, &mut dirty);
    }
    Ok(rounds.match_of)
}

/// The state the rounds carry: which vertices are active, each one's candidate and
/// partner, and the intrusive lists of the vertices pointing at each target.
struct Rounds {
    active: Vec<bool>,
    remaining: usize,
    match_of: Vec<Option<usize>>,
    candidate: Vec<Option<usize>>,
    /// `pointed[t]` heads the list of vertices whose candidate is `t`; `next` links it.
    pointed: Vec<Option<usize>>,
    next: Vec<Option<usize>>,
}

impl Rounds {
    /// Every vertex not `fine_only` active, none matched or pointing.
    fn new(fine_only: &[bool]) -> Self {
        let n = fine_only.len();
        let active: Vec<bool> = fine_only.iter().map(|&f| !f).collect();
        Self {
            remaining: active.iter().filter(|&&a| a).count(),
            active,
            match_of: vec![None; n],
            candidate: vec![None; n],
            pointed: vec![None; n],
            next: vec![None; n],
        }
    }

    /// Points each `dirty` vertex at its [`heaviest`] active neighbour, linked into that
    /// target's list.
    fn point<I: Index>(&mut self, a: CsrRef<'_, I>, dirty: &[usize]) {
        for &v in dirty {
            self.candidate[v] = heaviest(a, v, &self.active);
            if let Some(t) = self.candidate[v] {
                self.next[v] = self.pointed[t].replace(v);
            }
        }
    }

    /// Matches each mutual pair a `dirty` vertex is in; `removed` becomes the matched
    /// vertices and the `dirty` ones without a candidate.
    fn pair(&mut self, dirty: &[usize], removed: &mut Vec<usize>) {
        removed.clear();
        for &v in dirty {
            match self.candidate[v] {
                None => removed.push(v),
                // With both ends recomputed the pair is met twice; record it once.
                Some(c) if self.candidate[c] == Some(v) && self.match_of[v].is_none() => {
                    self.match_of[v] = Some(c);
                    self.match_of[c] = Some(v);
                    removed.extend([v, c]);
                }
                Some(_) => {}
            }
        }
    }

    /// Deactivates `removed`; `dirty` becomes the still active vertices that pointed at
    /// one of them, the only ones whose candidate can change.
    fn requeue(&mut self, removed: &[usize], dirty: &mut Vec<usize>) {
        // Every pointer of the round is fixed, so deactivation order is irrelevant.
        for &v in removed {
            self.active[v] = false;
        }
        self.remaining -= removed.len();
        dirty.clear();
        for &t in removed {
            let mut link = self.pointed[t].take();
            while let Some(v) = link {
                link = self.next[v];
                if self.active[v] {
                    dirty.push(v);
                }
            }
        }
    }
}

/// Lowest column among the heaviest edges of `v` to active vertices, or `None` when
/// that heaviest weight is not finite or any of those edges is NaN; one pass.
fn heaviest<I: Index>(a: CsrRef<'_, I>, v: usize, active: &[bool]) -> Option<usize> {
    let (col, values) = (a.structure().col(), a.values());
    let mut best = f64::NEG_INFINITY;
    let mut lowest: Option<usize> = None;
    for e in a.structure().range(v) {
        let c = col[e].zx();
        if c == v || !active[c] {
            continue;
        }
        let w = values[e];
        if w.is_nan() {
            return None;
        }
        // Exact comparison: ties are bitwise ties of stored values. Neither side is NaN
        // (`w` is checked above, `best` only takes such a `w`), so `None` cannot occur.
        match w.partial_cmp(&best) {
            Some(Ordering::Greater) => {
                best = w;
                lowest = Some(c);
            }
            Some(Ordering::Equal) => lowest = Some(lowest.map_or(c, |l| l.min(c))),
            Some(Ordering::Less) | None => {}
        }
    }
    lowest.filter(|_| best.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Lcg;

    /// The two-pass `heaviest` the one-pass scan replaced.
    fn heaviest_reference<I: Index>(a: CsrRef<'_, I>, v: usize, active: &[bool]) -> Option<usize> {
        let (col, values) = (a.structure().col(), a.values());
        let range = a.structure().range(v);
        let valid = |e: usize| {
            let c = col[e].zx();
            c != v && active[c]
        };
        let mut best = f64::NEG_INFINITY;
        let mut nan = false;
        for e in range.clone().filter(|&e| valid(e)) {
            nan |= values[e].is_nan();
            best = best.max(values[e]);
        }
        if nan || !best.is_finite() {
            return None;
        }
        #[allow(clippy::float_cmp)]
        let achiever = |e: usize| valid(e) && values[e] == best;
        range.filter(|&e| achiever(e)).map(|e| col[e].zx()).min()
    }

    /// The full-recompute round loop the worklist replaced, kept as its oracle.
    fn reference(
        crow: &[u32],
        col: &[u32],
        values: &[f64],
        fine_only: &[bool],
    ) -> Vec<Option<usize>> {
        let n = fine_only.len();
        let a = CsrRef::new((n, n), crow, col, values, Order::Any).unwrap();
        let mut active: Vec<bool> = fine_only.iter().map(|&f| !f).collect();
        let mut match_of: Vec<Option<usize>> = vec![None; n];
        let mut candidate: Vec<Option<usize>> = vec![None; n];
        while active.iter().any(|&a| a) {
            for v in 0..n {
                candidate[v] = if active[v] {
                    heaviest_reference(a, v, &active)
                } else {
                    None
                };
            }
            for v in 0..n {
                if let Some(c) = candidate[v].filter(|&c| candidate[c] == Some(v)) {
                    match_of[v] = Some(c);
                }
            }
            for v in 0..n {
                if candidate[v].is_none() || match_of[v].is_some() {
                    active[v] = false;
                }
            }
        }
        match_of
    }

    /// Seeded symmetric random graph on `n` vertices: few distinct weights (so ties are
    /// common), a stored diagonal, some infinite and NaN weights, a few fine-only vertices.
    fn random_graph(n: usize, seed: u64) -> (Vec<u32>, Vec<u32>, Vec<f64>, Vec<bool>) {
        let mut lcg = Lcg::new(seed);
        let mut draw = |m: u64| (lcg.next_state() >> 33) % m;
        let mut weight = vec![vec![None; n]; n];
        for i in 0..n {
            for j in i..n {
                if draw(4) == 0 {
                    let w = match draw(40) {
                        0 => f64::INFINITY,
                        1 => f64::NEG_INFINITY,
                        2 => f64::NAN,
                        k => f64::from(u32::try_from(k % 7).unwrap()),
                    };
                    weight[i][j] = Some(w);
                    weight[j][i] = Some(w);
                }
            }
        }
        let fine_only = (0..n).map(|_| draw(10) == 0).collect();
        let (mut crow, mut col, mut values) = (vec![0_u32], Vec::new(), Vec::new());
        for row in &weight {
            for (j, w) in row.iter().enumerate() {
                if let Some(w) = w {
                    col.push(u32::try_from(j).unwrap());
                    values.push(*w);
                }
            }
            crow.push(u32::try_from(col.len()).unwrap());
        }
        (crow, col, values, fine_only)
    }

    #[test]
    fn worklist_equals_the_full_round_loop() {
        for seed in 0..200 {
            let (crow, col, values, fine_only) = random_graph(40, seed);
            assert_eq!(
                matching(&crow, &col, &values, &fine_only).unwrap(),
                reference(&crow, &col, &values, &fine_only),
                "seed {seed}"
            );
        }
    }

    /// Path 0-1-2-3 with weights 5, 1, 10 (stored symmetrically).
    fn path() -> (Vec<u32>, Vec<u32>, Vec<f64>) {
        (
            vec![0, 1, 3, 5, 6],
            vec![1, 0, 2, 1, 3, 2],
            vec![5.0, 5.0, 1.0, 1.0, 10.0, 10.0],
        )
    }

    #[test]
    fn matches_the_heavy_edges() {
        let (crow, col, values) = path();
        let m = matching(&crow, &col, &values, &[false; 4]).unwrap();
        assert_eq!(m, vec![Some(1), Some(0), Some(3), Some(2)]);
    }

    #[test]
    fn fine_only_vertices_stay_unmatched() {
        let (crow, col, values) = path();
        let m = matching(&crow, &col, &values, &[false, false, false, true]).unwrap();
        assert_eq!(m, vec![Some(1), Some(0), None, None]);
    }

    #[test]
    fn infinite_weight_deactivates_its_row() {
        let (crow, col, mut values) = path();
        values[4] = f64::INFINITY;
        let m = matching(&crow, &col, &values, &[false; 4]).unwrap();
        assert_eq!(m[2], None);
    }

    /// A 3-cycle of non-symmetric weights: 0 -> 1 -> 2 -> 0, never mutual.
    #[test]
    fn rejects_a_pointer_cycle() {
        let crow = [0_u32, 2, 4, 6];
        let col = [1_u32, 2, 0, 2, 0, 1];
        let values = [3.0, 1.0, 1.0, 3.0, 3.0, 1.0];
        let r = matching(&crow, &col, &values, &[false; 3]);
        assert_eq!(r, Err(NativeError::MatchingStalled { active: 3 }));
    }

    #[test]
    fn rejects_out_of_range_columns() {
        let r = matching(&[0_u32, 1], &[3_u32], &[1.0], &[false]);
        assert_eq!(r, Err(NativeError::Column { position: 0 }));
    }
}
