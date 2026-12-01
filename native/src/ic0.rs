//! Zero-fill incomplete Cholesky, analysis and numeric factorization in one pass.
#![forbid(unsafe_code)]

use crate::csr;
use crate::error::NativeError;
use faer::Index;
use faer::sparse::SparseRowMatRef;

/// The lower factor `L`, its transpose's structure and the permutation relating them.
#[derive(Debug, PartialEq)]
pub struct Ic0 {
    /// Row pointer of `L`.
    pub crow: Vec<usize>,
    /// Column indices of `L`, ascending per row, diagonal last.
    pub col: Vec<usize>,
    /// Values of `L` in storage order.
    pub values: Vec<f64>,
    /// Row pointer of `L.T`.
    pub upper_crow: Vec<usize>,
    /// Column indices of `L.T`.
    pub upper_col: Vec<usize>,
    /// `L.T.values() == L.values()[transpose_perm]`.
    pub transpose_perm: Vec<usize>,
}

/// The lower pattern: stored entries with `col <= row` and `|value| > 0`.
struct Lower {
    crow: Vec<usize>,
    col: Vec<usize>,
    values: Vec<f64>,
}

impl Lower {
    /// The position of `row`'s diagonal, if its last entry is on the diagonal.
    fn diagonal_position(&self, row: usize) -> Option<usize> {
        let end = self.crow[row + 1];
        (self.col[self.crow[row]..end].last() == Some(&row)).then(|| end - 1)
    }

    /// The stored diagonal of `row`, if its last entry is on the diagonal.
    fn diagonal(&self, row: usize) -> Option<f64> {
        self.diagonal_position(row).map(|p| self.values[p])
    }
}

/// `sum_k l_ik l_jk` over the ascending columns `k < j` of row `j` that row `i` also
/// stores; `slot[k]` is row `i`'s position of column `k`. Every such position precedes the
/// one being computed (columns ascend), so this is the merge over row `i`'s earlier
/// entries, summed in the same column order.
fn common_dot(lower: &Lower, slot: &[Option<usize>], j: usize) -> f64 {
    let mut dot = 0.0;
    for right in lower.crow[j]..lower.crow[j + 1] {
        let k = lower.col[right];
        if k >= j {
            break;
        }
        if let Some(left) = slot[k] {
            dot += lower.values[left] * lower.values[right];
        }
    }
    dot
}

fn lower_pattern<I: Index>(matrix: SparseRowMatRef<'_, I, f64>) -> Lower {
    let n = matrix.nrows();
    let mut lower = Lower {
        crow: Vec::with_capacity(n + 1),
        col: Vec::new(),
        values: Vec::new(),
    };
    lower.crow.push(0);
    for row in 0..n {
        for (c, &v) in matrix.col_idx_of_row(row).zip(matrix.val_of_row(row)) {
            // `abs() > 0` is false for NaN, so NaN drops out like an explicit zero.
            if c <= row && v.abs() > 0.0 {
                lower.col.push(c);
                lower.values.push(v);
            }
        }
        lower.crow.push(lower.col.len());
    }
    lower
}

/// Lowest `(level, row)` among rows whose pivot is not positive.
struct Flagged {
    level: usize,
    row: usize,
    pivot: f64,
}

impl Flagged {
    /// Whether `self` has the smaller `(level, row)`.
    fn precedes(&self, other: &Flagged) -> bool {
        (self.level, self.row) < (other.level, other.row)
    }

    /// Keeps the smaller of `kept` and `self`.
    fn keep_lowest(self, kept: &mut Option<Flagged>) {
        if kept.as_ref().is_none_or(|k| self.precedes(k)) {
            *kept = Some(self);
        }
    }
}

/// IC(0) of the lower triangle of `matrix`, rows in ascending order.
///
/// Row `i` of `L` is `l_ij = (a_ij - sum_k l_ik l_jk) / l_jj` over the ascending
/// common earlier columns `k`, then `l_ii = sqrt(a_ii - sum_d l_id^2)` with the
/// squares accumulated sequentially in column order. The pattern is the lower entries
/// with `|value| > 0`. A row without a stored non-zero diagonal is treated as having
/// `a_ii = 0`, which always breaks down.
///
/// # Errors
/// An invalid CSR structure; [`NativeError::Ic0Breakdown`] for the flagged row with
/// the smallest `(level, row)` (a pivot `<= 0.0`; NaN is not flagged), `level` being the
/// row's forward dependency level; [`NativeError::MissingDiagonal`] for a missing
/// diagonal whose NaN pivot escaped the breakdown flag.
fn ic0<I: Index>(matrix: SparseRowMatRef<'_, I, f64>) -> Result<Ic0, NativeError> {
    let n = matrix.nrows();
    let mut lower = lower_pattern(matrix);
    let mut level = vec![0_usize; n];
    let mut flagged: Option<Flagged> = None;
    let mut missing: Option<usize> = None;
    // `slot[k]`: the position of column `k` in row `i`'s off-diagonal entries, if stored.
    let mut slot: Vec<Option<usize>> = vec![None; n];

    for i in 0..n {
        let start = lower.crow[i];
        let diagonal = lower.diagonal_position(i);
        let off_end = diagonal.unwrap_or(lower.crow[i + 1]);
        for p in start..off_end {
            slot[lower.col[p]] = Some(p);
        }
        let mut dot_diag = 0.0;
        let mut row_level = 0;
        for p in start..off_end {
            let j = lower.col[p];
            row_level = row_level.max(level[j] + 1);
            let dot = common_dot(&lower, &slot, j);
            // Row j is flagged or reported missing when it stores no diagonal.
            let diag_j = lower.diagonal(j).unwrap_or(f64::NAN);
            let l_ij = (lower.values[p] - dot) / diag_j;
            lower.values[p] = l_ij;
            dot_diag += l_ij * l_ij;
        }
        for p in start..off_end {
            slot[lower.col[p]] = None;
        }
        level[i] = row_level;
        let a_ii = diagonal.map_or(0.0, |d| lower.values[d]);
        let pivot = a_ii - dot_diag;
        match diagonal {
            Some(d) => lower.values[d] = pivot.sqrt(),
            None => {
                missing.get_or_insert(i);
            }
        }
        if pivot <= 0.0 {
            let row = Flagged {
                level: row_level,
                row: i,
                pivot,
            };
            row.keep_lowest(&mut flagged);
        }
    }
    if let Some(f) = flagged {
        return Err(NativeError::Ic0Breakdown {
            row: f.row,
            pivot: f.pivot,
        });
    }
    if let Some(row) = missing {
        return Err(NativeError::MissingDiagonal { row });
    }
    Ok(with_transpose(lower, n))
}

/// Attaches `L.T`'s structure: a stable counting sort of the entries by column.
fn with_transpose(lower: Lower, n: usize) -> Ic0 {
    let nnz = lower.col.len();
    let mut upper_crow = vec![0_usize; n + 1];
    for &c in &lower.col {
        upper_crow[c + 1] += 1;
    }
    for c in 0..n {
        upper_crow[c + 1] += upper_crow[c];
    }
    let mut next = upper_crow.clone();
    let mut upper_col = vec![0_usize; nnz];
    let mut transpose_perm = vec![0_usize; nnz];
    for row in 0..n {
        for p in lower.crow[row]..lower.crow[row + 1] {
            let slot = &mut next[lower.col[p]];
            upper_col[*slot] = row;
            transpose_perm[*slot] = p;
            *slot += 1;
        }
    }
    Ic0 {
        crow: lower.crow,
        col: lower.col,
        values: lower.values,
        upper_crow,
        upper_col,
        transpose_perm,
    }
}

/// Validated entry point for raw CSR arrays of an `n x n` matrix.
///
/// # Errors
/// As [`csr::csr`] and [`ic0`].
pub fn ic0_from_parts<I: Index>(
    n: usize,
    crow: &[I],
    col: &[I],
    values: &[f64],
) -> Result<Ic0, NativeError> {
    ic0(csr::csr((n, n), crow, col, values)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The merge-intersection factor the dense marker replaced: values of `L` only, for
    /// a matrix that does not break down.
    fn reference_values(crow: &[u32], col: &[u32], values: &[f64], n: usize) -> Vec<f64> {
        let mut lower = lower_pattern(csr::csr((n, n), crow, col, values).unwrap());
        for i in 0..n {
            let (start, end) = (lower.crow[i], lower.crow[i + 1]);
            let mut dot_diag = 0.0;
            for p in start..end - 1 {
                let j = lower.col[p];
                let (mut left, mut right) = (start, lower.crow[j]);
                let mut dot = 0.0;
                while left < p && right < lower.crow[j + 1] {
                    match lower.col[left].cmp(&lower.col[right]) {
                        std::cmp::Ordering::Less => left += 1,
                        std::cmp::Ordering::Greater => right += 1,
                        std::cmp::Ordering::Equal => {
                            dot += lower.values[left] * lower.values[right];
                            left += 1;
                            right += 1;
                        }
                    }
                }
                let l_ij = (lower.values[p] - dot) / lower.diagonal(j).unwrap();
                lower.values[p] = l_ij;
                dot_diag += l_ij * l_ij;
            }
            lower.values[end - 1] = (lower.values[end - 1] - dot_diag).sqrt();
        }
        lower.values
    }

    /// Seeded symmetric, diagonally dominant matrix with a random pattern of `n` rows.
    fn random_spd(n: usize, seed: u64) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
        let mut state = seed;
        let mut draw = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
            unit
        };
        let mut dense = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..i {
                if draw() < 0.08 {
                    let v = draw() - 0.5;
                    dense[i][j] = v;
                    dense[j][i] = v;
                }
            }
        }
        let (mut crow, mut col, mut values) = (vec![0_u32], Vec::new(), Vec::new());
        for (i, row) in dense.iter().enumerate() {
            let off: f64 = row.iter().map(|v: &f64| v.abs()).sum();
            for (j, &v) in row.iter().enumerate() {
                if i == j || v != 0.0 {
                    col.push(u32::try_from(j).unwrap());
                    values.push(if i == j { off + 1.0 + draw() } else { v });
                }
            }
            crow.push(u32::try_from(col.len()).unwrap());
        }
        (crow, col, values)
    }

    #[test]
    fn marker_equals_the_merge_intersection_bitwise() {
        for seed in 0..20 {
            let n = 150;
            let (crow, col, values) = random_spd(n, seed);
            let got = ic0_from_parts(n, &crow, &col, &values).unwrap().values;
            let want = reference_values(&crow, &col, &values, n);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "seed {seed}");
        }
    }

    /// 1-D Laplacian `tridiag(-1, 2, -1)` of order 3.
    fn laplacian() -> (Vec<u32>, Vec<u32>, Vec<f64>) {
        (
            vec![0, 2, 5, 7],
            vec![0, 1, 0, 1, 2, 1, 2],
            vec![2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0],
        )
    }

    #[test]
    fn tridiagonal_ic0_is_the_exact_cholesky() {
        let (crow, col, v) = laplacian();
        let f = ic0_from_parts(3, &crow, &col, &v).unwrap();
        assert_eq!(f.crow, vec![0, 1, 3, 5]);
        assert_eq!(f.col, vec![0, 0, 1, 1, 2]);
        let l10 = -1.0 / 2.0_f64.sqrt();
        let l11 = (2.0 - l10 * l10).sqrt();
        let l21 = -1.0 / l11;
        let l22 = (2.0 - l21 * l21).sqrt();
        assert_eq!(f.values, vec![2.0_f64.sqrt(), l10, l11, l21, l22]);
        assert_eq!(f.upper_crow, vec![0, 2, 4, 5]);
        assert_eq!(f.upper_col, vec![0, 1, 1, 2, 2]);
        assert_eq!(f.transpose_perm, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn explicit_zero_and_upper_entries_leave_the_pattern() {
        let crow = [0_u32, 2, 4];
        let col = [0_u32, 1, 0, 1];
        let f = ic0_from_parts(2, &crow, &col, &[4.0, 0.0, 0.0, 4.0]).unwrap();
        assert_eq!(f.col, vec![0, 1]);
        assert_eq!(f.values, vec![2.0, 2.0]);
    }

    #[test]
    fn breakdown_names_the_smallest_level_then_row() {
        // Diagonal-only matrix: rows 1 and 2 both break at level 0; row 1 wins.
        let crow = [0_u32, 1, 2, 3];
        let col = [0_u32, 1, 2];
        let err = ic0_from_parts(3, &crow, &col, &[1.0, -2.0, -3.0]).unwrap_err();
        assert_eq!(
            err,
            NativeError::Ic0Breakdown {
                row: 1,
                pivot: -2.0
            }
        );
    }

    #[test]
    fn nan_pivot_is_not_flagged() {
        let inf = f64::INFINITY;
        let f = ic0_from_parts(2, &[0_u32, 1, 3], &[0, 0, 1], &[inf, inf, 1.0]).unwrap();
        assert!(f.values[2].is_nan());
    }

    #[test]
    fn missing_diagonal_breaks_down() {
        let err = ic0_from_parts(1, &[0_u32, 0], &[], &[]).unwrap_err();
        assert_eq!(err, NativeError::Ic0Breakdown { row: 0, pivot: 0.0 });
    }

    #[test]
    fn rejects_unsorted_columns() {
        let err = ic0_from_parts(2, &[0_u32, 1, 3], &[0, 1, 0], &[1.0; 3]).unwrap_err();
        assert_eq!(err, NativeError::UnsortedRow { row: 1 });
    }
}
