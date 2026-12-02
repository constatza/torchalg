//! Bindings for the depth neighbourhood and the least-squares candidates built on it.

use super::{IndexPair, Indices, Int64Pair, int64, slice, with_pair};
use crate::neighborhood;
use crate::par::install;
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

/// `(crow, col)` as int64 arrays of the off-diagonal depth-`depth` reach, rows expanded on
/// the shared pool of `threads` threads (the same output on any count).
#[pyfunction]
fn depth_neighborhood<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    n: usize,
    depth: usize,
    threads: usize,
) -> PyResult<Int64Pair<'py>> {
    let threads = super::threads(threads)?;
    let reach = with_pair!(IndexPair::csr(&crow, &col)?, |r, c| py.detach(|| {
        install(threads, || neighborhood::depth_neighborhood(n, r, c, depth))
    })?);
    Ok((int64(py, reach.crow)?, int64(py, reach.col)?))
}

/// `(local_row, col)` int64 pairs: each fine row's coarse depth-`depth` reach, sorted by
/// row then column, on the shared pool of `threads` threads.
#[pyfunction]
fn ls_candidates<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    coarse_mask: PyReadonlyArray1<'py, bool>,
    depth: usize,
    threads: usize,
) -> PyResult<Int64Pair<'py>> {
    let threads = super::threads(threads)?;
    let mask = slice("coarse_mask", &coarse_mask)?;
    let n = mask.len();
    let (row, column) = with_pair!(IndexPair::csr(&crow, &col)?, |r, c| py.detach(|| {
        install(threads, || {
            neighborhood::ls_candidates(n, r, c, mask, depth)
        })
    })?);
    Ok((int64(py, row)?, int64(py, column)?))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(depth_neighborhood, m)?)?;
    m.add_function(wrap_pyfunction!(ls_candidates, m)?)
}
