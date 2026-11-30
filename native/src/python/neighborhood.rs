//! Bindings for the depth neighbourhood.

use super::{IndexPair, Indices, int64, with_pair};
use crate::neighborhood;
use numpy::PyArray1;
use pyo3::prelude::*;

type Int64Pair<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

/// `(crow, col)` as int64 arrays of the off-diagonal depth-`depth` reach.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn depth_neighborhood<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    n: usize,
    depth: usize,
) -> PyResult<Int64Pair<'py>> {
    let reach = with_pair!(IndexPair::csr(&crow, &col)?, |r, c| py
        .detach(|| neighborhood::depth_neighborhood(n, r, c, depth))?);
    Ok((int64(py, reach.crow)?, int64(py, reach.col)?))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(depth_neighborhood, m)?)
}
