//! Bindings for greedy aggregation.

use super::{IndexPair, Indices, with_pair};
use crate::aggregation;
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

/// Aggregate index per node as an int64 array (`-1` for isolated nodes).
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn standard_aggregation<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    n: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let state = with_pair!(IndexPair::csr(&crow, &col)?, |r, c| py
        .detach(|| aggregation::standard_aggregation(n, r, c))?);
    Ok(state.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(standard_aggregation, m)?)
}
