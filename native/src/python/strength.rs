//! Bindings for strength of connection and its fusion with aggregation.

use super::{Indices, Int64Pair, int64, with_csr};
use crate::csr::Pattern;
use crate::strength;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

fn graph_arrays(py: Python<'_>, g: Pattern) -> PyResult<Int64Pair<'_>> {
    Ok((int64(py, g.crow)?, int64(py, g.col)?))
}

/// `(crow, col)` int64 of the strong off-diagonal pattern (`|a_ij| / sqrt(d_i d_j) >= theta`).
#[pyfunction]
fn strength_of_connection<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    values: PyReadonlyArray1<'py, f64>,
    n: usize,
    theta: f64,
) -> PyResult<Int64Pair<'py>> {
    let g = with_csr!(py, crow, col, values, |r, c, v| {
        strength::strength_of_connection(n, r, c, v, theta)
    });
    graph_arrays(py, g)
}

/// `(crow, col)` int64 of the strong node pattern for one dof per node (`theta_sq = theta ** 2`).
#[pyfunction]
fn node_strength<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    values: PyReadonlyArray1<'py, f64>,
    n: usize,
    theta_sq: f64,
) -> PyResult<Int64Pair<'py>> {
    let g = with_csr!(py, crow, col, values, |r, c, v| {
        strength::node_strength(n, r, c, v, theta_sq)
    });
    graph_arrays(py, g)
}

/// Aggregate index per node (int64, `-1` isolated) of the strength graph of the matrix.
#[pyfunction]
fn strength_aggregation<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    values: PyReadonlyArray1<'py, f64>,
    n: usize,
    theta: f64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let aggregate = with_csr!(py, crow, col, values, |r, c, v| {
        strength::strength_aggregation(n, r, c, v, theta)
    });
    Ok(aggregate.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(strength_of_connection, m)?)?;
    m.add_function(wrap_pyfunction!(node_strength, m)?)?;
    m.add_function(wrap_pyfunction!(strength_aggregation, m)?)
}
