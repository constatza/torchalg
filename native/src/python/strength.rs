//! Bindings for strength of connection and its fusion with aggregation.

use super::{IndexPair, Indices, slice, with_pair};
use crate::strength::{self, StrongGraph};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

type Pair<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

/// Evaluates `$kernel(r, c, v)` under `py.detach` over the validated views of `crow`,
/// `col` and `values`, for whichever index width the call carries.
macro_rules! with_views {
    ($py:expr, $crow:expr, $col:expr, $values:expr, $kernel:expr) => {{
        let v = slice("values", &$values)?;
        with_pair!(IndexPair::csr(&$crow, &$col)?, |r, c| $py
            .detach(|| $kernel(r, c, v))?)
    }};
}

fn widen(v: Vec<usize>) -> PyResult<Vec<i64>> {
    v.into_iter()
        .map(|x| i64::try_from(x).map_err(|_| PyValueError::new_err("index overflows int64")))
        .collect()
}

fn graph_arrays(py: Python<'_>, g: StrongGraph) -> PyResult<Pair<'_>> {
    Ok((
        widen(g.crow)?.into_pyarray(py),
        widen(g.col)?.into_pyarray(py),
    ))
}

/// `(crow, col)` int64 of the strong off-diagonal pattern (`|a_ij| / sqrt(d_i d_j) >= theta`).
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn strength_of_connection<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    values: PyReadonlyArray1<'py, f64>,
    n: usize,
    theta: f64,
) -> PyResult<Pair<'py>> {
    let g = with_views!(py, crow, col, values, |r, c, v| {
        strength::strength_of_connection(n, r, c, v, theta)
    });
    graph_arrays(py, g)
}

/// `(crow, col)` int64 of the strong node pattern for one dof per node (`theta_sq = theta ** 2`).
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn node_strength<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    values: PyReadonlyArray1<'py, f64>,
    n: usize,
    theta_sq: f64,
) -> PyResult<Pair<'py>> {
    let g = with_views!(py, crow, col, values, |r, c, v| {
        strength::node_strength(n, r, c, v, theta_sq)
    });
    graph_arrays(py, g)
}

/// Aggregate index per node (int64, `-1` isolated) of the strength graph of the matrix.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn strength_aggregation<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    values: PyReadonlyArray1<'py, f64>,
    n: usize,
    theta: f64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let aggregate = with_views!(py, crow, col, values, |r, c, v| {
        strength::strength_aggregation(n, r, c, v, theta)
    });
    Ok(aggregate.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(strength_of_connection, m)?)?;
    m.add_function(wrap_pyfunction!(node_strength, m)?)?;
    m.add_function(wrap_pyfunction!(strength_aggregation, m)?)
}
