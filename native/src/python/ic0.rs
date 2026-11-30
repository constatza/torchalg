//! Bindings for IC(0).

use super::{IndexPair, Indices, int64, slice, with_pair};
use crate::ic0;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

type Factor<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
);

/// `(crow, col, values, upper_crow, upper_col, transpose_perm)` of the IC(0) factor `L`.
///
/// Index arrays are int64. Raises `IC0Breakdown(row, pivot)` on a non-positive pivot.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn ic0_factor<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    values: PyReadonlyArray1<'py, f64>,
    n: usize,
) -> PyResult<Factor<'py>> {
    let pair = IndexPair::csr(&crow, &col)?;
    let v = slice("values", &values)?;
    let f = with_pair!(pair, |r, c| py
        .detach(|| ic0::ic0_from_parts(n, r, c, v))?);
    Ok((
        int64(py, f.crow)?,
        int64(py, f.col)?,
        f.values.into_pyarray(py),
        int64(py, f.upper_crow)?,
        int64(py, f.upper_col)?,
        int64(py, f.transpose_perm)?,
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ic0_factor, m)?)
}
