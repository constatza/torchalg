//! Bindings for ILU(0).

use super::{IndexPair, Indices, int64, slice, with_pair};
use crate::ilu0;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

type Factor<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);

/// `(values, lower_crow, lower_col, lower_values, upper_crow, upper_col, upper_values)`.
///
/// `values` is the combined factor in the input's storage order; the triangles are the
/// unit-lower (explicit unit diagonal) and upper solve operands. Index arrays are int64.
/// Raises `ValueError` when a row stores no diagonal.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn ilu0_factor<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    values: PyReadonlyArray1<'py, f64>,
    n: usize,
) -> PyResult<Factor<'py>> {
    let pair = IndexPair::csr(&crow, &col)?;
    let v = slice("values", &values)?;
    let f = with_pair!(pair, |r, c| py
        .detach(|| ilu0::ilu0_from_parts(n, r, c, v))?);
    Ok((
        f.values.into_pyarray(py),
        int64(py, f.lower_crow)?,
        int64(py, f.lower_col)?,
        f.lower_values.into_pyarray(py),
        int64(py, f.upper_crow)?,
        int64(py, f.upper_col)?,
        f.upper_values.into_pyarray(py),
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ilu0_factor, m)?)
}
