//! Bindings for ILU(0).

use super::index::{TorchIndex, unsigned};
use super::{Indices, int64, slice};
use crate::ilu0::{self, Ilu0};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

type Factor<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);

fn run<I: TorchIndex + numpy::Element>(
    py: Python<'_>,
    crow: &PyReadonlyArray1<'_, I>,
    col: &PyReadonlyArray1<'_, I>,
    values: &PyReadonlyArray1<'_, f64>,
    n: usize,
) -> PyResult<Ilu0> {
    let r = unsigned("crow", slice("crow", crow)?)?;
    let c = unsigned("col", slice("col", col)?)?;
    let v = slice("values", values)?;
    Ok(py.detach(|| ilu0::ilu0_from_parts(n, r, c, v))?)
}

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
    let f = match (&crow, &col) {
        (Indices::I32(r), Indices::I32(c)) => run(py, r, c, &values, n)?,
        (Indices::I64(r), Indices::I64(c)) => run(py, r, c, &values, n)?,
        _ => {
            return Err(PyValueError::new_err(
                "crow and col must share one index dtype",
            ));
        }
    };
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
