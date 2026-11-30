//! Bindings for IC(0).

use super::{Indices, int64, slice};
use crate::ic0::{self, Ic0};
use crate::index::{TorchIndex, unsigned};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

type Factor<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
);

fn run<I: TorchIndex + numpy::Element>(
    py: Python<'_>,
    crow: &PyReadonlyArray1<'_, I>,
    col: &PyReadonlyArray1<'_, I>,
    values: &PyReadonlyArray1<'_, f64>,
    n: usize,
) -> PyResult<Ic0> {
    let r = unsigned("crow", slice("crow", crow)?)?;
    let c = unsigned("col", slice("col", col)?)?;
    let v = slice("values", values)?;
    Ok(py.detach(|| ic0::ic0_from_parts(n, r, c, v))?)
}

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
