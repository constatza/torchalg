//! Bindings for dense IC(0) and ILU(0).

use crate::dense_ic0::dense_ic0;
use crate::dense_ilu0::dense_ilu0;
use crate::error::NativeError;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

/// Runs `kernel` over the matrix without the GIL and returns its `n x n` result.
fn run<'py>(
    py: Python<'py>,
    matrix: &PyReadonlyArray2<'py, f64>,
    kernel: fn(&[f64], usize) -> Result<Vec<f64>, NativeError>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (rows, cols) = (matrix.shape()[0], matrix.shape()[1]);
    if rows != cols {
        return Err(PyValueError::new_err(format!(
            "matrix must be square, got {rows} x {cols}"
        )));
    }
    let a = matrix
        .as_slice()
        .map_err(|_| NativeError::NotContiguous { what: "matrix" })?;
    let out = py.detach(|| kernel(a, rows))?;
    PyArray1::from_vec(py, out).reshape([rows, rows])
}

/// Dense lower IC(0) factor of a square float64 matrix.
///
/// Raises `IC0Breakdown(row, pivot)` on a non-positive pivot.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn dense_ic0_factor<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    run(py, &matrix, dense_ic0)
}

/// Dense packed ILU(0) factor of a square float64 matrix.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn dense_ilu0_factor<'py>(
    py: Python<'py>,
    matrix: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    run(py, &matrix, dense_ilu0)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dense_ic0_factor, m)?)?;
    m.add_function(wrap_pyfunction!(dense_ilu0_factor, m)?)
}
