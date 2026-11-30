//! Bindings for the CSR diagonal.

use super::index::{TorchIndex, unsigned};
use super::{Indices, slice};
use crate::csr_diagonal as core;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

fn run<I: TorchIndex + numpy::Element>(
    py: Python<'_>,
    crow: &PyReadonlyArray1<'_, I>,
    col: &PyReadonlyArray1<'_, I>,
    values: &[f64],
    shape: (usize, usize),
) -> PyResult<Vec<f64>> {
    let r = unsigned("crow", slice("crow", crow)?)?;
    let c = unsigned("col", slice("col", col)?)?;
    Ok(py.detach(|| core::diagonal(shape, r, c, values))?)
}

/// float64 diagonal of an `n_rows x n_cols` CSR matrix (`0.0` where no diagonal entry is
/// stored).
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn csr_diagonal<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    values: PyReadonlyArray1<'py, f64>,
    n_rows: usize,
    n_cols: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let values = slice("values", &values)?;
    let out = match (&crow, &col) {
        (Indices::I32(r), Indices::I32(c)) => run(py, r, c, values, (n_rows, n_cols))?,
        (Indices::I64(r), Indices::I64(c)) => run(py, r, c, values, (n_rows, n_cols))?,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "crow and col must share one index dtype",
            ));
        }
    };
    Ok(out.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(csr_diagonal, m)?)
}
