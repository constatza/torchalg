//! Bindings for the CSR diagonal.

use super::{IndexPair, Indices, slice, with_pair};
use crate::csr_diagonal as core;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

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
    let pair = IndexPair::csr(&crow, &col)?;
    let v = slice("values", &values)?;
    let out = with_pair!(pair, |r, c| py.detach(|| core::diagonal(
        (n_rows, n_cols),
        r,
        c,
        v
    ))?);
    Ok(out.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(csr_diagonal, m)?)
}
