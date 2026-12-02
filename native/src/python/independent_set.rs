//! Bindings for the compatible-relaxation independent set.

use super::{IndexPair, Indices, slice, with_pair};
use crate::independent_set as core;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

/// Boolean mask of the compatible-relaxation independent set (see `core::independent_set`).
#[pyfunction]
fn independent_set<'py>(
    py: Python<'py>,
    measure: PyReadonlyArray1<'py, f64>,
    eligible: PyReadonlyArray1<'py, bool>,
    fine: PyReadonlyArray1<'py, bool>,
    crow: Indices<'py>,
    col: Indices<'py>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let measure = slice("measure", &measure)?;
    let eligible = slice("eligible", &eligible)?;
    let fine = slice("fine", &fine)?;
    let n = eligible.len();
    let out = with_pair!(IndexPair::csr(&crow, &col)?, |r, c| py
        .detach(|| core::independent_set(n, measure, eligible, fine, r, c))?);
    Ok(out.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(independent_set, m)?)
}
