//! Bindings for the compatible-relaxation independent set.

use super::index::unsigned;
use super::{IndexPair, Indices, slice, with_pair};
use crate::error::NativeError;
use crate::independent_set as core;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

/// Boolean mask of the greedy independent set visited in `order` (int64 node ids).
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn independent_set<'py>(
    py: Python<'py>,
    order: PyReadonlyArray1<'py, i64>,
    eligible: PyReadonlyArray1<'py, bool>,
    crow: Indices<'py>,
    col: Indices<'py>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let order = unsigned("order", slice("order", &order)?)?
        .iter()
        .map(|&i| usize::try_from(i).map_err(|_| NativeError::IndexOverflow))
        .collect::<Result<Vec<_>, _>>()?;
    let eligible = slice("eligible", &eligible)?;
    let n = eligible.len();
    let out = with_pair!(IndexPair::csr(&crow, &col)?, |r, c| py
        .detach(|| core::independent_set(n, &order, eligible, r, c))?);
    Ok(out.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(independent_set, m)?)
}
