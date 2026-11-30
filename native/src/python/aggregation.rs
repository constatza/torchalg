//! Bindings for greedy aggregation.

use super::{Indices, slice};
use crate::aggregation;
use crate::index::{TorchIndex, unsigned};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

fn run<I: TorchIndex + numpy::Element>(
    py: Python<'_>,
    crow: &PyReadonlyArray1<'_, I>,
    col: &PyReadonlyArray1<'_, I>,
    n: usize,
) -> PyResult<Vec<i64>> {
    let r = unsigned("crow", slice("crow", crow)?)?;
    let c = unsigned("col", slice("col", col)?)?;
    Ok(py.detach(|| aggregation::standard_aggregation(n, r, c))?)
}

/// Aggregate index per node as an int64 array (`-1` for isolated nodes).
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn standard_aggregation<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    n: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let state = match (&crow, &col) {
        (Indices::I32(r), Indices::I32(c)) => run(py, r, c, n)?,
        (Indices::I64(r), Indices::I64(c)) => run(py, r, c, n)?,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "crow and col must share one index dtype",
            ));
        }
    };
    Ok(state.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(standard_aggregation, m)?)
}
