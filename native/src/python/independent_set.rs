//! Bindings for the compatible-relaxation independent set.

use super::index::{TorchIndex, unsigned};
use super::{Indices, slice};
use crate::error::NativeError;
use crate::independent_set as core;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

fn run<I: TorchIndex + numpy::Element>(
    py: Python<'_>,
    crow: &PyReadonlyArray1<'_, I>,
    col: &PyReadonlyArray1<'_, I>,
    order: &[usize],
    eligible: &[bool],
) -> PyResult<Vec<bool>> {
    let r = unsigned("crow", slice("crow", crow)?)?;
    let c = unsigned("col", slice("col", col)?)?;
    let n = eligible.len();
    Ok(py.detach(|| core::independent_set(n, order, eligible, r, c))?)
}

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
    let out = match (&crow, &col) {
        (Indices::I32(r), Indices::I32(c)) => run(py, r, c, &order, eligible)?,
        (Indices::I64(r), Indices::I64(c)) => run(py, r, c, &order, eligible)?,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "crow and col must share one index dtype",
            ));
        }
    };
    Ok(out.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(independent_set, m)?)
}
