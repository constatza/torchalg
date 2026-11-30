//! Bindings for the `BootCMatch` matching.

use super::index::{TorchIndex, unsigned};
use super::{Indices, slice};
use crate::matching;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

fn run<I: TorchIndex + numpy::Element>(
    py: Python<'_>,
    crow: &PyReadonlyArray1<'_, I>,
    col: &PyReadonlyArray1<'_, I>,
    values: &PyReadonlyArray1<'_, f64>,
    fine_only: &PyReadonlyArray1<'_, bool>,
) -> PyResult<Vec<i64>> {
    let r = unsigned("crow", slice("crow", crow)?)?;
    let c = unsigned("col", slice("col", col)?)?;
    let v = slice("values", values)?;
    let f = slice("fine_only", fine_only)?;
    Ok(py.detach(|| matching::matching(r, c, v, f))?)
}

/// `match_of` (int64, `-1` unmatched) for the weight matrix; `n` is `len(fine_only)`.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn bootcmatch_matching<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    values: PyReadonlyArray1<'py, f64>,
    fine_only: PyReadonlyArray1<'py, bool>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let m = match (&crow, &col) {
        (Indices::I32(r), Indices::I32(c)) => run(py, r, c, &values, &fine_only)?,
        (Indices::I64(r), Indices::I64(c)) => run(py, r, c, &values, &fine_only)?,
        _ => {
            return Err(PyValueError::new_err(
                "crow and col must share one index dtype",
            ));
        }
    };
    Ok(m.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bootcmatch_matching, m)?)
}
