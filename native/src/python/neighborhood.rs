//! Bindings for the depth neighbourhood.

use super::index::{TorchIndex, unsigned};
use super::{Indices, int64, slice};
use crate::neighborhood::{self, Reach};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

type Int64Pair<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

fn run<I: TorchIndex + numpy::Element>(
    py: Python<'_>,
    crow: &PyReadonlyArray1<'_, I>,
    col: &PyReadonlyArray1<'_, I>,
    n: usize,
    depth: usize,
) -> PyResult<Reach> {
    let r = unsigned("crow", slice("crow", crow)?)?;
    let c = unsigned("col", slice("col", col)?)?;
    Ok(py.detach(|| neighborhood::depth_neighborhood(n, r, c, depth))?)
}

/// `(crow, col)` as int64 arrays of the off-diagonal depth-`depth` reach.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn depth_neighborhood<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    n: usize,
    depth: usize,
) -> PyResult<Int64Pair<'py>> {
    let reach = match (&crow, &col) {
        (Indices::I32(r), Indices::I32(c)) => run(py, r, c, n, depth)?,
        (Indices::I64(r), Indices::I64(c)) => run(py, r, c, n, depth)?,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "crow and col must share one index dtype",
            ));
        }
    };
    Ok((int64(py, reach.crow)?, int64(py, reach.col)?))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(depth_neighborhood, m)?)
}
