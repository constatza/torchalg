//! Bindings for the level schedule.

use super::{Indices, int64, slice};
use crate::index::{TorchIndex, unsigned};
use crate::levels::{self, Direction};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

type Int64Pair<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

fn run<I: TorchIndex + numpy::Element>(
    py: Python<'_>,
    dep_row: &PyReadonlyArray1<'_, I>,
    dep_col: &PyReadonlyArray1<'_, I>,
    n: usize,
    direction: Direction,
) -> PyResult<levels::Schedule> {
    let r = unsigned("dep_row", slice("dep_row", dep_row)?)?;
    let c = unsigned("dep_col", slice("dep_col", dep_col)?)?;
    Ok(py.detach(|| levels::schedule(r, c, n, direction))?)
}

/// `(row_order, level_sizes)` as int64 arrays for the strict dependency edges.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn level_schedule<'py>(
    py: Python<'py>,
    dep_row: Indices<'py>,
    dep_col: Indices<'py>,
    n: usize,
    direction: &str,
) -> PyResult<Int64Pair<'py>> {
    let direction = match direction {
        "forward" => Direction::Forward,
        "backward" => Direction::Backward,
        other => {
            return Err(PyValueError::new_err(format!(
                "direction must be 'forward' or 'backward', got {other:?}"
            )));
        }
    };
    let s = match (&dep_row, &dep_col) {
        (Indices::I32(r), Indices::I32(c)) => run(py, r, c, n, direction)?,
        (Indices::I64(r), Indices::I64(c)) => run(py, r, c, n, direction)?,
        _ => {
            return Err(PyValueError::new_err(
                "dep_row and dep_col must share one index dtype",
            ));
        }
    };
    Ok((int64(py, s.row_order)?, int64(py, s.level_sizes)?))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(level_schedule, m)?)
}
