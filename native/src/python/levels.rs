//! Bindings for the level schedule.

use super::trsv::triangle;
use super::{IndexPair, Indices, Int64Pair, int64, with_pair};
use crate::levels;
use pyo3::prelude::*;

/// `(row_order, level_sizes)` as int64 arrays for the strict dependency edges.
#[pyfunction]
fn level_schedule<'py>(
    py: Python<'py>,
    dep_row: Indices<'py>,
    dep_col: Indices<'py>,
    n: usize,
    direction: &str,
) -> PyResult<Int64Pair<'py>> {
    let triangle = triangle(direction)?;
    let pair = IndexPair::new(("dep_row", "dep_col"), &dep_row, &dep_col)?;
    let s = with_pair!(pair, |r, c| py
        .detach(|| levels::schedule(r, c, n, triangle))?);
    let (row_order, level_sizes) = s.into_parts();
    Ok((int64(py, row_order)?, int64(py, level_sizes)?))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(level_schedule, m)?)
}
