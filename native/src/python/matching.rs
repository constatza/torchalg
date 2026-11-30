//! Bindings for the `BootCMatch` matching.

use super::{IndexPair, Indices, slice, with_pair};
use crate::error::NativeError;
use crate::matching;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

/// `match_of` entry of a vertex that stays unmatched.
const UNMATCHED: i64 = -1;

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
    let pair = IndexPair::csr(&crow, &col)?;
    let v = slice("values", &values)?;
    let f = slice("fine_only", &fine_only)?;
    let m = with_pair!(pair, |r, c| py.detach(|| matching::matching(r, c, v, f))?);
    let match_of = m
        .into_iter()
        .map(|partner| {
            partner.map_or(Ok(UNMATCHED), |p| {
                i64::try_from(p).map_err(|_| NativeError::IndexOverflow)
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(match_of.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bootcmatch_matching, m)?)
}
