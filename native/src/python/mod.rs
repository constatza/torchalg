//! The Python boundary: the only code using pyo3, numpy and ndarray.
//!
//! Each kernel's bindings live in their own submodule exposing
//! `register(m)`; shared conversion helpers live here.

mod aggregation;
mod csr_diagonal;
mod dense;
mod ic0;
mod ilu0;
mod independent_set;
mod levels;
mod matching;
mod neighborhood;
mod strength;
mod trsv;

use crate::error::NativeError;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{create_exception, exceptions::PyValueError, prelude::*};

create_exception!(
    torchalg._rust,
    IC0Breakdown,
    PyValueError,
    "args: (row, pivot)"
);

impl From<NativeError> for PyErr {
    fn from(e: NativeError) -> Self {
        match e {
            NativeError::Ic0Breakdown { row, pivot } => IC0Breakdown::new_err((row, pivot)),
            other => PyValueError::new_err(other.to_string()),
        }
    }
}

/// int32 or int64 index arrays; the arrays of one call share a width.
#[derive(FromPyObject)]
pub(crate) enum Indices<'py> {
    /// torch.int32 indices.
    I32(PyReadonlyArray1<'py, i32>),
    /// torch.int64 indices.
    I64(PyReadonlyArray1<'py, i64>),
}

/// Contiguous slice view of a 1-D array.
pub(crate) fn slice<'a, T: numpy::Element>(
    what: &'static str,
    a: &'a PyReadonlyArray1<'_, T>,
) -> Result<&'a [T], NativeError> {
    a.as_slice()
        .map_err(|_| NativeError::NotContiguous { what })
}

/// Widens `usize` results to an int64 array.
pub(crate) fn int64(
    py: Python<'_>,
    v: Vec<usize>,
) -> Result<Bound<'_, PyArray1<i64>>, NativeError> {
    let wide = v
        .into_iter()
        .map(|x| i64::try_from(x).map_err(|_| NativeError::IndexOverflow))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(wide.into_pyarray(py))
}

/// Reports the Cargo profile the extension was compiled with.
#[pyfunction]
fn build_profile() -> &'static str {
    if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    }
}

#[pymodule]
#[pyo3(name = "_rust")]
fn rust_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_profile, m)?)?;
    m.add("IC0Breakdown", m.py().get_type::<IC0Breakdown>())?;
    aggregation::register(m)?;
    dense::register(m)?;
    csr_diagonal::register(m)?;
    independent_set::register(m)?;
    ic0::register(m)?;
    ilu0::register(m)?;
    levels::register(m)?;
    matching::register(m)?;
    neighborhood::register(m)?;
    strength::register(m)?;
    trsv::register(m)?;
    Ok(())
}
