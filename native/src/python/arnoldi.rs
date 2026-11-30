//! Bindings for the Arnoldi Krylov loop.

use super::multigrid::CsrArg;
use super::slice;
use crate::arnoldi::arnoldi as run;
use crate::par::install;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;

/// The flat basis and Hessenberg arrays.
type KrylovArrays<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// `steps` Arnoldi steps of the int32-indexed CSR `matrix` from the unit vector `first`
/// on the shared pool of `threads` threads: the row-major basis, `(steps + 1) * n`
/// entries, and Hessenberg matrix, `(steps + 1) * steps` entries, both flat.
///
/// Raises `ValueError` on a CSR violation, a non-square matrix, a start of the wrong
/// length or zero threads.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn arnoldi<'py>(
    py: Python<'py>,
    matrix: CsrArg<'py>,
    first: PyReadonlyArray1<'py, f64>,
    steps: usize,
    threads: usize,
) -> PyResult<KrylovArrays<'py>> {
    let threads = super::threads(threads)?;
    let a = matrix.owned()?;
    let first = slice("first", &first)?;
    let krylov = py.detach(|| install(threads, || run(&a, first, steps)))?;
    Ok((
        krylov.basis.into_pyarray(py),
        krylov.hessenberg.into_pyarray(py),
    ))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(arnoldi, m)?)
}
