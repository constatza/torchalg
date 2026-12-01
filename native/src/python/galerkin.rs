//! Bindings for the AMG setup products: the smoothed prolongation and the Galerkin operator.

use super::CsrArg;
use crate::csr::Csr;
use crate::galerkin::galerkin as galerkin_product;
use crate::sa;
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

/// int64 `crow` and `col` and the float64 values of a CSR result.
type CsrArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
);

fn arrays(py: Python<'_>, csr: Csr) -> CsrArrays<'_> {
    let (crow, col, values) = csr.into_parts();
    let wide = |v: Vec<u32>| v.into_iter().map(i64::from).collect::<Vec<_>>();
    (
        wide(crow).into_pyarray(py),
        wide(col).into_pyarray(py),
        values.into_pyarray(py),
    )
}

/// `(crow, col, values)` of the Galerkin operator `Pᵀ A P`, columns ascending, int64
/// indices.
///
/// Raises `ValueError` on a CSR violation, a non-square `matrix` or a `prolongation`
/// without one row per row of `matrix`.
#[pyfunction]
fn galerkin<'py>(
    py: Python<'py>,
    prolongation: CsrArg<'py>,
    matrix: CsrArg<'py>,
) -> PyResult<CsrArrays<'py>> {
    let coarse = matrix
        .with_view(|a| prolongation.with_view(|p| Ok(py.detach(|| galerkin_product(a, p))?)))?;
    Ok(arrays(py, coarse))
}

/// `(crow, col, values)` of `P0 - omega D⁻¹ A P0`, a diagonal entry at most `near_zero` in
/// magnitude read as 1; columns ascending, int64 indices.
///
/// Raises `ValueError` on a CSR violation, a non-square `matrix`, a `tentative` without one
/// row per row of `matrix` or with a row not strictly ascending.
#[pyfunction]
fn smoothed_prolongation<'py>(
    py: Python<'py>,
    matrix: CsrArg<'py>,
    tentative: CsrArg<'py>,
    omega: f64,
    near_zero: f64,
) -> PyResult<CsrArrays<'py>> {
    let prolongation = matrix.with_view(|a| {
        tentative
            .with_view(|t| Ok(py.detach(|| sa::smoothed_prolongation(a, t, omega, near_zero))?))
    })?;
    Ok(arrays(py, prolongation))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(galerkin, m)?)?;
    m.add_function(wrap_pyfunction!(smoothed_prolongation, m)?)
}
