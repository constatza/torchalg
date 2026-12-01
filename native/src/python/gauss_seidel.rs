//! Bindings for the prepared symmetric Gauss-Seidel.

use super::{Handle, Indices, prepare, slice, with_handle};
use crate::error::NativeError;
use crate::gauss_seidel::SymmetricGaussSeidel;
use ndarray::{Array2, ArrayView1};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::borrow::Cow;

/// A validated, immutable CSR matrix that applies symmetric Gauss-Seidel sweeps.
#[pyclass(frozen, name = "GaussSeidel")]
pub struct GaussSeidel {
    handle: Handle<SymmetricGaussSeidel<u32>, SymmetricGaussSeidel<u64>>,
}

#[pymethods]
impl GaussSeidel {
    /// Applies `steps` symmetric iterations from `x` (float64, `(n, k)`; `None` for zero),
    /// one column at a time.
    ///
    /// `active`, a boolean `(n,)` mask, freezes every row outside it at its starting value.
    #[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
    #[pyo3(signature = (rhs, x, steps, active=None))]
    fn smooth<'py>(
        &self,
        py: Python<'py>,
        rhs: PyReadonlyArray2<'py, f64>,
        x: Option<PyReadonlyArray2<'py, f64>>,
        steps: usize,
        active: Option<PyReadonlyArray1<'py, bool>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let b = rhs.as_array();
        let start = x.as_ref().map(PyReadonlyArray2::as_array);
        if start.as_ref().is_some_and(|s| s.dim() != b.dim()) {
            return Err(PyValueError::new_err("rhs and x must share one shape"));
        }
        let mask = active.as_ref().map(|a| slice("active", a)).transpose()?;
        let (n, k) = b.dim();
        if k == 1 {
            let x_col = start.as_ref().map(|s| contiguous(&s.column(0)));
            let swept = py.detach(|| {
                with_handle!(&self.handle, |g| g.smooth(
                    &contiguous(&b.column(0)),
                    x_col.as_deref(),
                    steps,
                    mask
                ))
            })?;
            let out = Array2::from_shape_vec((n, 1), swept).expect("n x 1 holds n entries");
            return Ok(out.into_pyarray(py));
        }
        let mut out = Array2::zeros(b.dim());
        py.detach(|| -> Result<(), NativeError> {
            for (column, mut out_col) in out.columns_mut().into_iter().enumerate() {
                let b_col = contiguous(&b.column(column));
                let x_col = start.as_ref().map(|s| contiguous(&s.column(column)));
                let swept = with_handle!(&self.handle, |g| g.smooth(
                    &b_col,
                    x_col.as_deref(),
                    steps,
                    mask
                )?);
                out_col.assign(&ArrayView1::from(&swept));
            }
            Ok(())
        })?;
        Ok(out.into_pyarray(py))
    }

    fn __deepcopy__(slf: PyRef<'_, Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf.into()
    }

    fn __copy__(slf: PyRef<'_, Self>) -> Py<Self> {
        slf.into()
    }
}

/// Builds symmetric Gauss-Seidel on a square CSR matrix.
///
/// Rows whose diagonal is missing or at most `zero_pivot_tol` in magnitude freeze to their
/// target. Raises `ValueError` on a CSR violation.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn gauss_seidel(
    crow: Indices<'_>,
    col: Indices<'_>,
    values: PyReadonlyArray1<'_, f64>,
    n: usize,
    zero_pivot_tol: f64,
) -> PyResult<GaussSeidel> {
    let v = slice("values", &values)?;
    let handle = prepare!(&crow, &col, n, |r, c| SymmetricGaussSeidel::new(
        n,
        r,
        c,
        v,
        zero_pivot_tol
    )?);
    Ok(GaussSeidel { handle })
}

/// A column of a contiguous `(n, 1)` array, borrowed; a strided column of a wider block,
/// copied, so each sweep reads contiguous memory.
fn contiguous<'a>(column: &ArrayView1<'a, f64>) -> Cow<'a, [f64]> {
    match column.to_slice() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(column.to_vec()),
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GaussSeidel>()?;
    m.add_function(wrap_pyfunction!(gauss_seidel, m)?)
}
