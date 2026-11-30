//! Bindings for the prepared symmetric Gauss-Seidel.

use super::{CsrIndices, Indices, csr_indices, slice};
use crate::error::NativeError;
use crate::gauss_seidel::SymmetricGaussSeidel;
use ndarray::{Array2, ArrayView1};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};

/// The index width of the owned copy: `u32` whenever `n` and `nnz` fit.
enum Handle {
    Narrow(SymmetricGaussSeidel<u32>),
    Wide(SymmetricGaussSeidel<u64>),
}

/// A validated, immutable CSR matrix that applies symmetric Gauss-Seidel sweeps.
#[pyclass(frozen, name = "GaussSeidel")]
pub struct GaussSeidel {
    handle: Handle,
}

#[pymethods]
impl GaussSeidel {
    /// Applies `steps` symmetric iterations from `x` (float64, `(n, k)`; `None` for zero).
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
        let mut out = Array2::zeros(b.dim());
        py.detach(|| -> Result<(), NativeError> {
            for (column, mut out_col) in out.columns_mut().into_iter().enumerate() {
                // Each column is swept on its own contiguous copy.
                let b_col = b.column(column).to_vec();
                let x_col = start.as_ref().map(|s| s.column(column).to_vec());
                let swept = match &self.handle {
                    Handle::Narrow(g) => g.smooth(&b_col, x_col.as_deref(), steps, mask)?,
                    Handle::Wide(g) => g.smooth(&b_col, x_col.as_deref(), steps, mask)?,
                };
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
    let handle = match csr_indices(&crow, &col, n)? {
        CsrIndices::Narrow(r, c) => {
            Handle::Narrow(SymmetricGaussSeidel::new(n, &r, &c, v, zero_pivot_tol)?)
        }
        CsrIndices::Wide(r, c) => {
            Handle::Wide(SymmetricGaussSeidel::new(n, r, c, v, zero_pivot_tol)?)
        }
    };
    Ok(GaussSeidel { handle })
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GaussSeidel>()?;
    m.add_function(wrap_pyfunction!(gauss_seidel, m)?)
}
