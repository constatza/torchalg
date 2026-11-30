//! Bindings for the prepared triangular solve.

use super::{CsrIndices, Indices, csr_indices, slice};
use crate::pcg::Substitution;
use crate::trsv::{Triangle, Triangular};
use faer::Mat;
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};

/// The index width of the owned copy: `u32` whenever `n` and `nnz` fit.
enum Handle {
    Narrow(Triangular<u32>),
    Wide(Triangular<u64>),
}

/// The triangle a Python direction name selects: `"forward"` lower, `"backward"` upper.
pub(super) fn triangle(name: &str) -> PyResult<Triangle> {
    match name {
        "forward" => Ok(Triangle::Lower),
        "backward" => Ok(Triangle::Upper),
        other => Err(PyValueError::new_err(format!(
            "direction must be 'forward' or 'backward', got {other:?}"
        ))),
    }
}

/// A validated, immutable CSR triangle that solves `T x = b` for `(n, k)` right-hand sides.
#[pyclass(frozen, name = "TriangularSolver")]
pub struct TriangularSolver {
    handle: Handle,
}

impl TriangularSolver {
    /// The owned triangle as an in-place substitution.
    pub(super) fn substitution(&self) -> &dyn Substitution {
        match &self.handle {
            Handle::Narrow(t) => t,
            Handle::Wide(t) => t,
        }
    }
}

#[pymethods]
impl TriangularSolver {
    /// Solves for every column of `rhs` (float64, shape `(n, k)`); returns a new array.
    #[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
    fn solve<'py>(
        &self,
        py: Python<'py>,
        rhs: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let view = rhs.as_array();
        let (n, k) = view.dim();
        let mut x = Mat::from_fn(n, k, |i, j| view[[i, j]]);
        py.detach(|| match &self.handle {
            Handle::Narrow(t) => t.solve_in_place(x.as_mut()),
            Handle::Wide(t) => t.solve_in_place(x.as_mut()),
        })?;
        Ok(Array2::from_shape_fn((n, k), |(i, j)| x[(i, j)]).into_pyarray(py))
    }

    fn __deepcopy__(slf: PyRef<'_, Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf.into()
    }

    fn __copy__(slf: PyRef<'_, Self>) -> Py<Self> {
        slf.into()
    }
}

/// Builds the solver for one triangle of a CSR matrix (`"forward"` lower, `"backward"` upper).
///
/// Raises `ValueError` on a CSR violation or when a row does not store its diagonal.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn triangular_solver(
    crow: Indices<'_>,
    col: Indices<'_>,
    values: PyReadonlyArray1<'_, f64>,
    n: usize,
    direction_name: &str,
) -> PyResult<TriangularSolver> {
    let dir = triangle(direction_name)?;
    let v = slice("values", &values)?;
    let handle = match csr_indices(&crow, &col, n)? {
        CsrIndices::Narrow(r, c) => Handle::Narrow(Triangular::new(dir, n, &r, &c, v)?),
        CsrIndices::Wide(r, c) => Handle::Wide(Triangular::new(dir, n, r, c, v)?),
    };
    Ok(TriangularSolver { handle })
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TriangularSolver>()?;
    m.add_function(wrap_pyfunction!(triangular_solver, m)?)
}
