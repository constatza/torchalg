//! Bindings for the prepared triangular solve.

use super::{Handle, Indices, prepare, slice, with_handle};
use crate::pcg::Substitution;
use crate::trsv::{Triangle, Triangular};
use faer::{Mat, MatMut};
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};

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
    handle: Handle<Triangular<u32>, Triangular<u64>>,
}

impl TriangularSolver {
    /// The owned triangle as an in-place substitution.
    pub(super) fn substitution(&self) -> &dyn Substitution {
        with_handle!(&self.handle, |t| t)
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
        // One column of a contiguous array is already the column-major `x`: one copy in,
        // the solution moved out.
        if let (1, Some(column)) = (k, view.as_slice()) {
            let mut x = column.to_vec();
            py.detach(|| {
                with_handle!(&self.handle, |t| t
                    .solve_in_place(MatMut::from_column_major_slice_mut(&mut x, n, 1)))
            })?;
            let x = Array2::from_shape_vec((n, 1), x).expect("n x 1 holds n entries");
            return Ok(x.into_pyarray(py));
        }
        let mut x = Mat::from_fn(n, k, |i, j| view[[i, j]]);
        py.detach(|| with_handle!(&self.handle, |t| t.solve_in_place(x.as_mut())))?;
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
    let handle = prepare!(&crow, &col, n, |r, c| Triangular::new(dir, n, r, c, v)?);
    Ok(TriangularSolver { handle })
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<TriangularSolver>()?;
    m.add_function(wrap_pyfunction!(triangular_solver, m)?)
}
