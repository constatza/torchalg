//! Bindings for the prepared multigrid cycle.

use super::index::unsigned;
use super::slice;
use crate::csr::{Csr, CsrRef, Order, check};
use crate::error::NativeError;
use crate::gauss_seidel::SymmetricGaussSeidel;
use crate::multigrid::{Coarse, FineLevel, Gamma, Hierarchy, Inverse, Lu};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

/// `(crow, col, values, n_rows, n_cols)` of an int32-indexed CSR matrix.
#[derive(FromPyObject)]
pub(super) struct CsrArg<'py>(
    PyReadonlyArray1<'py, i32>,
    PyReadonlyArray1<'py, i32>,
    PyReadonlyArray1<'py, f64>,
    usize,
    usize,
);

impl CsrArg<'_> {
    /// The validated borrowed view; columns may come in any order.
    pub(super) fn view(&self) -> Result<CsrRef<'_>, NativeError> {
        CsrRef::new(
            (self.3, self.4),
            unsigned("crow", slice("crow", &self.0)?)?,
            unsigned("col", slice("col", &self.1)?)?,
            slice("values", &self.2)?,
            Order::Any,
        )
    }

    fn owned(&self) -> Result<Csr, NativeError> {
        Ok(self.view()?.to_owned())
    }
}

/// `(A, zero_pivot_tol, P, R)` of one non-coarsest level; `A`'s rows ascend.
#[derive(FromPyObject)]
struct LevelArg<'py>(CsrArg<'py>, f64, CsrArg<'py>, CsrArg<'py>);

impl LevelArg<'_> {
    fn owned(&self) -> Result<FineLevel, NativeError> {
        let a = &self.0;
        check("matrix columns", a.3, a.4)?;
        let smoother = SymmetricGaussSeidel::new(
            a.3,
            unsigned("crow", slice("crow", &a.0)?)?,
            unsigned("col", slice("col", &a.1)?)?,
            slice("values", &a.2)?,
            self.1,
        )?;
        Ok(FineLevel::new(smoother, self.2.owned()?, self.3.owned()?))
    }
}

/// A validated, immutable multigrid hierarchy that applies one cycle per call.
#[pyclass(frozen, name = "Multigrid")]
pub struct Multigrid {
    hierarchy: Hierarchy,
}

impl Multigrid {
    pub(super) fn hierarchy(&self) -> &Hierarchy {
        &self.hierarchy
    }
}

#[pymethods]
impl Multigrid {
    /// One cycle from the zero guess for a float64 `(n,)` right-hand side, on the shared
    /// pool of `threads` threads.
    #[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
    fn apply<'py>(
        &self,
        py: Python<'py>,
        rhs: PyReadonlyArray1<'py, f64>,
        threads: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let threads = super::threads(threads)?;
        let b = slice("rhs", &rhs)?;
        let x = py.detach(|| crate::par::install(threads, || self.hierarchy.apply(b)))?;
        Ok(x.into_pyarray(py))
    }

    fn __deepcopy__(slf: PyRef<'_, Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf.into()
    }

    fn __copy__(slf: PyRef<'_, Self>) -> Py<Self> {
        slf.into()
    }
}

/// The coarsest solve: `getrf`'s `(lu, 1-based int32 pivots)`, or a dense (pseudo-)inverse.
#[derive(FromPyObject)]
enum CoarseArg<'py> {
    Lu(PyReadonlyArray2<'py, f64>, PyReadonlyArray1<'py, i32>),
    Inverse(PyReadonlyArray2<'py, f64>),
}

/// Row-major copy: LAPACK leaves the LU factors column-major, so read in logical order.
fn row_major(matrix: &PyReadonlyArray2<'_, f64>) -> Vec<f64> {
    matrix.as_array().iter().copied().collect()
}

impl CoarseArg<'_> {
    fn owned(&self) -> Result<Coarse, NativeError> {
        Ok(match self {
            CoarseArg::Lu(lu, pivots) => Coarse::Lu(Lu::new(
                lu.shape()[0],
                &row_major(lu),
                slice("coarse_pivots", pivots)?,
            )?),
            CoarseArg::Inverse(inverse) => {
                Coarse::Inverse(Inverse::new(inverse.shape()[0], &row_major(inverse))?)
            }
        })
    }
}

/// Builds a symmetric Gauss-Seidel smoothed hierarchy from `(A, zero_pivot_tol, P, R)`
/// levels, finest first, and the coarsest solve.
///
/// `gamma` is 1 (V-cycle) or 2 (W-cycle). Raises `ValueError` on a CSR violation or
/// levels whose dimensions do not chain.
#[allow(clippy::needless_pass_by_value)] // pyo3 extracts arguments by value
#[pyfunction]
fn multigrid(
    levels: Vec<LevelArg<'_>>,
    coarse: CoarseArg<'_>,
    gamma: usize,
    n_pre: usize,
    n_post: usize,
) -> PyResult<Multigrid> {
    let gamma = match gamma {
        1 => Gamma::V,
        2 => Gamma::W,
        other => {
            return Err(PyValueError::new_err(format!(
                "gamma must be 1 or 2, got {other}"
            )));
        }
    };
    let fine = levels
        .iter()
        .map(LevelArg::owned)
        .collect::<Result<Vec<_>, _>>()?;
    let hierarchy = Hierarchy::new(fine, coarse.owned()?, gamma, n_pre, n_post)?;
    Ok(Multigrid { hierarchy })
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Multigrid>()?;
    m.add_function(wrap_pyfunction!(multigrid, m)?)
}
