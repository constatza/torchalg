//! Bindings for the prepared multigrid cycle.

use super::{CsrArg, NarrowParts, frozen_self_copy, slice};
use crate::csr::check;
use crate::error::NativeError;
use crate::gauss_seidel::SymmetricGaussSeidel;
use crate::multigrid::{Coarse, FineLevel, Gamma, Hierarchy, Inverse, Lu};
use ndarray::Array2;
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

/// `(A, zero_pivot_tol, P, R, order)` of one non-coarsest level; `A`'s rows ascend and
/// `order` names its sweep order (`"natural"` or `"multicolor"`).
#[derive(FromPyObject)]
struct LevelArg<'py>(CsrArg<'py>, f64, CsrArg<'py>, CsrArg<'py>, String);

impl LevelArg<'_> {
    fn owned(&self) -> PyResult<FineLevel> {
        let LevelArg(matrix, zero_pivot_tol, prolongation, restriction, order) = self;
        let NarrowParts {
            crow,
            col,
            values,
            shape: (n_rows, n_cols),
        } = matrix.narrow_parts()?;
        check("matrix columns", n_rows, n_cols)?;
        let order = super::gauss_seidel::sweep_order(order)?;
        let smoother =
            SymmetricGaussSeidel::with_order(n_rows, crow, col, values, *zero_pivot_tol, order)?;
        Ok(FineLevel::new(
            smoother,
            prolongation.owned()?,
            restriction.owned()?,
        ))
    }
}

/// A validated, immutable multigrid hierarchy that applies one cycle per call.
#[pyclass(frozen, name = "Multigrid", module = "torchalg._rust")]
pub struct Multigrid {
    hierarchy: Hierarchy,
}

impl Multigrid {
    pub(super) fn hierarchy(&self) -> &Hierarchy {
        &self.hierarchy
    }
}

/// A right-hand side: one `(n,)` column or a row-major `(n, k)` block.
#[derive(FromPyObject)]
enum RhsArg<'py> {
    Column(PyReadonlyArray1<'py, f64>),
    Block(PyReadonlyArray2<'py, f64>),
}

frozen_self_copy! {
impl Multigrid {
    /// One cycle from the zero guess for a float64 `(n,)` column or C-contiguous `(n, k)`
    /// block, on the shared pool of `threads` threads; the result has `rhs`'s shape.
    fn apply<'py>(
        &self,
        py: Python<'py>,
        rhs: RhsArg<'py>,
        threads: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let threads = super::threads(threads)?;
        match rhs {
            RhsArg::Column(rhs) => {
                let b = slice("rhs", &rhs)?;
                let x = py.detach(|| crate::par::install(threads, || self.hierarchy.apply(b)))?;
                Ok(x.into_pyarray(py).into_any())
            }
            RhsArg::Block(rhs) => {
                let (n, k) = (rhs.shape()[0], rhs.shape()[1]);
                // `as_slice` also accepts Fortran order, which is not the row-major block.
                if !rhs.is_c_contiguous() {
                    return Err(NativeError::NotContiguous { what: "rhs" }.into());
                }
                let b = slice("rhs", &rhs)?;
                let x = py.detach(|| {
                    crate::par::install(threads, || self.hierarchy.apply_block(b, k))
                })?;
                let x = Array2::from_shape_vec((n, k), x).expect("the cycle keeps n * k entries");
                Ok(x.into_pyarray(py).into_any())
            }
        }
    }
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

/// Builds a symmetric Gauss-Seidel smoothed hierarchy from `(A, zero_pivot_tol, P, R,
/// order)` levels, finest first, and the coarsest solve.
///
/// `gamma` is 1 (V-cycle) or 2 (W-cycle). Raises `ValueError` on a CSR violation or
/// levels whose dimensions do not chain.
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
