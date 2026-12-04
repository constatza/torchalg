//! Bindings for the prepared multigrid cycle.

use super::{CsrArg, NarrowParts, frozen_self_copy, row_major, slice};
use crate::csr::check;
use crate::error::NativeError;
use crate::gauss_seidel::{GaussSeidel, NaturalGaussSeidel};
use crate::multigrid::{
    BlockGaussSeidel, Coarse, Composite, CompositeWorkspace, DenseTransfer, FineLevel, Gamma,
    Hierarchy, Inverse, Jacobi, Lu, Smoother, Transfer, Workspace,
};
use ndarray::Array2;
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::pybacked::PyBackedStr;
use pyo3::types::PyTuple;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::sync::{Arc, Mutex, PoisonError};

/// A level's smoother, tagged by the `torchalg.utils.native` `Level*` class it exports:
/// `(kind, *arguments)`.
enum SmootherArg<'py> {
    /// `("jacobi", A, omega / diag(A))`: weighted Jacobi.
    Jacobi(CsrArg<'py>, PyReadonlyArray1<'py, f64>),
    /// `("gauss_seidel", A, zero_pivot_tol, order)`: symmetric Gauss-Seidel; `A`'s rows
    /// ascend and `order` names its sweep order (`"natural"` or `"multicolor"`).
    GaussSeidel(CsrArg<'py>, f64, String),
    /// `("forward_backward_gauss_seidel", A, zero_pivot_tol)`: forward Gauss-Seidel
    /// pre-smoothing, backward post-smoothing, in the natural order; `A`'s rows ascend.
    ForwardBackwardGaussSeidel(CsrArg<'py>, f64),
    /// `("block_gauss_seidel", A, inverse_blocks, block, M, zero_pivot_tol, order)`: the
    /// node blocks' pseudo-inverses (flat, row-major per node) scale the right-hand side,
    /// symmetric Gauss-Seidel on `M` relaxes, and the residual is on `A`.
    BlockGaussSeidel(BlockGaussSeidelArg<'py>),
}

/// The arguments of [`SmootherArg::BlockGaussSeidel`].
#[derive(FromPyObject)]
struct BlockGaussSeidelArg<'py>(
    CsrArg<'py>,
    PyReadonlyArray1<'py, f64>,
    usize,
    CsrArg<'py>,
    f64,
    String,
);

impl<'py> FromPyObject<'_, 'py> for SmootherArg<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let tuple = obj.cast::<PyTuple>()?;
        let kind: PyBackedStr = tuple.get_item(0)?.extract()?;
        let arguments = tuple.get_slice(1, tuple.len());
        Ok(match &*kind {
            "jacobi" => {
                let (matrix, scale) = arguments.extract()?;
                SmootherArg::Jacobi(matrix, scale)
            }
            "gauss_seidel" => {
                let (matrix, zero_pivot_tol, order) = arguments.extract()?;
                SmootherArg::GaussSeidel(matrix, zero_pivot_tol, order)
            }
            "forward_backward_gauss_seidel" => {
                let (matrix, zero_pivot_tol) = arguments.extract()?;
                SmootherArg::ForwardBackwardGaussSeidel(matrix, zero_pivot_tol)
            }
            "block_gauss_seidel" => SmootherArg::BlockGaussSeidel(arguments.extract()?),
            other => return Err(PyValueError::new_err(format!("unknown smoother {other:?}"))),
        })
    }
}

impl SmootherArg<'_> {
    fn owned(&self) -> PyResult<Smoother> {
        Ok(match self {
            SmootherArg::Jacobi(matrix, scale) => {
                Smoother::Jacobi(Jacobi::new(matrix.owned()?, slice("scale", scale)?)?)
            }
            SmootherArg::GaussSeidel(matrix, zero_pivot_tol, order) => {
                let order = super::gauss_seidel::sweep_order(order)?;
                let NarrowParts {
                    crow,
                    col,
                    values,
                    shape: (n, _),
                } = square(matrix)?;
                let gs = GaussSeidel::with_order(n, crow, col, values, *zero_pivot_tol, order)?;
                Smoother::GaussSeidel(gs)
            }
            SmootherArg::ForwardBackwardGaussSeidel(matrix, zero_pivot_tol) => {
                let NarrowParts {
                    crow,
                    col,
                    values,
                    shape: (n, _),
                } = square(matrix)?;
                let gs = NaturalGaussSeidel::new(n, crow, col, values, *zero_pivot_tol)?;
                Smoother::ForwardBackwardGaussSeidel(gs)
            }
            SmootherArg::BlockGaussSeidel(BlockGaussSeidelArg(
                matrix,
                inverse,
                block,
                scaled,
                zero_pivot_tol,
                order,
            )) => {
                let order = super::gauss_seidel::sweep_order(order)?;
                let NarrowParts {
                    crow,
                    col,
                    values,
                    shape: (n, _),
                } = square(scaled)?;
                let sweeps = GaussSeidel::with_order(n, crow, col, values, *zero_pivot_tol, order)?;
                Smoother::BlockGaussSeidel(BlockGaussSeidel::new(
                    matrix.owned()?,
                    slice("inverse blocks", inverse)?,
                    *block,
                    sweeps,
                )?)
            }
        })
    }
}

/// The `u32` parts of `matrix`, which must be square.
fn square<'a>(matrix: &'a CsrArg<'_>) -> PyResult<NarrowParts<'a>> {
    let parts = matrix.narrow_parts()?;
    check("matrix columns", parts.shape.0, parts.shape.1)?;
    Ok(parts)
}

/// A level's transfers: CSR `(P, R)` or one dense `(n, c)` basis `Phi` with `R = Phi^T`.
#[derive(FromPyObject)]
enum TransferArg<'py> {
    Sparse(CsrArg<'py>, CsrArg<'py>),
    Dense(PyReadonlyArray2<'py, f64>),
}

impl TransferArg<'_> {
    fn owned(&self) -> PyResult<Transfer> {
        Ok(match self {
            TransferArg::Sparse(p, r) => Transfer::Sparse {
                p: p.owned()?,
                r: r.owned()?,
            },
            TransferArg::Dense(phi) => {
                let (n, c) = (phi.shape()[0], phi.shape()[1]);
                Transfer::Dense(DenseTransfer::new(n, c, &row_major(&phi.as_array()))?)
            }
        })
    }
}

/// `(smoother, transfer)` of one non-coarsest level.
#[derive(FromPyObject)]
struct LevelArg<'py>(SmootherArg<'py>, TransferArg<'py>);

impl LevelArg<'_> {
    fn owned(&self) -> PyResult<FineLevel> {
        Ok(FineLevel::new(self.0.owned()?, self.1.owned()?))
    }
}

/// One column's apply scratch kept by a handle between calls, so a one-column apply does
/// not allocate and zero every level's vectors again (35-190 us of a 0.5-2.4 ms cycle at
/// n = 50 176-99 856). Every vector is written before it is read, so the scratch never
/// reaches a result. A concurrent apply finds it taken and builds its own.
// shortcut: blocks (k > 1) still allocate per call; keep one per width if batched applies
// through a handle need it.
struct ColumnScratch<W>(Mutex<Option<W>>);

impl<W> ColumnScratch<W> {
    fn new() -> Self {
        Self(Mutex::new(None))
    }

    /// `op` on the kept scratch, or on a fresh one from `build` when it is taken.
    fn with<T>(&self, build: impl FnOnce() -> W, op: impl FnOnce(&mut W) -> T) -> T {
        let kept = self.0.lock().unwrap_or_else(PoisonError::into_inner).take();
        let mut work = kept.unwrap_or_else(build);
        let result = op(&mut work);
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(work);
        result
    }
}

/// A validated, immutable multigrid hierarchy that applies one cycle per call.
#[pyclass(frozen, name = "Multigrid", module = "torchalg._rust")]
pub struct Multigrid {
    /// Shared with every composite built over this handle.
    hierarchy: Arc<Hierarchy>,
    column: ColumnScratch<Workspace>,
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

/// `apply_block(rhs, k)` on `rhs` as a `k = 1` column or a C-contiguous `(n, k)` block, on
/// the shared pool of `threads` threads; the result has `rhs`'s shape.
fn apply_rhs<'py>(
    py: Python<'py>,
    rhs: RhsArg<'py>,
    threads: usize,
    apply_block: impl Fn(&[f64], usize) -> Result<Vec<f64>, NativeError> + Send + Sync,
) -> PyResult<Bound<'py, PyAny>> {
    let threads = super::threads(threads)?;
    match rhs {
        RhsArg::Column(rhs) => {
            let b = slice("rhs", &rhs)?;
            let x = py.detach(|| crate::par::install(threads, || apply_block(b, 1)))?;
            Ok(x.into_pyarray(py).into_any())
        }
        RhsArg::Block(rhs) => {
            let (n, k) = (rhs.shape()[0], rhs.shape()[1]);
            // `as_slice` also accepts Fortran order, which is not the row-major block.
            if !rhs.is_c_contiguous() {
                return Err(NativeError::NotContiguous { what: "rhs" }.into());
            }
            let b = slice("rhs", &rhs)?;
            let x = py.detach(|| crate::par::install(threads, || apply_block(b, k)))?;
            let x = Array2::from_shape_vec((n, k), x).expect("the apply keeps n * k entries");
            Ok(x.into_pyarray(py).into_any())
        }
    }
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
        let h = &self.hierarchy;
        apply_rhs(py, rhs, threads, |b, k| match k {
            1 => self.column.with(
                || h.workspace(),
                |work| {
                    let mut out = vec![0.0; b.len()];
                    h.apply_into(work, b, &mut out).map(|()| out)
                },
            ),
            _ => h.apply_block(b, k),
        })
    }
}
}

/// A validated, immutable composite of multigrid hierarchies (`BootCMatch`).
#[pyclass(frozen, name = "MultigridComposite", module = "torchalg._rust")]
pub struct MultigridComposite {
    composite: Composite,
    column: ColumnScratch<CompositeWorkspace>,
}

impl MultigridComposite {
    pub(super) fn composite(&self) -> &Composite {
        &self.composite
    }
}

frozen_self_copy! {
impl MultigridComposite {
    /// One composite apply from the zero guess for a float64 `(n,)` column or C-contiguous
    /// `(n, k)` block, on the shared pool of `threads` threads; the result has `rhs`'s shape.
    fn apply<'py>(
        &self,
        py: Python<'py>,
        rhs: RhsArg<'py>,
        threads: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let c = &self.composite;
        apply_rhs(py, rhs, threads, |b, k| match k {
            1 => self.column.with(
                || c.workspace(),
                |work| {
                    let mut out = vec![0.0; b.len()];
                    c.apply_into(work, b, &mut out).map(|()| out)
                },
            ),
            _ => c.apply_block(b, k),
        })
    }
}
}

/// The coarsest solve: `getrf`'s `(lu, 1-based int32 pivots)`, or a dense (pseudo-)inverse.
#[derive(FromPyObject)]
enum CoarseArg<'py> {
    Lu(PyReadonlyArray2<'py, f64>, PyReadonlyArray1<'py, i32>),
    Inverse(PyReadonlyArray2<'py, f64>),
}

impl CoarseArg<'_> {
    fn owned(&self) -> Result<Coarse, NativeError> {
        Ok(match self {
            CoarseArg::Lu(lu, pivots) => Coarse::Lu(Lu::new(
                lu.shape()[0],
                &row_major(&lu.as_array()),
                slice("coarse_pivots", pivots)?,
            )?),
            CoarseArg::Inverse(inverse) => Coarse::Inverse(Inverse::new(
                inverse.shape()[0],
                &row_major(&inverse.as_array()),
            )?),
        })
    }
}

/// Builds a hierarchy from `(smoother, transfer)` levels, finest first, and the coarsest
/// solve.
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
    hierarchy(&levels, &coarse, gamma, n_pre, n_post)
}

/// Builds a K-cycle hierarchy (Notay's, the torch `KCycle`) from `(smoother, transfer)`
/// levels, finest first, and the coarsest solve; `threshold` is the residual fraction that
/// ends an inner flexible-CG solve after one step.
///
/// Raises `ValueError` on a CSR violation or levels whose dimensions do not chain.
#[pyfunction]
fn k_cycle_multigrid(
    levels: Vec<LevelArg<'_>>,
    coarse: CoarseArg<'_>,
    threshold: f64,
    n_pre: usize,
    n_post: usize,
) -> PyResult<Multigrid> {
    hierarchy(&levels, &coarse, Gamma::K { threshold }, n_pre, n_post)
}

fn hierarchy(
    levels: &[LevelArg<'_>],
    coarse: &CoarseArg<'_>,
    gamma: Gamma,
    n_pre: usize,
    n_post: usize,
) -> PyResult<Multigrid> {
    let fine = levels
        .iter()
        .map(LevelArg::owned)
        .collect::<Result<Vec<_>, _>>()?;
    let hierarchy = Hierarchy::new(fine, coarse.owned()?, gamma, n_pre, n_post)?;
    Ok(Multigrid {
        hierarchy: Arc::new(hierarchy),
        column: ColumnScratch::new(),
    })
}

/// Builds a composite over the square CSR `matrix` that applies `components[j]` for each
/// `j` of `order` in turn, each on the residual the previous ones left.
///
/// Raises `ValueError` on a CSR violation, a component of another size, or an empty
/// `order` or one naming no component.
#[pyfunction]
fn multigrid_composite(
    matrix: CsrArg<'_>,
    components: Vec<Bound<'_, Multigrid>>,
    order: Vec<usize>,
) -> PyResult<MultigridComposite> {
    let components = components
        .iter()
        .map(|handle| Arc::clone(&handle.get().hierarchy))
        .collect();
    let composite = Composite::new(matrix.owned()?, components, &order)?;
    Ok(MultigridComposite {
        composite,
        column: ColumnScratch::new(),
    })
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Multigrid>()?;
    m.add_class::<MultigridComposite>()?;
    m.add_function(wrap_pyfunction!(multigrid, m)?)?;
    m.add_function(wrap_pyfunction!(k_cycle_multigrid, m)?)?;
    m.add_function(wrap_pyfunction!(multigrid_composite, m)?)
}
