//! Bindings for the prepared multigrid cycle.

use super::gauss_seidel::sweep_order;
use super::{CsrArg, NarrowParts, block, frozen_self_copy, row_major, shaped2, slice};
use crate::csr::check;
use crate::error::NativeError;
use crate::gauss_seidel::{GaussSeidel, NaturalGaussSeidel, SweepOrder};
use crate::multigrid::{
    BlockGaussSeidel, Coarse, Composite, CompositeWorkspace, DenseTransfer, FineLevel, Gamma,
    Hierarchy, Inverse, Jacobi, Lu, Smoother, Transfer, Workspace,
};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::pybacked::PyBackedStr;
use pyo3::types::PyTuple;
use pyo3::{exceptions::PyValueError, prelude::*};
use std::borrow::Cow;
use std::sync::{Arc, Mutex, PoisonError};

/// A level's smoother, tagged by the `torchalg.utils.native` `Level*` class it exports:
/// `(kind, *arguments)`.
enum SmootherArg<'py> {
    /// `("jacobi", A, omega / diag(A))`: weighted Jacobi.
    Jacobi(CsrArg<'py>, PyReadonlyArray1<'py, f64>),
    /// `("gauss_seidel", A, zero_pivot_tol, order)`: symmetric Gauss-Seidel; `A`'s rows
    /// ascend and `order` is its sweep order.
    GaussSeidel(CsrArg<'py>, f64, SweepOrder),
    /// `("forward_backward_gauss_seidel", A, zero_pivot_tol)`: forward Gauss-Seidel
    /// pre-smoothing, backward post-smoothing, in the natural order; `A`'s rows ascend.
    ForwardBackwardGaussSeidel(CsrArg<'py>, f64),
    /// `("block_gauss_seidel", A, inverse_blocks, block, M, zero_pivot_tol, order)`: the
    /// node blocks' pseudo-inverses (flat, row-major per node) scale the right-hand side,
    /// symmetric Gauss-Seidel on `M` relaxes, and the residual is on `A`.
    BlockGaussSeidel(BlockGaussSeidelArg<'py>),
}

/// The arguments of [`SmootherArg::BlockGaussSeidel`].
struct BlockGaussSeidelArg<'py> {
    matrix: CsrArg<'py>,
    inverse: PyReadonlyArray1<'py, f64>,
    block: usize,
    scaled: CsrArg<'py>,
    zero_pivot_tol: f64,
    order: SweepOrder,
}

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
                let (matrix, zero_pivot_tol, order): (_, _, PyBackedStr) = arguments.extract()?;
                SmootherArg::GaussSeidel(matrix, zero_pivot_tol, sweep_order(&order)?)
            }
            "forward_backward_gauss_seidel" => {
                let (matrix, zero_pivot_tol) = arguments.extract()?;
                SmootherArg::ForwardBackwardGaussSeidel(matrix, zero_pivot_tol)
            }
            "block_gauss_seidel" => {
                let (matrix, inverse, block, scaled, zero_pivot_tol, order): (
                    _,
                    _,
                    _,
                    _,
                    _,
                    PyBackedStr,
                ) = arguments.extract()?;
                SmootherArg::BlockGaussSeidel(BlockGaussSeidelArg {
                    matrix,
                    inverse,
                    block,
                    scaled,
                    zero_pivot_tol,
                    order: sweep_order(&order)?,
                })
            }
            other => return Err(PyValueError::new_err(format!("unknown smoother {other:?}"))),
        })
    }
}

/// Borrowed views of a level's inputs, taken while the GIL is held, so the O(nnz) work of
/// [`Self::build`] (copies, colouring, sorting, transposes) can run without it.
enum SmootherParts<'a> {
    Jacobi(NarrowParts<'a>, &'a [f64]),
    GaussSeidel(NarrowParts<'a>, f64, SweepOrder),
    ForwardBackwardGaussSeidel(NarrowParts<'a>, f64),
    BlockGaussSeidel {
        matrix: NarrowParts<'a>,
        inverse: &'a [f64],
        block: usize,
        scaled: NarrowParts<'a>,
        zero_pivot_tol: f64,
        order: SweepOrder,
    },
}

impl SmootherArg<'_> {
    fn parts(&self) -> PyResult<SmootherParts<'_>> {
        Ok(match self {
            SmootherArg::Jacobi(matrix, scale) => {
                SmootherParts::Jacobi(matrix.narrow_parts()?, slice("scale", scale)?)
            }
            SmootherArg::GaussSeidel(matrix, zero_pivot_tol, order) => {
                SmootherParts::GaussSeidel(matrix.narrow_parts()?, *zero_pivot_tol, *order)
            }
            SmootherArg::ForwardBackwardGaussSeidel(matrix, zero_pivot_tol) => {
                SmootherParts::ForwardBackwardGaussSeidel(matrix.narrow_parts()?, *zero_pivot_tol)
            }
            SmootherArg::BlockGaussSeidel(arg) => SmootherParts::BlockGaussSeidel {
                matrix: arg.matrix.narrow_parts()?,
                inverse: slice("inverse blocks", &arg.inverse)?,
                block: arg.block,
                scaled: arg.scaled.narrow_parts()?,
                zero_pivot_tol: arg.zero_pivot_tol,
                order: arg.order,
            },
        })
    }
}

impl SmootherParts<'_> {
    fn build(&self) -> Result<Smoother, NativeError> {
        Ok(match self {
            SmootherParts::Jacobi(matrix, scale) => {
                Smoother::Jacobi(Jacobi::new(matrix.owned()?, scale.to_vec())?)
            }
            SmootherParts::GaussSeidel(matrix, zero_pivot_tol, order) => {
                Smoother::GaussSeidel(sweeps(matrix, *zero_pivot_tol, *order)?)
            }
            SmootherParts::ForwardBackwardGaussSeidel(matrix, zero_pivot_tol) => {
                let NarrowParts {
                    crow,
                    col,
                    values,
                    shape: (n, _),
                } = square(matrix)?;
                let gs = NaturalGaussSeidel::new(
                    *n,
                    Cow::Borrowed(&**crow),
                    Cow::Borrowed(&**col),
                    values,
                    *zero_pivot_tol,
                )?;
                Smoother::ForwardBackwardGaussSeidel(gs)
            }
            SmootherParts::BlockGaussSeidel {
                matrix,
                inverse,
                block,
                scaled,
                zero_pivot_tol,
                order,
            } => Smoother::BlockGaussSeidel(BlockGaussSeidel::new(
                matrix.owned()?,
                inverse.to_vec(),
                *block,
                sweeps(scaled, *zero_pivot_tol, *order)?,
            )?),
        })
    }
}

/// Symmetric Gauss-Seidel on the square `matrix`, sweeping in `order`.
fn sweeps(
    matrix: &NarrowParts<'_>,
    zero_pivot_tol: f64,
    order: SweepOrder,
) -> Result<GaussSeidel<u32>, NativeError> {
    let NarrowParts {
        crow,
        col,
        values,
        shape: (n, _),
    } = square(matrix)?;
    GaussSeidel::with_order(
        *n,
        Cow::Borrowed(&**crow),
        Cow::Borrowed(&**col),
        values,
        zero_pivot_tol,
        order,
    )
}

/// `matrix`'s parts, which must be square.
fn square<'a, 'b>(matrix: &'b NarrowParts<'a>) -> Result<&'b NarrowParts<'a>, NativeError> {
    check("matrix columns", matrix.shape.0, matrix.shape.1)?;
    Ok(matrix)
}

/// A level's transfers: CSR `(P, R)` or one dense `(n, c)` basis `Phi` with `R = Phi^T`.
#[derive(FromPyObject)]
enum TransferArg<'py> {
    Sparse(CsrArg<'py>, CsrArg<'py>),
    Dense(PyReadonlyArray2<'py, f64>),
}

/// Borrowed views of a [`TransferArg`] (see [`SmootherParts`]).
enum TransferParts<'a> {
    Sparse(NarrowParts<'a>, NarrowParts<'a>),
    Dense {
        n: usize,
        c: usize,
        phi: Cow<'a, [f64]>,
    },
}

impl TransferArg<'_> {
    fn parts(&self) -> PyResult<TransferParts<'_>> {
        Ok(match self {
            TransferArg::Sparse(p, r) => {
                TransferParts::Sparse(p.narrow_parts()?, r.narrow_parts()?)
            }
            TransferArg::Dense(phi) => TransferParts::Dense {
                n: phi.shape()[0],
                c: phi.shape()[1],
                phi: row_major(&phi.as_array()),
            },
        })
    }
}

impl TransferParts<'_> {
    fn build(&self) -> Result<Transfer, NativeError> {
        Ok(match self {
            TransferParts::Sparse(p, r) => Transfer::Sparse {
                p: p.owned()?,
                r: r.owned()?,
            },
            TransferParts::Dense { n, c, phi } => {
                Transfer::Dense(DenseTransfer::new(*n, *c, phi.to_vec())?)
            }
        })
    }
}

/// `(smoother, transfer)` of one non-coarsest level.
#[derive(FromPyObject)]
struct LevelArg<'py>(SmootherArg<'py>, TransferArg<'py>);

/// Borrowed views of a [`LevelArg`].
struct LevelParts<'a> {
    smoother: SmootherParts<'a>,
    transfer: TransferParts<'a>,
}

impl LevelArg<'_> {
    fn parts(&self) -> PyResult<LevelParts<'_>> {
        Ok(LevelParts {
            smoother: self.0.parts()?,
            transfer: self.1.parts()?,
        })
    }
}

impl LevelParts<'_> {
    fn build(&self) -> Result<FineLevel, NativeError> {
        Ok(FineLevel::new(
            self.smoother.build()?,
            self.transfer.build()?,
        ))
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
            let b = block("rhs", &rhs)?;
            let x = py.detach(|| crate::par::install(threads, || apply_block(b, k)))?;
            Ok(shaped2(py, (n, k), x)?.into_any())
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

/// Borrowed views of a [`CoarseArg`].
enum CoarseParts<'a> {
    Lu {
        n: usize,
        lu: Cow<'a, [f64]>,
        pivots: &'a [i32],
    },
    Inverse {
        n: usize,
        values: Cow<'a, [f64]>,
    },
}

impl CoarseArg<'_> {
    fn parts(&self) -> PyResult<CoarseParts<'_>> {
        Ok(match self {
            CoarseArg::Lu(lu, pivots) => CoarseParts::Lu {
                n: lu.shape()[0],
                lu: row_major(&lu.as_array()),
                pivots: slice("coarse_pivots", pivots)?,
            },
            CoarseArg::Inverse(inverse) => CoarseParts::Inverse {
                n: inverse.shape()[0],
                values: row_major(&inverse.as_array()),
            },
        })
    }
}

impl CoarseParts<'_> {
    fn build(&self) -> Result<Coarse, NativeError> {
        Ok(match self {
            CoarseParts::Lu { n, lu, pivots } => Coarse::Lu(Lu::new(*n, lu, pivots)?),
            CoarseParts::Inverse { n, values } => {
                Coarse::Inverse(Inverse::new(*n, values.to_vec())?)
            }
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
    py: Python<'_>,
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
    hierarchy(py, &levels, &coarse, gamma, n_pre, n_post)
}

/// Builds a K-cycle hierarchy (Notay's, the torch `KCycle`) from `(smoother, transfer)`
/// levels, finest first, and the coarsest solve; `threshold` is the residual fraction that
/// ends an inner flexible-CG solve after one step.
///
/// Raises `ValueError` on a CSR violation or levels whose dimensions do not chain.
#[pyfunction]
fn k_cycle_multigrid(
    py: Python<'_>,
    levels: Vec<LevelArg<'_>>,
    coarse: CoarseArg<'_>,
    threshold: f64,
    n_pre: usize,
    n_post: usize,
) -> PyResult<Multigrid> {
    hierarchy(py, &levels, &coarse, Gamma::K { threshold }, n_pre, n_post)
}

/// Builds the hierarchy from borrowed views of the arguments, taken under the GIL; the
/// copies, colourings and factor reshaping run without it.
fn hierarchy(
    py: Python<'_>,
    levels: &[LevelArg<'_>],
    coarse: &CoarseArg<'_>,
    gamma: Gamma,
    n_pre: usize,
    n_post: usize,
) -> PyResult<Multigrid> {
    let levels = levels
        .iter()
        .map(LevelArg::parts)
        .collect::<PyResult<Vec<_>>>()?;
    let coarse = coarse.parts()?;
    let hierarchy = py.detach(|| {
        let fine = levels
            .iter()
            .map(LevelParts::build)
            .collect::<Result<Vec<_>, _>>()?;
        Hierarchy::new(fine, coarse.build()?, gamma, n_pre, n_post)
    })?;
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
