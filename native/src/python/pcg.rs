//! Bindings for the whole PCG loop.

use super::multigrid::{Multigrid, MultigridComposite};
use super::trsv::TriangularSolver;
use super::{CsrArg, block, shaped2, slice};
use crate::csr::check;
use crate::error::NativeError;
use crate::par::install;
use crate::pcg::{
    BlockScratch, Deflation, PcgOptions, Preconditioner, Run, Status, Tolerance,
    damped_block as run_damped, pcg as run_pcg, pcg_block as run_block,
};
use ndarray::Array3;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;

/// A preconditioner the loop applies itself; `None` on the Python side is the identity.
#[derive(FromPyObject)]
enum PreconditionerArg<'py> {
    /// The inverse diagonal of sparse Jacobi.
    Jacobi(PyReadonlyArray1<'py, f64>),
    /// `(forward, backward)` substitutions of a triangular pair.
    Triangular(Bound<'py, TriangularSolver>, Bound<'py, TriangularSolver>),
    /// A compiled multigrid cycle.
    Multigrid(Bound<'py, Multigrid>),
    /// A compiled composite of multigrid cycles.
    Composite(Bound<'py, MultigridComposite>),
}

/// The loop's outcome as Python sees it: the final vectors, the per-iteration histories
/// (`error_norms` empty without `x_exact`), the last `(r, w)` (0 before any iteration, as
/// the torch loop starts it), the iteration count and the status name.
#[pyclass(frozen, get_all, module = "torchalg._rust")]
pub struct PcgRun {
    x: Py<PyArray1<f64>>,
    r: Py<PyArray1<f64>>,
    w: Py<PyArray1<f64>>,
    d: Py<PyArray1<f64>>,
    q: Py<PyArray1<f64>>,
    residual_norms: Py<PyArray1<f64>>,
    energy_decrements: Py<PyArray1<f64>>,
    error_norms: Py<PyArray1<f64>>,
    rw: f64,
    iterations: usize,
    status: &'static str,
}

fn status_name(status: Status) -> &'static str {
    match status {
        Status::Converged => "converged",
        Status::MaxIterations => "max_iterations",
        Status::NonFinite => "non_finite",
    }
}

impl PcgRun {
    fn new(py: Python<'_>, run: Run) -> Self {
        let array = |v: Vec<f64>| v.into_pyarray(py).unbind();
        Self {
            x: array(run.x),
            r: array(run.r),
            w: array(run.w),
            d: array(run.d),
            q: array(run.q),
            residual_norms: array(run.residual_norms),
            energy_decrements: array(run.energy_decrements),
            error_norms: array(run.error_norms),
            rw: run.rw.unwrap_or(0.0),
            iterations: run.iterations,
            status: status_name(run.status),
        }
    }
}

/// `(rhs_norm, rtol, atol, maxiter)`: stop once `||r|| <= max(rtol * rhs_norm, atol)` or
/// after `maxiter` iterations.
#[derive(FromPyObject)]
struct StopArg(f64, f64, f64, usize);

/// `(A Z, Z, factor)`: the C-contiguous float64 `(n, k)` blocks of a DEF1 deflation and the
/// `(k, k)` lower Cholesky factor of `E = Z^T A Z`.
#[derive(FromPyObject)]
struct DeflationArg<'py>(
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
);

impl DeflationArg<'_> {
    fn deflation(&self) -> PyResult<Deflation<'_>> {
        let Self(az, z, factor) = self;
        let k = z.shape()[1];
        // Totals alone accept a transposed `A Z` or a `(k * k, 1)` factor, which read wrong rows.
        check("A Z columns", k, az.shape()[1])?;
        check("A Z rows", z.shape()[0], az.shape()[0])?;
        check("E factor rows", k, factor.shape()[0])?;
        check("E factor columns", k, factor.shape()[1])?;
        Ok(Deflation::new(
            block("az", az)?,
            block("z", z)?,
            block("factor", factor)?,
            k,
        )?)
    }
}

/// Runs PCG on the CSR `matrix` from `x0` (zero when `None`) on the shared pool of
/// `threads` threads, recording `||x_exact - x||_A` per iteration when `x_exact` is given.
/// A `deflation` runs the loop on `P A` for `P = I - A Z E^-1 Z^T`.
///
/// Raises `ValueError` on a CSR violation, an operand of the wrong length, a negative or
/// non-finite tolerance or zero threads.
#[pyfunction]
#[allow(clippy::too_many_arguments)] // one operand per input of the solve, as the core `pcg`
fn pcg<'py>(
    matrix: CsrArg<'py>,
    b: PyReadonlyArray1<'py, f64>,
    x0: Option<PyReadonlyArray1<'py, f64>>,
    preconditioner: Option<PreconditionerArg<'py>>,
    stop: StopArg,
    x_exact: Option<PyReadonlyArray1<'py, f64>>,
    deflation: Option<DeflationArg<'py>>,
    threads: usize,
) -> PyResult<PcgRun> {
    let StopArg(rhs_norm, rtol, atol, maxiter) = stop;
    let py = b.py();
    let threads = super::threads(threads)?;
    let b = slice("b", &b)?;
    let x0 = x0.as_ref().map(|x| slice("x0", x)).transpose()?;
    let x_exact = x_exact.as_ref().map(|x| slice("x_exact", x)).transpose()?;
    let m = preconditioner_of(preconditioner.as_ref())?;
    let deflation = deflation
        .as_ref()
        .map(DeflationArg::deflation)
        .transpose()?;
    let stop = Tolerance::new(rtol, atol)?.stop(rhs_norm);
    let run = matrix.with_view(|a| {
        Ok(py.detach(|| {
            install(threads, || {
                run_pcg(
                    a,
                    b,
                    x0,
                    &m,
                    PcgOptions {
                        stop,
                        maxiter,
                        x_exact,
                        deflation,
                    },
                )
            })
        })?)
    })?;
    Ok(PcgRun::new(py, run))
}

/// The core preconditioner borrowed from its Python argument; `None` is the identity.
fn preconditioner_of<'a>(arg: Option<&'a PreconditionerArg<'_>>) -> PyResult<Preconditioner<'a>> {
    Ok(match arg {
        None => Preconditioner::Identity,
        Some(PreconditionerArg::Jacobi(inv_diag)) => {
            Preconditioner::Jacobi(slice("inv_diag", inv_diag)?)
        }
        Some(PreconditionerArg::Triangular(forward, backward)) => Preconditioner::Triangular {
            forward: forward.get().substitution(),
            backward: backward.get().substitution(),
        },
        Some(PreconditionerArg::Multigrid(handle)) => {
            Preconditioner::Multigrid(handle.get().hierarchy())
        }
        Some(PreconditionerArg::Composite(handle)) => {
            Preconditioner::Composite(handle.get().composite())
        }
    })
}

/// The working blocks of [`pcg_block`], kept between calls so they are not refaulted. One
/// owner (a solver) holds it; a call borrows it mutably, so a second thread entering with
/// the same handle raises `RuntimeError` ("Already borrowed") instead of sharing it.
#[pyclass(module = "torchalg._rust")]
#[derive(Default)]
pub struct PcgScratch(BlockScratch);

#[pymethods]
impl PcgScratch {
    #[new]
    fn new() -> Self {
        Self::default()
    }
}

/// Batched PCG on the columns of the C-contiguous float64 `(n, k)` block `b`: exactly
/// `iterations` steps from zero, no stopping test, on the shared pool of `threads`
/// threads, with `scratch` holding the working blocks. Returns the final `(n, k)` iterate.
///
/// Raises `ValueError` on a CSR violation, an operand of the wrong length or zero threads,
/// and `RuntimeError` when another call is using `scratch`.
#[pyfunction]
fn pcg_block<'py>(
    matrix: CsrArg<'py>,
    b: PyReadonlyArray2<'py, f64>,
    preconditioner: Option<PreconditionerArg<'py>>,
    iterations: usize,
    mut scratch: PyRefMut<'py, PcgScratch>,
    threads: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let py = b.py();
    let threads = super::threads(threads)?;
    let (rows, columns) = (b.shape()[0], b.shape()[1]);
    let entries = block("b", &b)?;
    let preconditioner = preconditioner_of(preconditioner.as_ref())?;
    let scratch = &mut scratch.0;
    let x = matrix.with_view(|a| {
        Ok(py.detach(|| {
            install(threads, || {
                run_block(
                    a,
                    entries,
                    columns,
                    &preconditioner,
                    iterations,
                    scratch,
                    |_, _| {},
                )
            })
        })?)
    })?;
    Ok(shaped2(py, (rows, columns), x)?)
}

/// Damped block subspace iteration on the C-contiguous float64 `(n, w)` block `start`:
/// `sweeps` sweeps `E <- E - M (A E)` with a thin QR after every `qr_every` sweeps and once
/// at the end, on the shared pool of `threads` threads. Returns the orthonormal `(n, w)`
/// block.
///
/// Raises `ValueError` on a CSR violation, a width, sweep count or QR period below 1, a
/// width above the rows, an operand of the wrong length or zero threads.
#[pyfunction]
fn damped_block<'py>(
    matrix: CsrArg<'py>,
    start: PyReadonlyArray2<'py, f64>,
    preconditioner: Option<PreconditionerArg<'py>>,
    sweeps: usize,
    qr_every: usize,
    threads: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let py = start.py();
    let threads = super::threads(threads)?;
    let (rows, columns) = (start.shape()[0], start.shape()[1]);
    let entries = block("start", &start)?;
    let preconditioner = preconditioner_of(preconditioner.as_ref())?;
    let e = matrix.with_view(|a| {
        Ok(py.detach(|| {
            install(threads, || {
                run_damped(a, entries, columns, &preconditioner, sweeps, qr_every)
            })
        })?)
    })?;
    Ok(shaped2(py, (rows, columns), e)?)
}

/// The residual and iterate histories of a block trace.
type Trace<'py> = (Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>);

/// [`pcg_block`] recording the residual and iterate block at iteration 0 and after every
/// iteration: two `(iterations + 1, n, k)` arrays.
#[pyfunction]
fn pcg_block_trace<'py>(
    matrix: CsrArg<'py>,
    b: PyReadonlyArray2<'py, f64>,
    preconditioner: Option<PreconditionerArg<'py>>,
    iterations: usize,
    threads: usize,
) -> PyResult<Trace<'py>> {
    let py = b.py();
    let threads = super::threads(threads)?;
    let (rows, columns) = (b.shape()[0], b.shape()[1]);
    let entries = block("b", &b)?;
    let preconditioner = preconditioner_of(preconditioner.as_ref())?;
    let steps = iterations.saturating_add(1);
    let capacity = iterations
        .checked_add(1)
        .and_then(|steps| steps.checked_mul(entries.len()));
    // Reserved up front, so a trace too large to hold fails before the loop runs.
    let reserve = |what| -> Result<Vec<f64>, NativeError> {
        let mut v = Vec::new();
        v.try_reserve_exact(capacity.ok_or(NativeError::Allocation { what })?)
            .map_err(|_| NativeError::Allocation { what })?;
        Ok(v)
    };
    let (residuals, iterates) = matrix.with_view(|a| {
        Ok(py.detach(|| {
            install(threads, || {
                let (mut residuals, mut iterates) = (reserve("residuals")?, reserve("iterates")?);
                let mut scratch = BlockScratch::default();
                run_block(
                    a,
                    entries,
                    columns,
                    &preconditioner,
                    iterations,
                    &mut scratch,
                    |r, x| {
                        residuals.extend_from_slice(r);
                        iterates.extend_from_slice(x);
                    },
                )?;
                Ok((residuals, iterates))
            })
        })?)
    })?;
    let shaped = |v: Vec<f64>| -> Result<_, NativeError> {
        let got = v.len();
        let array =
            Array3::from_shape_vec((steps, rows, columns), v).map_err(|_| NativeError::Length {
                what: "trace block",
                expected: steps.saturating_mul(rows).saturating_mul(columns),
                got,
            })?;
        Ok(array.into_pyarray(py))
    };
    Ok((shaped(residuals)?, shaped(iterates)?))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PcgRun>()?;
    m.add_class::<PcgScratch>()?;
    m.add_function(wrap_pyfunction!(pcg, m)?)?;
    m.add_function(wrap_pyfunction!(pcg_block, m)?)?;
    m.add_function(wrap_pyfunction!(damped_block, m)?)?;
    m.add_function(wrap_pyfunction!(pcg_block_trace, m)?)
}
