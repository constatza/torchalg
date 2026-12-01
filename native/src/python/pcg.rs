//! Bindings for the whole PCG loop.

use super::multigrid::Multigrid;
use super::trsv::TriangularSolver;
use super::{CsrArg, slice};
use crate::par::install;
use crate::pcg::{Preconditioner, Run, Status, Tolerance, pcg as run_pcg};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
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

/// Runs PCG on the CSR `matrix` from `x0` (zero when `None`) on the shared pool of
/// `threads` threads, recording `||x_exact - x||_A` per iteration when `x_exact` is given.
///
/// Raises `ValueError` on a CSR violation, an operand of the wrong length, a negative or
/// non-finite tolerance or zero threads.
#[pyfunction]
fn pcg<'py>(
    matrix: CsrArg<'py>,
    b: PyReadonlyArray1<'py, f64>,
    x0: Option<PyReadonlyArray1<'py, f64>>,
    preconditioner: Option<PreconditionerArg<'py>>,
    stop: StopArg,
    x_exact: Option<PyReadonlyArray1<'py, f64>>,
    threads: usize,
) -> PyResult<PcgRun> {
    let StopArg(rhs_norm, rtol, atol, maxiter) = stop;
    let py = b.py();
    let threads = super::threads(threads)?;
    let b = slice("b", &b)?;
    let x0 = x0.as_ref().map(|x| slice("x0", x)).transpose()?;
    let x_exact = x_exact.as_ref().map(|x| slice("x_exact", x)).transpose()?;
    let m = match &preconditioner {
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
    };
    let stop = Tolerance::new(rtol, atol)?.stop(rhs_norm);
    let run = matrix.with_view(|a| {
        Ok(py.detach(|| install(threads, || run_pcg(a, b, x0, &m, stop, maxiter, x_exact)))?)
    })?;
    Ok(PcgRun::new(py, run))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PcgRun>()?;
    m.add_function(wrap_pyfunction!(pcg, m)?)
}
