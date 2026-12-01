//! Bindings for the whole PCG loop.

use super::multigrid::{CsrArg, Multigrid};
use super::slice;
use super::trsv::TriangularSolver;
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

type Vector<'py> = Bound<'py, PyArray1<f64>>;

/// `(x, r, w, d, q, residual_norms, energy_decrements, error_norms, rw, iterations,
/// status)`.
type RunTuple<'py> = (
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
    Vector<'py>,
    f64,
    usize,
    &'static str,
);

fn status_name(status: Status) -> &'static str {
    match status {
        Status::Converged => "converged",
        Status::MaxIterations => "max_iterations",
        Status::NonFinite => "non_finite",
    }
}

fn into_tuple(py: Python<'_>, run: Run) -> RunTuple<'_> {
    (
        run.x.into_pyarray(py),
        run.r.into_pyarray(py),
        run.w.into_pyarray(py),
        run.d.into_pyarray(py),
        run.q.into_pyarray(py),
        run.residual_norms.into_pyarray(py),
        run.energy_decrements.into_pyarray(py),
        run.error_norms.into_pyarray(py),
        // The torch loop's `rw` starts at 0 before any iteration.
        run.rw.unwrap_or(0.0),
        run.iterations,
        status_name(run.status),
    )
}

/// Runs PCG on the CSR `matrix` from `x0` (zero when `None`) on the shared pool of
/// `threads` threads, recording `||x_exact - x||_A` per iteration when `x_exact` is given.
///
/// Raises `ValueError` on a CSR violation, an operand of the wrong length, a negative or
/// non-finite tolerance or zero threads.
#[allow(clippy::needless_pass_by_value, clippy::too_many_arguments)] // pyo3 signature
#[pyfunction]
fn pcg<'py>(
    py: Python<'py>,
    matrix: CsrArg<'py>,
    b: PyReadonlyArray1<'py, f64>,
    x0: Option<PyReadonlyArray1<'py, f64>>,
    preconditioner: Option<PreconditionerArg<'py>>,
    rhs_norm: f64,
    rtol: f64,
    atol: f64,
    maxiter: usize,
    x_exact: Option<PyReadonlyArray1<'py, f64>>,
    threads: usize,
) -> PyResult<RunTuple<'py>> {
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
    let tolerance = Tolerance::new(rtol, atol)?;
    let run = matrix.with_view(|a| {
        Ok(py.detach(|| {
            install(threads, || {
                run_pcg(a, b, x0, &m, rhs_norm, tolerance, maxiter, x_exact)
            })
        })?)
    })?;
    Ok(into_tuple(py, run))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pcg, m)?)
}
