//! Bindings for the prepared symmetric Gauss-Seidel.

use super::{Handle, IndexPair, Indices, frozen_self_copy, prepare, slice, with_handle, with_pair};
use crate::coloring;
use crate::error::NativeError;
use crate::gauss_seidel::{GaussSeidel as Sweeps, Start, SweepOrder};
use crate::par::install;
use ndarray::{Array2, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::borrow::Cow;

/// A validated, immutable CSR matrix that applies symmetric Gauss-Seidel sweeps.
#[pyclass(frozen, name = "GaussSeidel", module = "torchalg._rust")]
pub struct GaussSeidel {
    handle: Handle<Sweeps<u32>, Sweeps<u64>>,
}

frozen_self_copy! {
impl GaussSeidel {
    /// Applies `steps` symmetric iterations from `x` (float64, `(n, k)`; `None` for zero):
    /// one block sweep for all `k` columns, or one column at a time under a mask. Column
    /// `j` is bitwise the one-column result either way.
    ///
    /// `active`, a boolean `(n,)` mask, freezes every row outside it at its starting value.
    /// `threads` above one runs the call on the shared pool of that size, where a
    /// multicolour sweep (and a natural one with wide levels) updates rows in parallel.
    #[pyo3(signature = (rhs, x, steps, active=None, threads=1))]
    fn smooth<'py>(
        &self,
        py: Python<'py>,
        rhs: PyReadonlyArray2<'py, f64>,
        x: Option<PyReadonlyArray2<'py, f64>>,
        steps: usize,
        active: Option<PyReadonlyArray1<'py, bool>>,
        threads: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let pool = super::threads(threads)?;
        let b = rhs.as_array();
        let start = x.as_ref().map(PyReadonlyArray2::as_array);
        if start.as_ref().is_some_and(|s| s.dim() != b.dim()) {
            return Err(PyValueError::new_err("rhs and x must share one shape"));
        }
        let mask = active.as_ref().map(|a| slice("active", a)).transpose()?;
        let (n, k) = b.dim();
        if k > 1 && mask.is_none() {
            let rhs_block = row_major(&b);
            let start_block = start.as_ref().map(row_major);
            let run = || smooth_block(&self.handle, &rhs_block, start_block.as_deref(), k, steps);
            let swept = py.detach(|| if threads > 1 { install(pool, run) } else { run() })?;
            let out = Array2::from_shape_vec((n, k), swept).expect("n x k holds n * k entries");
            return Ok(out.into_pyarray(py));
        }
        let sweep = |b_col: &[f64], x_col: Option<&[f64]>| {
            let run = || with_handle!(&self.handle, |g| g.smooth(b_col, x_col, steps, mask));
            // One thread stays on the caller's thread rather than hop onto a pool.
            if threads > 1 { install(pool, run) } else { run() }
        };
        if k == 1 {
            let x_col = start.as_ref().map(|s| contiguous(&s.column(0)));
            let swept = py.detach(|| sweep(&contiguous(&b.column(0)), x_col.as_deref()))?;
            let out = Array2::from_shape_vec((n, 1), swept).expect("n x 1 holds n entries");
            return Ok(out.into_pyarray(py));
        }
        let mut out = Array2::zeros(b.dim());
        py.detach(|| -> Result<(), NativeError> {
            for (column, mut out_col) in out.columns_mut().into_iter().enumerate() {
                let b_col = contiguous(&b.column(column));
                let x_col = start.as_ref().map(|s| contiguous(&s.column(column)));
                let swept = sweep(&b_col, x_col.as_deref())?;
                out_col.assign(&ArrayView1::from(&swept));
            }
            Ok(())
        })?;
        Ok(out.into_pyarray(py))
    }
}
}

/// The sweep order named `"natural"` or `"multicolor"`.
///
/// # Errors
/// `ValueError` for any other name.
pub(super) fn sweep_order(name: &str) -> PyResult<SweepOrder> {
    match name {
        "natural" => Ok(SweepOrder::Natural),
        "multicolor" => Ok(SweepOrder::Multicolor),
        other => Err(PyValueError::new_err(format!(
            "order must be 'natural' or 'multicolor', got {other:?}"
        ))),
    }
}

/// Builds symmetric Gauss-Seidel on a square CSR matrix, swept in `order`.
///
/// Rows whose diagonal is missing or at most `zero_pivot_tol` in magnitude freeze to their
/// target. Raises `ValueError` on a CSR violation or an unknown order.
#[pyfunction]
#[pyo3(signature = (crow, col, values, n, zero_pivot_tol, order="natural"))]
fn gauss_seidel(
    crow: Indices<'_>,
    col: Indices<'_>,
    values: PyReadonlyArray1<'_, f64>,
    n: usize,
    zero_pivot_tol: f64,
    order: &str,
) -> PyResult<GaussSeidel> {
    let v = slice("values", &values)?;
    let order = sweep_order(order)?;
    let handle = prepare!(&crow, &col, n, |r, c| Sweeps::with_order(
        n,
        r,
        c,
        v,
        zero_pivot_tol,
        order
    )?);
    Ok(GaussSeidel { handle })
}

/// A column of a contiguous `(n, 1)` array, borrowed; a strided column of a wider block,
/// copied, so each sweep reads contiguous memory.
fn contiguous<'a>(column: &ArrayView1<'a, f64>) -> Cow<'a, [f64]> {
    match column.to_slice() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(column.to_vec()),
    }
}

/// `steps` symmetric iterations on the row-major `(n, k)` block `rhs` from `start` (`None`:
/// zero) in one block sweep, each row's entries read once for all `k` columns; column `j`
/// is bitwise the one-column sweep.
fn smooth_block(
    handle: &Handle<Sweeps<u32>, Sweeps<u64>>,
    rhs: &[f64],
    start: Option<&[f64]>,
    k: usize,
    steps: usize,
) -> Result<Vec<f64>, NativeError> {
    let (mut out, from) = match start {
        Some(s) => (s.to_vec(), Start::Current),
        None => (vec![0.0; rhs.len()], Start::Zero),
    };
    let mut carried = vec![0.0; rhs.len()];
    with_handle!(handle, |g| g.smooth_block_into(
        rhs,
        &mut out,
        k,
        from,
        steps,
        &mut carried
    ))?;
    Ok(out)
}

/// A block in row-major order: borrowed when it already is, else copied.
fn row_major<'a>(block: &ArrayView2<'a, f64>) -> Cow<'a, [f64]> {
    match block.to_slice() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(block.iter().copied().collect()),
    }
}

/// The greedy colour of each row of an `n x n` CSR pattern (`coloring::greedy`), as
/// int64. Raises `ValueError` on a CSR violation.
#[pyfunction]
fn greedy_coloring<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    n: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let colors = with_pair!(IndexPair::csr(&crow, &col)?, |r, c| py
        .detach(|| coloring::greedy_csr(n, r, c))?);
    // A colour is below the row count, which an index array of this size bounds.
    let out: Vec<i64> = colors
        .into_iter()
        .map(|c| i64::try_from(c).expect("a colour fits an index"))
        .collect();
    Ok(out.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GaussSeidel>()?;
    m.add_function(wrap_pyfunction!(gauss_seidel, m)?)?;
    m.add_function(wrap_pyfunction!(greedy_coloring, m)?)
}
