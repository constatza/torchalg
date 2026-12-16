//! The Python boundary: the only code using pyo3, numpy and ndarray.
//!
//! Each kernel's bindings live in their own submodule exposing
//! `register(m)`; shared conversion helpers live here.
//!
//! # Borrowed inputs under `py.detach`
//!
//! Input arrays cross as numpy views of the caller's torch memory, not copies, and
//! kernels read them after `py.detach` has released the GIL. The caller must therefore
//! not mutate an array passed in, from another thread, until the call returns: such a
//! write is a data race on the slice the kernel reads. Copying every input first would
//! make the contract unnecessary but add O(n) or O(nnz) to every hot-path call, so the
//! contract stands instead. Prepared operators (`TriangularSolver`, `GaussSeidel`,
//! `Multigrid`) own validated copies, so later mutation of their source tensors is safe.
// pyo3 extracts every argument by value.
#![allow(clippy::needless_pass_by_value)]

mod aggregation;
mod arnoldi;
mod csr_diagonal;
mod dense;
mod galerkin;
mod gauss_seidel;
mod ic0;
mod ilu0;
mod independent_set;
mod index;
mod levels;
mod matching;
mod multigrid;
mod neighborhood;
mod pcg;
mod strength;
mod trsv;

use crate::csr::{Csr, CsrRef, Order};
use crate::error::NativeError;
use faer::Index;
use index::unsigned;
use ndarray::{Array2, ArrayView2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::{
    create_exception,
    exceptions::{PyMemoryError, PyRuntimeError, PyValueError},
    prelude::*,
};
use std::borrow::Cow;

/// A matrix in row-major logical order: borrowed when contiguous, else copied. LAPACK
/// leaves LU factors column-major, and a basis may arrive in either order.
pub(crate) fn row_major<'a>(block: &ArrayView2<'a, f64>) -> Cow<'a, [f64]> {
    match block.to_slice() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(block.iter().copied().collect()),
    }
}

create_exception!(
    torchalg._rust,
    IC0Breakdown,
    PyValueError,
    "args: (row, pivot)"
);

impl From<NativeError> for PyErr {
    // Exhaustive, so a new variant must choose its Python exception.
    fn from(e: NativeError) -> Self {
        match e {
            NativeError::Ic0Breakdown { row, pivot } => IC0Breakdown::new_err((row, pivot)),
            NativeError::ThreadPool { .. } => PyRuntimeError::new_err(e.to_string()),
            NativeError::Allocation { .. } => PyMemoryError::new_err(e.to_string()),
            NativeError::Length { .. }
            | NativeError::Empty { .. }
            | NativeError::BelowMinimum { .. }
            | NativeError::AboveMaximum { .. }
            | NativeError::NegativeIndex { .. }
            | NativeError::RowPointer { .. }
            | NativeError::Column { .. }
            | NativeError::Pivot { .. }
            | NativeError::Edge { .. }
            | NativeError::WrongTriangle { .. }
            | NativeError::Tolerance { .. }
            | NativeError::UnsortedRow { .. }
            | NativeError::MissingDiagonal { .. }
            | NativeError::MatchingStalled { .. }
            | NativeError::Dimension { .. }
            | NativeError::NotContiguous { .. }
            | NativeError::NonFinite { .. }
            | NativeError::CompositeOrder { .. }
            | NativeError::IndexOverflow => PyValueError::new_err(e.to_string()),
        }
    }
}

/// int32 or int64 index arrays; the arrays of one call share a width.
#[derive(FromPyObject)]
pub(crate) enum Indices<'py> {
    /// torch.int32 indices.
    I32(PyReadonlyArray1<'py, i32>),
    /// torch.int64 indices.
    I64(PyReadonlyArray1<'py, i64>),
}

/// Two index arrays of one call (`crow` and `col`, or a dependency edge list) as
/// contiguous, non-negative views of one width.
pub(crate) enum IndexPair<'a> {
    /// int32 indices, reinterpreted.
    U32(&'a [u32], &'a [u32]),
    /// int64 indices, reinterpreted.
    U64(&'a [u64], &'a [u64]),
}

impl<'a> IndexPair<'a> {
    /// Checks the arrays named `first` and `second` share a width, are contiguous and
    /// hold no negative entry.
    pub(crate) fn new(
        (first, second): (&'static str, &'static str),
        a: &'a Indices<'_>,
        b: &'a Indices<'_>,
    ) -> PyResult<Self> {
        match (a, b) {
            (Indices::I32(a), Indices::I32(b)) => Ok(Self::U32(
                unsigned(first, slice(first, a)?)?,
                unsigned(second, slice(second, b)?)?,
            )),
            (Indices::I64(a), Indices::I64(b)) => Ok(Self::U64(
                unsigned(first, slice(first, a)?)?,
                unsigned(second, slice(second, b)?)?,
            )),
            _ => Err(PyValueError::new_err(format!(
                "{first} and {second} must share one index dtype"
            ))),
        }
    }

    /// [`IndexPair::new`] for CSR `crow` and `col`.
    pub(crate) fn csr(crow: &'a Indices<'_>, col: &'a Indices<'_>) -> PyResult<Self> {
        Self::new(("crow", "col"), crow, col)
    }
}

/// Evaluates `$body` with `$first` and `$second` bound to the two slices of an
/// [`IndexPair`], once per width, so a generic kernel is written once.
macro_rules! with_pair {
    ($pair:expr, |$first:ident, $second:ident| $body:expr) => {
        match $pair {
            $crate::python::IndexPair::U32($first, $second) => $body,
            $crate::python::IndexPair::U64($first, $second) => $body,
        }
    };
}
pub(crate) use with_pair;

/// CSR index arrays of a prepared operator's owned copy, `u32` whenever [`narrowable`].
pub(crate) enum CsrIndices<'a> {
    /// Narrowed or already int32 indices.
    Narrow(Cow<'a, [u32]>, Cow<'a, [u32]>),
    /// int64 indices too large for `u32`.
    Wide(Cow<'a, [u64]>, Cow<'a, [u64]>),
}

/// Largest `n` and `nnz` kept in `u32`: faer asserts a dimension fits the index's signed
/// type, so `u32` holds `n` only up to `i32::MAX`; `nnz` keeps the same bound.
const NARROW_MAX: usize = i32::MAX as usize;

/// Whether int64 indices narrow to `u32`: `max_dim`, the larger dimension, bounds every
/// column and `nnz` every row pointer entry.
fn narrowable(max_dim: usize, nnz: usize) -> bool {
    max_dim <= NARROW_MAX && nnz <= NARROW_MAX
}

/// A prepared operator over its owned index width ([`CsrIndices`]).
pub(crate) enum Handle<N, W> {
    /// `u32` indices.
    Narrow(N),
    /// `u64` indices.
    Wide(W),
}

/// Builds a [`Handle`] from `crow` and `col` ([`csr_indices`]), evaluating `$body` once
/// per width with `$crow` and `$col` bound to the owned-or-borrowed index arrays.
macro_rules! prepare {
    ($crow_in:expr, $col_in:expr, $n:expr, |$crow:ident, $col:ident| $body:expr) => {
        match $crate::python::csr_indices($crow_in, $col_in, $n)? {
            $crate::python::CsrIndices::Narrow($crow, $col) => {
                $crate::python::Handle::Narrow($body)
            }
            $crate::python::CsrIndices::Wide($crow, $col) => $crate::python::Handle::Wide($body),
        }
    };
}
pub(crate) use prepare;

/// Evaluates `$body` under `py.detach` with `$crow`, `$col` and `$values` bound to the
/// validated views of a CSR call's index and value arrays, once per index width, then
/// raises the kernel's error.
macro_rules! with_csr {
    ($py:expr, $crow_in:expr, $col_in:expr, $values_in:expr, |$crow:ident, $col:ident, $values:ident| $body:expr) => {{
        let $values = $crate::python::slice("values", &$values_in)?;
        $crate::python::with_pair!(
            $crate::python::IndexPair::csr(&$crow_in, &$col_in)?,
            |$crow, $col| $py.detach(|| $body)?
        )
    }};
}
pub(crate) use with_csr;

/// Wraps a `#[pymethods]` block of a frozen class and adds `__copy__` and `__deepcopy__`,
/// which return the object itself: it is immutable, so a copy could only be equal.
macro_rules! frozen_self_copy {
    (impl $class:ident { $($methods:tt)* }) => {
        #[pyo3::pymethods]
        impl $class {
            $($methods)*

            fn __copy__(slf: pyo3::PyRef<'_, Self>) -> pyo3::Py<Self> {
                slf.into()
            }

            fn __deepcopy__(
                slf: pyo3::PyRef<'_, Self>,
                memo: &pyo3::Bound<'_, pyo3::PyAny>,
            ) -> pyo3::Py<Self> {
                let _ = memo;
                slf.into()
            }
        }
    };
}
pub(crate) use frozen_self_copy;

/// Two int64 arrays, such as a pattern's `(crow, col)`.
pub(crate) type Int64Pair<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>);

/// `(crow, col, values, n_rows, n_cols)` of a CSR matrix with int32 or int64 indices.
#[derive(FromPyObject)]
pub(crate) struct CsrArg<'py>(
    Indices<'py>,
    Indices<'py>,
    PyReadonlyArray1<'py, f64>,
    usize,
    usize,
);

/// The parts of a [`CsrArg`] the native loops take: `u32` indices (int32 borrowed, int64
/// narrowed), the values and the shape.
pub(crate) struct NarrowParts<'a> {
    pub(crate) crow: Cow<'a, [u32]>,
    pub(crate) col: Cow<'a, [u32]>,
    pub(crate) values: &'a [f64],
    pub(crate) shape: (usize, usize),
}

impl NarrowParts<'_> {
    /// A validated owned copy; columns may come in any order.
    pub(crate) fn owned(&self) -> Result<Csr, NativeError> {
        Ok(CsrRef::new(self.shape, &self.crow, &self.col, self.values, Order::Any)?.to_owned())
    }
}

impl CsrArg<'_> {
    /// The `u32` parts; an int64 matrix whose dimensions or `nnz` do not fit raises
    /// `ValueError`.
    pub(crate) fn narrow_parts(&self) -> PyResult<NarrowParts<'_>> {
        let CsrArg(crow, col, values, n_rows, n_cols) = self;
        let (crow, col) = match csr_indices(crow, col, (*n_rows).max(*n_cols))? {
            CsrIndices::Narrow(crow, col) => (crow, col),
            CsrIndices::Wide(..) => return Err(NativeError::IndexOverflow.into()),
        };
        Ok(NarrowParts {
            crow,
            col,
            values: slice("values", values)?,
            shape: (*n_rows, *n_cols),
        })
    }

    /// Runs `f` on the validated borrowed view; columns may come in any order.
    pub(crate) fn with_view<R>(&self, f: impl FnOnce(CsrRef<'_>) -> PyResult<R>) -> PyResult<R> {
        let NarrowParts {
            crow,
            col,
            values,
            shape,
        } = self.narrow_parts()?;
        f(CsrRef::new(shape, &crow, &col, values, Order::Any)?)
    }

    /// A validated owned copy; columns may come in any order.
    pub(crate) fn owned(&self) -> PyResult<Csr> {
        self.with_view(|a| Ok(a.to_owned()))
    }
}

/// Evaluates `$body` with `$op` bound to the operator of a [`Handle`], once per width.
macro_rules! with_handle {
    ($handle:expr, |$op:ident| $body:expr) => {
        match $handle {
            $crate::python::Handle::Narrow($op) => $body,
            $crate::python::Handle::Wide($op) => $body,
        }
    };
}
pub(crate) use with_handle;

fn narrowed<I: Index>(s: &[I]) -> Result<Vec<u32>, NativeError> {
    s.iter()
        .map(|v| u32::try_from(v.zx()).map_err(|_| NativeError::IndexOverflow))
        .collect()
}

/// Checks `crow` and `col` as [`IndexPair::csr`] does, narrowing int64 to `u32` when
/// [`narrowable`] for the larger dimension `max_dim`; the narrowed arrays are owned, so a
/// prepared operator moves them in.
pub(crate) fn csr_indices<'a>(
    crow: &'a Indices<'_>,
    col: &'a Indices<'_>,
    max_dim: usize,
) -> PyResult<CsrIndices<'a>> {
    Ok(match IndexPair::csr(crow, col)? {
        IndexPair::U32(r, c) => CsrIndices::Narrow(Cow::Borrowed(r), Cow::Borrowed(c)),
        IndexPair::U64(r, c) if narrowable(max_dim, c.len()) => {
            CsrIndices::Narrow(Cow::Owned(narrowed(r)?), Cow::Owned(narrowed(c)?))
        }
        IndexPair::U64(r, c) => CsrIndices::Wide(Cow::Borrowed(r), Cow::Borrowed(c)),
    })
}

/// A pool size from Python; zero raises `ValueError`.
pub(crate) fn threads(count: usize) -> PyResult<crate::par::Threads> {
    crate::par::Threads::new(count)
        .ok_or_else(|| PyValueError::new_err("threads must be at least 1"))
}

/// Contiguous slice view of a 1-D array.
pub(crate) fn slice<'a, T: numpy::Element, D: ndarray::Dimension>(
    what: &'static str,
    a: &'a numpy::PyReadonlyArray<'_, T, D>,
) -> Result<&'a [T], NativeError> {
    a.as_slice()
        .map_err(|_| NativeError::NotContiguous { what })
}

/// The row-major `(n, k)` entries of a C-contiguous block.
pub(crate) fn block<'a>(
    what: &'static str,
    b: &'a PyReadonlyArray2<'_, f64>,
) -> Result<&'a [f64], NativeError> {
    // `as_slice` also accepts Fortran order, which is not the row-major block.
    if !b.is_c_contiguous() {
        return Err(NativeError::NotContiguous { what });
    }
    slice(what, b)
}

/// `v` as a row-major `(n, k)` result array.
///
/// # Errors
/// [`NativeError::Length`] when `v` is not `n * k` long.
pub(crate) fn shaped2(
    py: Python<'_>,
    (n, k): (usize, usize),
    v: Vec<f64>,
) -> Result<Bound<'_, PyArray2<f64>>, NativeError> {
    let got = v.len();
    let array = Array2::from_shape_vec((n, k), v).map_err(|_| NativeError::Length {
        what: "result block",
        expected: n.saturating_mul(k),
        got,
    })?;
    Ok(array.into_pyarray(py))
}

/// Widens `usize` results to an int64 array.
pub(crate) fn int64(
    py: Python<'_>,
    v: Vec<usize>,
) -> Result<Bound<'_, PyArray1<i64>>, NativeError> {
    let wide = v
        .into_iter()
        .map(|x| i64::try_from(x).map_err(|_| NativeError::IndexOverflow))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(wide.into_pyarray(py))
}

/// Reports the Cargo profile the extension was compiled with.
#[pyfunction]
fn build_profile() -> &'static str {
    if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    }
}

/// Reports the rustflags the extension was compiled with, space-separated.
#[pyfunction]
fn build_rustflags() -> &'static str {
    env!("TORCHALG_RUSTFLAGS")
}

#[pymodule]
#[pyo3(name = "_rust")]
fn rust_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_profile, m)?)?;
    m.add_function(wrap_pyfunction!(build_rustflags, m)?)?;
    m.add("IC0Breakdown", m.py().get_type::<IC0Breakdown>())?;
    aggregation::register(m)?;
    arnoldi::register(m)?;
    dense::register(m)?;
    galerkin::register(m)?;
    gauss_seidel::register(m)?;
    csr_diagonal::register(m)?;
    independent_set::register(m)?;
    ic0::register(m)?;
    ilu0::register(m)?;
    levels::register(m)?;
    matching::register(m)?;
    multigrid::register(m)?;
    neighborhood::register(m)?;
    pcg::register(m)?;
    strength::register(m)?;
    trsv::register(m)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrowing_stops_at_the_faer_u32_limit() {
        assert!(narrowable(NARROW_MAX, NARROW_MAX));
        assert!(!narrowable(NARROW_MAX + 1, 0));
        assert!(!narrowable(0, NARROW_MAX + 1));
    }
}
