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

mod aggregation;
mod arnoldi;
mod csr_diagonal;
mod dense;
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

use crate::error::NativeError;
use faer::Index;
use index::unsigned;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{
    create_exception,
    exceptions::{PyMemoryError, PyRuntimeError, PyValueError},
    prelude::*,
};
use std::borrow::Cow;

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
            | NativeError::NegativeIndex { .. }
            | NativeError::RowPointer { .. }
            | NativeError::Column { .. }
            | NativeError::Pivot { .. }
            | NativeError::Order { .. }
            | NativeError::Edge { .. }
            | NativeError::WrongTriangle { .. }
            | NativeError::Tolerance { .. }
            | NativeError::UnsortedRow { .. }
            | NativeError::MissingDiagonal { .. }
            | NativeError::MatchingStalled { .. }
            | NativeError::NotContiguous { .. }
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

/// CSR index arrays of a prepared operator's owned copy, `u32` whenever `n` and `nnz` fit.
pub(crate) enum CsrIndices<'a> {
    /// Narrowed or already int32 indices.
    Narrow(Cow<'a, [u32]>, Cow<'a, [u32]>),
    /// int64 indices too large for `u32`.
    Wide(&'a [u64], &'a [u64]),
}

fn narrowed<I: Index>(s: &[I]) -> Result<Vec<u32>, NativeError> {
    s.iter()
        .map(|v| u32::try_from(v.zx()).map_err(|_| NativeError::IndexOverflow))
        .collect()
}

/// Checks `crow` and `col` as [`IndexPair::csr`] does, narrowing int64 to `u32` when
/// `n` (bounding every column) and `nnz` (bounding every row pointer entry) fit.
pub(crate) fn csr_indices<'a>(
    crow: &'a Indices<'_>,
    col: &'a Indices<'_>,
    n: usize,
) -> PyResult<CsrIndices<'a>> {
    Ok(match IndexPair::csr(crow, col)? {
        IndexPair::U32(r, c) => CsrIndices::Narrow(Cow::Borrowed(r), Cow::Borrowed(c)),
        IndexPair::U64(r, c) if u32::try_from(n).is_ok() && u32::try_from(c.len()).is_ok() => {
            CsrIndices::Narrow(Cow::Owned(narrowed(r)?), Cow::Owned(narrowed(c)?))
        }
        IndexPair::U64(r, c) => CsrIndices::Wide(r, c),
    })
}

/// A pool size from Python; zero raises `ValueError`.
pub(crate) fn threads(count: usize) -> PyResult<crate::par::Threads> {
    crate::par::Threads::new(count)
        .ok_or_else(|| PyValueError::new_err("threads must be at least 1"))
}

/// Contiguous slice view of a 1-D array.
pub(crate) fn slice<'a, T: numpy::Element>(
    what: &'static str,
    a: &'a PyReadonlyArray1<'_, T>,
) -> Result<&'a [T], NativeError> {
    a.as_slice()
        .map_err(|_| NativeError::NotContiguous { what })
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

#[pymodule]
#[pyo3(name = "_rust")]
fn rust_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_profile, m)?)?;
    m.add("IC0Breakdown", m.py().get_type::<IC0Breakdown>())?;
    aggregation::register(m)?;
    arnoldi::register(m)?;
    dense::register(m)?;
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
