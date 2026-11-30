//! Validation failures raised once, at the binding boundary.
#![forbid(unsafe_code)]

/// Every way an input fails validation, plus the numerical outcomes kernels report.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum NativeError {
    /// An array has the wrong length.
    #[error("{what} has length {got}, expected {expected}")]
    Length {
        /// Array name.
        what: &'static str,
        /// Required length.
        expected: usize,
        /// Actual length.
        got: usize,
    },
    /// An index array holds a negative entry.
    #[error("{what} holds a negative index at {position}")]
    NegativeIndex {
        /// Array name.
        what: &'static str,
        /// First offending position.
        position: usize,
    },
    /// The row pointer is not monotone or overruns the column array.
    #[error("crow is not a valid row pointer at row {row}")]
    RowPointer {
        /// First offending row.
        row: usize,
    },
    /// A column index is out of range.
    #[error("column index out of range at position {position}")]
    Column {
        /// Position in the column array.
        position: usize,
    },
    /// A row's columns are not strictly ascending.
    #[error("columns of row {row} are not strictly ascending")]
    UnsortedRow {
        /// Offending row.
        row: usize,
    },
    /// A row stores no diagonal entry where one is required.
    #[error("row {row} stores no diagonal entry")]
    MissingDiagonal {
        /// Offending row.
        row: usize,
    },
    /// An array is not contiguous in memory.
    #[error("{what} is not contiguous")]
    NotContiguous {
        /// Array name.
        what: &'static str,
    },
    /// An output index does not fit the index dtype.
    #[error("an output index does not fit the index dtype")]
    IndexOverflow,
    /// The OS refused the threads of the shared pool.
    #[error("could not start a pool of {threads} threads")]
    ThreadPool {
        /// Requested pool size.
        threads: usize,
    },
    /// IC(0) met a non-positive pivot; `row` is the first in dependency-level order.
    #[error("IC(0) breakdown at row {row}: pivot {pivot} is non-positive")]
    Ic0Breakdown {
        /// Row whose pivot broke down.
        row: usize,
        /// The non-positive pivot.
        pivot: f64,
    },
}
