//! Native errors: validation failures raised once, at the binding boundary, and the
//! numerical or resource outcomes a kernel reports (breakdown, a stalled matching, a
//! failed pool or allocation).
#![forbid(unsafe_code)]

use crate::trsv::Triangle;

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
    /// A collection that must hold at least one element is empty.
    #[error("{what} is empty")]
    Empty {
        /// Collection name.
        what: &'static str,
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
    /// A LAPACK pivot lies outside `1..=n`.
    #[error("coarse LU pivot out of range at position {position}")]
    Pivot {
        /// Position in the pivot array.
        position: usize,
    },
    /// A dependency edge is out of range, out of row order or not strict.
    #[error(
        "dependency edge at position {position} is out of range, out of row order or not strict"
    )]
    Edge {
        /// Position in the edge arrays.
        position: usize,
    },
    /// A substitution of a triangular pair solves the other triangle.
    #[error("{what} substitution solves the {got} triangle, expected the {expected}")]
    WrongTriangle {
        /// Which substitution of the pair.
        what: &'static str,
        /// The triangle that slot requires.
        expected: Triangle,
        /// The triangle the substitution solves.
        got: Triangle,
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
    /// A stopping tolerance is negative or not finite.
    #[error("{what} must be finite and non-negative, got {value}")]
    Tolerance {
        /// Tolerance name.
        what: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// An array holds a NaN or an infinity.
    #[error("{what} must be finite")]
    NonFinite {
        /// Array name.
        what: &'static str,
    },
    /// A count that must be at least `minimum` is smaller.
    #[error("{what} must be at least {minimum}, got {got}")]
    BelowMinimum {
        /// Count name.
        what: &'static str,
        /// Smallest accepted value.
        minimum: usize,
        /// The rejected value.
        got: usize,
    },
    /// A count that must be at most `maximum` is larger.
    #[error("{what} must be at most {maximum}, got {got}")]
    AboveMaximum {
        /// Count name.
        what: &'static str,
        /// Largest accepted value.
        maximum: usize,
        /// The rejected value.
        got: usize,
    },
    /// An array is not contiguous in memory.
    #[error("{what} is not contiguous")]
    NotContiguous {
        /// Array name.
        what: &'static str,
    },
    /// A dimension exceeds the largest faer supports for the index width.
    #[error("dimension {n} exceeds {max}, the largest this index width supports")]
    Dimension {
        /// The dimension.
        n: usize,
        /// The largest allowed.
        max: usize,
    },
    /// An output index does not fit the index dtype.
    #[error("an output index does not fit the index dtype")]
    IndexOverflow,
    /// A buffer sized from caller input overflows `usize` or exceeds available memory.
    #[error("cannot allocate {what}: its size overflows or memory is exhausted")]
    Allocation {
        /// Buffer name.
        what: &'static str,
    },
    /// The OS refused the threads of the shared pool.
    #[error("could not start a pool of {threads} threads")]
    ThreadPool {
        /// Requested pool size.
        threads: usize,
    },
    /// A matching round left every active vertex active: a pointer cycle of
    /// non-symmetric weights, which no later round can break.
    #[error("matching made no progress with {active} vertices active: weights are not symmetric")]
    MatchingStalled {
        /// Vertices still active.
        active: usize,
    },
    /// A composite's application order is empty or names a component it does not hold.
    #[error("composite order entry {position} is missing or names no component")]
    CompositeOrder {
        /// First offending entry.
        position: usize,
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

/// `len` default entries, or [`NativeError::Allocation`] where `vec!` would abort or panic.
///
/// For buffers sized from caller input; `len` is `None` when computing the size overflowed.
///
/// # Errors
/// [`NativeError::Allocation`] on an overflowed size or a refused reservation.
pub fn zeros<T: Clone + Default>(
    what: &'static str,
    len: Option<usize>,
) -> Result<Vec<T>, NativeError> {
    let len = len.ok_or(NativeError::Allocation { what })?;
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| NativeError::Allocation { what })?;
    v.resize(len, T::default());
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeros_reports_an_overflowed_size() {
        assert_eq!(
            zeros::<f64>("buffer", None),
            Err(NativeError::Allocation { what: "buffer" })
        );
    }

    #[test]
    fn zeros_reports_a_refused_reservation() {
        assert_eq!(
            zeros::<f64>("buffer", Some(usize::MAX / 2)),
            Err(NativeError::Allocation { what: "buffer" })
        );
    }

    #[test]
    fn zeros_fills_with_the_default() {
        assert_eq!(zeros::<usize>("buffer", Some(3)), Ok(vec![0, 0, 0]));
    }
}
