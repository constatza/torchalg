//! Bindings for greedy aggregation.

use super::{IndexPair, Indices, with_pair};
use crate::aggregation;
use crate::csr::Order;
use numpy::{IntoPyArray, PyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

/// The neighbour order named `"sorted"` (columns must ascend) or `"stored"` (as stored).
///
/// # Errors
/// `ValueError` for any other name.
fn neighbor_order(name: &str) -> PyResult<Order> {
    match name {
        "sorted" => Ok(Order::Sorted),
        "stored" => Ok(Order::Any),
        other => Err(PyValueError::new_err(format!(
            "order must be 'sorted' or 'stored', got {other:?}"
        ))),
    }
}

/// Aggregate index per node as an int64 array (`-1` for isolated nodes).
///
/// Pass 2 walks each row's neighbours in `order`; raises `ValueError` on a CSR violation,
/// an unsorted row under `"sorted"` or an unknown order.
#[pyfunction]
#[pyo3(signature = (crow, col, n, order="sorted"))]
fn standard_aggregation<'py>(
    py: Python<'py>,
    crow: Indices<'py>,
    col: Indices<'py>,
    n: usize,
    order: &str,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let order = neighbor_order(order)?;
    let state = with_pair!(IndexPair::csr(&crow, &col)?, |r, c| py
        .detach(|| aggregation::standard_aggregation(n, r, c, order))?);
    Ok(state.into_pyarray(py))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(standard_aggregation, m)?)
}
