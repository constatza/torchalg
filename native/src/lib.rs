//! Native CPU kernels for torchalg.
//!
//! Core modules are pure Rust over slices and faer views; `python` is the only
//! module that touches pyo3, numpy or ndarray, so `cargo test --no-default-features`
//! runs the core without libpython.

pub mod aggregation;
pub mod arnoldi;
pub mod coloring;
pub mod csr;
pub mod csr_diagonal;
pub mod dense_ic0;
pub mod dense_ilu0;
pub mod error;
pub mod galerkin;
pub mod gauss_seidel;
pub mod ic0;
pub mod ilu0;
pub mod independent_set;
pub mod levels;
pub mod matching;
pub mod multigrid;
pub mod neighborhood;
pub mod par;
pub mod pcg;
pub mod sa;
pub mod strength;
pub mod trsv;

#[cfg(test)]
mod testing;

#[cfg(feature = "python")]
mod python;
