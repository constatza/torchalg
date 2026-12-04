use super::{Hierarchy, Workspace};
use crate::csr::{Csr, check};
use crate::error::NativeError;
use crate::par::ROW_MIN;
use rayon::prelude::*;
use std::sync::Arc;

/// A composite of hierarchies over one matrix `A`, a literal port of the torch
/// `BootCMatchPreconditioner.apply`: from `x = 0`, each component cycle of the application
/// order in turn adds its cycle of the current residual, `x = x + cycle_j(rhs - A x)`.
///
/// The first visit's product is on the zero iterate, so it applies the first cycle to
/// `rhs` itself: the torch path's `rhs - A 0` and `0 + c` are those values exactly.
/// Components are shared ([`Arc`]) with the handles they were compiled into, and one
/// may appear more than once in the order (the symmetrized `B_0 .. B_{r-1} .. B_0`).
pub struct Composite {
    pub(super) a: Csr,
    pub(super) components: Vec<Arc<Hierarchy>>,
    pub(super) first: usize,
    pub(super) rest: Vec<usize>,
}

/// The scratch of one composite apply: one [`Workspace`] per component, the residual and
/// the correction.
pub struct CompositeWorkspace {
    parts: Vec<Workspace>,
    residual: Vec<f64>,
    correction: Vec<f64>,
}

impl Composite {
    /// Checks that `a` is square, every component's finest level has its rows, and
    /// `order` is non-empty and names components only.
    ///
    /// # Errors
    /// [`NativeError::Length`] on a dimension mismatch; [`NativeError::CompositeOrder`] at
    /// the first order entry that is missing or names no component.
    pub fn new(
        a: Csr,
        components: Vec<Arc<Hierarchy>>,
        order: &[usize],
    ) -> Result<Self, NativeError> {
        let n = a.as_ref().n_rows();
        check("composite matrix columns", n, a.as_ref().n_cols())?;
        for component in &components {
            check("composite component rows", n, component.n())?;
        }
        if let Some(position) = order.iter().position(|&j| j >= components.len()) {
            return Err(NativeError::CompositeOrder { position });
        }
        let (&first, rest) = order
            .split_first()
            .ok_or(NativeError::CompositeOrder { position: 0 })?;
        Ok(Self {
            a,
            components,
            first,
            rest: rest.to_vec(),
        })
    }

    /// Rows of `A`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.a.as_ref().n_rows()
    }

    /// The scratch [`Self::apply_into`] needs.
    #[must_use]
    pub fn workspace(&self) -> CompositeWorkspace {
        self.block_workspace(1)
    }

    /// The scratch [`Self::apply_block_into`] needs for `k`-column blocks.
    #[must_use]
    pub fn block_workspace(&self, k: usize) -> CompositeWorkspace {
        CompositeWorkspace {
            parts: self
                .components
                .iter()
                .map(|component| component.block_workspace(k))
                .collect(),
            residual: vec![0.0; self.n() * k],
            correction: vec![0.0; self.n() * k],
        }
    }

    /// One composite apply from the zero guess into `out`.
    ///
    /// # Errors
    /// As [`Self::apply_block_into`] with `k = 1`.
    pub fn apply_into(
        &self,
        work: &mut CompositeWorkspace,
        rhs: &[f64],
        out: &mut [f64],
    ) -> Result<(), NativeError> {
        self.apply_block_into(work, rhs, out, 1)
    }

    /// One composite apply on a row-major `(n, k)` block; column `j` of `out` is bitwise
    /// the one-column apply of column `j` of `rhs`, as every component cycle's is.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` or `out` does not have `n * k` entries, or
    /// `work` was built for another composite or block width.
    pub fn apply_block_into(
        &self,
        work: &mut CompositeWorkspace,
        rhs: &[f64],
        out: &mut [f64],
        k: usize,
    ) -> Result<(), NativeError> {
        let len = self.n().saturating_mul(k);
        check("rhs", len, rhs.len())?;
        check("out", len, out.len())?;
        check("workspace rows", len, work.residual.len())?;
        check(
            "workspace components",
            self.components.len(),
            work.parts.len(),
        )?;
        let CompositeWorkspace {
            parts,
            residual,
            correction,
        } = work;
        self.components[self.first].apply_block_into(&mut parts[self.first], rhs, out, k)?;
        let a = self.a.as_ref();
        for &j in &self.rest {
            if k == 1 {
                a.residual_into(rhs, out, residual);
            } else {
                a.residual_block_into(rhs, out, k, residual);
            }
            self.components[j].apply_block_into(&mut parts[j], residual, correction, k)?;
            out.par_iter_mut()
                .zip(&*correction)
                .with_min_len(ROW_MIN)
                .for_each(|(x, c)| *x += c);
        }
        Ok(())
    }

    /// [`Self::apply_block_into`] into a new block.
    ///
    /// # Errors
    /// [`NativeError::Length`] when `rhs` does not have `n * k` entries.
    pub fn apply_block(&self, rhs: &[f64], k: usize) -> Result<Vec<f64>, NativeError> {
        let mut out = vec![0.0; self.n().saturating_mul(k)];
        self.apply_block_into(&mut self.block_workspace(k), rhs, &mut out, k)?;
        Ok(out)
    }
}
