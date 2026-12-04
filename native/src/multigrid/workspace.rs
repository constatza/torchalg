use crate::gauss_seidel::AtomicScratch;

/// One fine level's scratch: its smoother's carried products, its level-schedule atomic
/// copies (empty until a parallel smooth first needs them) and residual, and the next
/// level's right-hand side and solution.
pub(super) struct LevelWork {
    pub(super) carried: Vec<f64>,
    pub(super) atomic: AtomicScratch,
    pub(super) residual: Vec<f64>,
    pub(super) coarse_rhs: Vec<f64>,
    pub(super) coarse_x: Vec<f64>,
}

/// One intermediate level's inner flexible-CG vectors of a K-cycle: `A c`, the residual
/// after the first step, the second cycle `d` and `A d`, and the chunk partials of its
/// dots and norms, so an inner step allocates nothing.
pub(super) struct KrylovWork {
    pub(super) v: Vec<f64>,
    pub(super) tilde: Vec<f64>,
    pub(super) d: Vec<f64>,
    pub(super) w: Vec<f64>,
    pub(super) partials: Vec<f64>,
}

/// Every vector one cycle needs, sized to one hierarchy and block width by
/// [`Hierarchy::block_workspace`], so a solve allocates it once instead of about seven
/// vectors per level per cycle.
pub struct Workspace {
    /// One per fine level, `k` columns wide; one column for a K-cycle.
    pub(super) levels: Vec<LevelWork>,
    /// A K-cycle's [`KrylovWork`] of fine levels `1..`; empty for V and W.
    pub(super) krylov: Vec<KrylovWork>,
    /// A K-cycle block's current column of `rhs` and of the result; empty otherwise.
    pub(super) column_rhs: Vec<f64>,
    pub(super) column_x: Vec<f64>,
    /// The block width it holds, 1 for [`Hierarchy::workspace`].
    pub(super) k: usize,
}
