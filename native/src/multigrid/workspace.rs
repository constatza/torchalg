use super::FineLevel;
use crate::csr::CsrRef;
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

/// What a cycle needs beyond the per-level scratch, by the hierarchy's [`Gamma`], so a V or
/// W workspace carries no K-cycle vectors and a K-cycle's cannot lack them.
pub(super) enum CycleScratch {
    /// V and W: nothing more.
    Plain,
    /// K: [`KrylovWork`] of fine levels `1..`, and the current column of `rhs` and of the
    /// result when a block runs column by column (empty for one column).
    K {
        krylov: Vec<KrylovWork>,
        column_rhs: Vec<f64>,
        column_x: Vec<f64>,
    },
}

/// Every vector one cycle needs, sized to one hierarchy and block width by
/// [`Hierarchy::block_workspace`], so a solve allocates it once instead of about seven
/// vectors per level per cycle.
pub struct Workspace {
    /// One per fine level, `k` columns wide; one column for a K-cycle.
    pub(super) levels: Vec<LevelWork>,
    pub(super) cycle: CycleScratch,
    /// The block width it holds, 1 for [`Hierarchy::workspace`].
    pub(super) k: usize,
}

impl Workspace {
    /// The slices a cycle over `fine` threads through.
    pub(super) fn descent<'a>(&'a mut self, fine: &'a [FineLevel]) -> Descent<'a> {
        let krylov = match &mut self.cycle {
            CycleScratch::Plain => &mut [],
            CycleScratch::K { krylov, .. } => krylov.as_mut_slice(),
        };
        Descent {
            levels: fine,
            work: &mut self.levels,
            krylov,
        }
    }
}

/// The levels a cycle has left to visit, their scratch, and a K-cycle's inner-step
/// vectors, which pair with `levels[1..]` (empty for V and W).
pub(super) struct Descent<'a> {
    pub(super) levels: &'a [FineLevel],
    pub(super) work: &'a mut [LevelWork],
    pub(super) krylov: &'a mut [KrylovWork],
}

/// A K-cycle's inner flexible-CG step below a level: its vectors and the matrix of the
/// level it solves on.
pub(super) struct Inner<'a> {
    pub(super) work: &'a mut KrylovWork,
    pub(super) a: CsrRef<'a>,
}

/// The first level of a [`Descent`], with the descent below it.
pub(super) struct Step<'a> {
    pub(super) level: &'a FineLevel,
    pub(super) here: &'a mut LevelWork,
    pub(super) below: Descent<'a>,
    /// The inner step that replaces the coarse solve below `level`; `None` for V and W and
    /// for the last fine level of a K-cycle.
    pub(super) inner: Option<Inner<'a>>,
}

impl<'a> Descent<'a> {
    /// The current level and the rest, or `None` at the coarsest level.
    pub(super) fn split_first(self) -> Option<Step<'a>> {
        let (level, coarser) = self.levels.split_first()?;
        let (here, deeper) = self.work.split_first_mut()?;
        // The first krylov entry pairs with `coarser[0]`; with none of either, `rest` is
        // all of `krylov`.
        let take = usize::from(!coarser.is_empty()).min(self.krylov.len());
        let (head, krylov) = self.krylov.split_at_mut(take);
        let inner = match (head, coarser.first()) {
            ([work], Some(next)) => Some(Inner { work, a: next.a() }),
            (_, _) => None,
        };
        Some(Step {
            level,
            here,
            below: Descent {
                levels: coarser,
                work: deeper,
                krylov,
            },
            inner,
        })
    }

    pub(super) fn reborrow(&mut self) -> Descent<'_> {
        Descent {
            levels: self.levels,
            work: self.work,
            krylov: self.krylov,
        }
    }
}
