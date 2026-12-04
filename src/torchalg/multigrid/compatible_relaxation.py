"""Compatible-relaxation (CR) outer loop shared by the dense and sparse AMG trees.

``hcr_operator`` and ``cr_rate`` touch the matrix only through the prepared smoother,
and ``cr_loop`` is the coarsening loop of [AD11] Algorithm 2.1; what differs between the
trees is the greedy independent set (``independent_set``), the one kernel that reads the
adjacency's storage format. Control flow, kernel order, arguments and random draws are
the trees' common ones.

References:
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). An algebraic
      distances measure of AMG strength of connection. arXiv:1106.5990 ([AD11]).
    - Brannick, J., & Falgout, R. (2010). Compatible relaxation and coarsening in
      algebraic multigrid. SIAM J. Sci. Comput. 32(3) ([BF10]).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

    from .protocols import MultigridSmoother, PreparedSmoother

__all__ = ["IndependentSet", "cr_loop", "cr_rate", "hcr_operator"]


class IndependentSet(Protocol):
    """The tree's greedy independent set of the candidates ``Z`` ([BF10] step 3.1f)."""

    def __call__(
        self,
        candidates: torch.Tensor,
        matrix: torch.Tensor,
        measure: torch.Tensor,
        fine: torch.Tensor,
        *,
        guidance_graph: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Boolean mask, shape ``(n,)``, of the selected subset of ``candidates``."""
        ...


def hcr_operator(
    matrix: torch.Tensor,
    coarse_mask: torch.Tensor,
    relaxation: PreparedSmoother,
    sweeps: int,
    start: torch.Tensor | None = None,
) -> torch.Tensor:
    """F-relaxation form of compatible relaxation on ``A x = 0`` ([AD11] eq. 3.3).

    Applies ``relaxation`` (already bound to ``matrix``) one sweep at a time,
    projecting the coarse-marked entries to zero after every sweep.

    This is a **deliberate approximation of** ``E_ff = I - M_ff^{-1} B_ff``,
    not an exact reproduction of it, and it is the form the reference
    implementation uses. With a sequential relaxation such as
    ``GaussSeidelSmoother`` (symmetric Gauss-Seidel updates rows one at a
    time within a sweep), later F-rows consume C-row values that were
    nonzero *during* the sweep; the zeroing only takes effect afterwards, so
    the coarse variables are not truly held fixed throughout. The true
    ``E_ff`` would require an F-only relaxation -
    ``_relaxation.prepare_symmetric_gauss_seidel(matrix, rows=fine_indices)``, as
    ``adaptive.py`` uses. ``tests/.../test_compatible_relaxation.py``
    quantifies the gap (its N=16 1D-Poisson worked example measures
    ``rho ~= 0.516`` where a true F-relaxation would give the brief's
    ``rho < 0.5``); the resulting rate is still a usable CR diagnostic,
    which is all ``cr_rate``/``compatible_relaxation_coarsening`` need.

    Cost:
        Symbols: ``ν`` = ``sweeps``, ``n`` rows, ``z = nnz(A)``, ``k = 1``, ``V = 8`` bytes
        per ``float64``, ``W_sw``, ``Q_sw``, ``D_sw``, ``L_sw`` the smoother's own Cost at one
        step: ``W = ν (W_sw + n)``, ``Q = ν (Q_sw + 2 V n)``, ``D = ν (D_sw + 1)``,
        ``L = ν (L_sw + 1) + 3`` and ``S = ν S_sw`` (zero for the Jacobi and Gauss-Seidel
        sweeps).

        Breakdown: per sweep one ``relaxation.smooth`` iteration and one ``masked_fill``
        (``n`` elementwise ops, ``2 V n`` bytes). The start is one draw and one fill, once.

        Complexity: O(ν z) time for a sparse smoother (O(ν n^2) dense), O(n) memory.

        Roofline: ΣW / ΣQ is the smoother's sweep (about 0.15 flop per byte for symmetric
        Gauss-Seidel, memory-bound); the fills add bytes but little work.

        Work-depth: the ν sweeps are a dependent chain, so W/D is the smoother's.

    Args:
        matrix (torch.Tensor): System matrix ``A``, shape ``(n, n)``.
        coarse_mask (torch.Tensor): Boolean mask, shape ``(n,)``, ``True`` at
            ``C``-points.
        relaxation (PreparedSmoother): Smoother prepared for ``matrix``
            (e.g. ``GaussSeidelSmoother().prepare(matrix)``).
        sweeps (int): Number of relaxation sweeps.
        start (torch.Tensor | None): Initial iterate, shape ``(n,)``; a
            uniform ``[0, 1)`` random vector on ``matrix``'s dtype/device if
            ``None``.

    Returns:
        torch.Tensor: The relaxed error vector ``e``, shape ``(n,)``, exactly
        zero at every coarse-marked entry.
    """
    n = matrix.shape[0]
    zero_rhs = torch.zeros(n, dtype=matrix.dtype, device=matrix.device)
    x = start if start is not None else torch.rand(n, dtype=matrix.dtype, device=matrix.device)
    x = x.masked_fill(coarse_mask, 0.0)
    for _ in range(sweeps):
        x = relaxation.smooth(zero_rhs, x, 1).masked_fill(coarse_mask, 0.0)
    return x


def cr_rate(
    matrix: torch.Tensor,
    coarse_mask: torch.Tensor,
    relaxation: PreparedSmoother,
    sweeps: int,
    draw: Callable[[int], torch.Tensor],
) -> tuple[float, torch.Tensor]:
    """Estimate the HCR asymptotic convergence rate rho_f ([BF10] eq. 3.3).

    Runs ``hcr_operator`` for ``sweeps`` sweeps from a random start drawn via
    ``draw`` and returns ``rho_f = ||e^sweeps|| / ||e^(sweeps-1)||``, the ratio
    of the last two iterates ([BF10] eq. 3.3). Both this ratio and the [AD11]
    eq. 3.4 root form ``(||e^sweeps|| / ||e^0||)^(1/sweeps)`` tend to the
    spectral radius ``rho(E_f)``, but the root form averages in the transient
    of the first sweeps from the random start. On a symmetrically scaled
    ``D A D`` with ``D`` spread over 1e-2..1e2 that first Euclidean step grows
    the error (the start is uniform in the scaled unknowns, the smoothed error
    is not), the root form exceeds one, and every point becomes coarse; the
    last-step ratio stays below one there.

    An all-coarse mask leaves no F-variables at all, so ``e^(sweeps-1)`` is
    exactly zero and the ratio is ``0/0``. That case returns ``rho_f = 0.0``
    explicitly - CR has nothing left to converge, which is perfect
    convergence, not an undefined quantity. (It is stated rather than left
    to floating point: ``0/0`` is ``NaN``, and callers such as
    ``compatible_relaxation_coarsening``'s ``while rho_f > delta`` would
    only terminate because ``NaN > delta`` happens to be ``False``.)

    Cost:
        ``ν`` = ``sweeps``, symbols as ``hcr_operator``:
        ``W = ν (W_sw + n) + 4 n``, ``Q = ν (Q_sw + 2 V n) + 2 V n``,
        ``D = ν (D_sw + 1) + 2 (ceil(log2 n) + 1)``, ``L = ν (L_sw + 1) + O(1)`` and ``S = 2``
        (the ``previous_norm == 0.0`` test and the ``.item()`` of the ratio).

        Breakdown: ``hcr_operator`` for ``ν - 1`` sweeps, one more sweep, then two 2-norms
        (``2 n`` flops each, depth ``ceil(log2 n) + 1``) and two host reads.

        Complexity: O(ν z) time, O(n) memory.

        Roofline: as ``hcr_operator``: the symmetric Gauss-Seidel sweep, memory-bound.

        Work-depth: as ``hcr_operator`` (a chain of ``ν`` sweeps) plus two reductions.

    Args:
        matrix (torch.Tensor): System matrix ``A``, shape ``(n, n)``.
        coarse_mask (torch.Tensor): Boolean mask, shape ``(n,)``, ``True`` at
            ``C``-points.
        relaxation (PreparedSmoother): Smoother prepared for ``matrix``.
        sweeps (int): Number of CR sweeps ``nu``.
        draw (Callable[[int], torch.Tensor]): Uniform ``[0, 1)`` random-vector
            source, ``n -> tensor of length n`` (``adaptive.py``'s
            ``_Params.draw`` convention).

    Returns:
        tuple[float, torch.Tensor]: ``(rho_f, e)``, the estimated asymptotic
        rate and the final relaxed error vector (coarse entries exactly
        zero).
    """
    start = (
        draw(matrix.shape[0])
        .to(dtype=matrix.dtype, device=matrix.device)
        .masked_fill(coarse_mask, 0.0)
    )
    previous = hcr_operator(matrix, coarse_mask, relaxation, sweeps - 1, start=start)
    previous_norm = torch.linalg.norm(previous)
    e = hcr_operator(matrix, coarse_mask, relaxation, 1, start=previous)
    if previous_norm == 0.0:
        return 0.0, e
    rho_f = (torch.linalg.norm(e) / previous_norm).item()
    return rho_f, e


def cr_loop(
    matrix: torch.Tensor,
    relaxation: MultigridSmoother,
    *,
    independent_set: IndependentSet,
    nu: int,
    delta: float,
    initial_coarse: torch.Tensor | None,
    draw: Callable[[int], torch.Tensor],
    max_iterations: int,
    guidance_graph: torch.Tensor | None,
) -> torch.Tensor:
    """Compatible-relaxation coarsening outer loop (Algorithm 2.1, [AD11]).

    Grows the coarse set ``C`` from ``initial_coarse`` until ``rho_f <= delta``: each
    stage marks the candidates whose ``sigma_i = |e_i| / ||e||_inf`` exceeds
    ``1 - rho_f`` ([AD11] Remark 4.2) and adds ``independent_set`` of them to ``C``.
    ``max_iterations`` is a defensive cap that Algorithm 2.1 does not have; without it a
    plateaued candidate set would re-run ``cr_rate`` forever.

    Cost:
        Symbols: ``T`` stages until ``rho_f <= delta`` (at most ``max_iterations``), ``ν`` = ``nu``,
        ``z = nnz(A)``, ``z_g`` entries of the adjacency the independent set reads. One ``prepare``
        of the smoother, ``T + 1`` calls of ``cr_rate`` and ``T`` independent sets:
        ``W = W_prep + (T + 1) W_cr + O(T n)``, ``I = T O(z_g)``,
        ``Q = Q_prep + (T + 1) Q_cr + T O(z_g w)``, ``D = D_prep + (T + 1) D_cr + T D_is``,
        ``L = L_prep + (T + 1) L_cr + T L_is + O(T)`` and ``S = S_prep + 2 (T + 1)`` plus the
        independent set's (``L_is``, ``D_is`` per stage). The hot loop is the ``(T + 1) ν``
        smoother sweeps.

        Breakdown: the independent set is a greedy graph step (no flops, ``O(z_g)`` index work,
        depth ``O(n)``, host-sequential, tree-specific). Each stage also forms ``sigma`` and the
        candidate mask (``O(n)`` elementwise, one ``max`` reduction).

        Complexity: O(z + (T + 1) ν z + T z_g) time, O(n + z) memory.

        Roofline: the sweeps are memory-bound (W/Q below 1); the independent set is
        integer-bound (W = 0, I = O(T z_g)); not a flop roofline.

        Work-depth: sequential: stages depend on each other, and the independent set and the
        Gauss-Seidel sweeps are sequential or level-limited.

    Args:
        matrix (torch.Tensor): System matrix ``A``, shape ``(n, n)``.
        relaxation (MultigridSmoother): Smoother bound to ``matrix`` once here.
        independent_set (IndependentSet): The tree's independent-set kernel.
        nu (int): CR sweeps per stage.
        delta (float): Stopping tolerance on ``rho_f``.
        initial_coarse (torch.Tensor | None): ``C_0`` mask, or ``None`` for the empty set.
        draw (Callable[[int], torch.Tensor]): Uniform ``[0, 1)`` source, ``n -> (n,)``.
        max_iterations (int): Stage cap.
        guidance_graph (torch.Tensor | None): Adjacency overriding ``matrix``'s own graph.

    Returns:
        torch.Tensor: Boolean mask, shape ``(n,)``, the final ``C``-points.

    Raises:
        RuntimeError: If ``rho_f`` has not reached ``delta`` after ``max_iterations`` stages.
    """
    n = matrix.shape[0]
    coarse_mask = (
        initial_coarse.clone()
        if initial_coarse is not None
        else torch.zeros(n, dtype=torch.bool, device=matrix.device)
    )
    prepared = relaxation.prepare(matrix)
    # [AD11] Algorithm 1 runs every CR pass "with constant u0": one draw, reused per stage.
    start = draw(n)
    fixed_start: Callable[[int], torch.Tensor] = lambda _: start
    rho_f, e = cr_rate(matrix, coarse_mask, prepared, nu, fixed_start)
    iterations = 0
    while rho_f > delta:
        if iterations >= max_iterations:
            raise RuntimeError(
                f"compatible_relaxation_coarsening did not converge: "
                f"rho_f={rho_f!r} still above delta={delta!r} after "
                f"max_iterations={max_iterations!r} stages"
            )
        sigma = e.abs() / e.abs().max()
        tol = 1.0 - rho_f
        candidates = ~coarse_mask & (sigma > tol)
        coarse_mask = coarse_mask | independent_set(
            candidates, matrix, sigma, ~coarse_mask, guidance_graph=guidance_graph
        )
        rho_f, e = cr_rate(matrix, coarse_mask, prepared, nu, fixed_start)
        iterations += 1
    return coarse_mask
