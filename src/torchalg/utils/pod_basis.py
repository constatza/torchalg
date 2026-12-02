"""POD basis construction (eigenproblem of the smaller Gram matrix, thin-SVD fallback)."""

from __future__ import annotations

import warnings

import torch

# Judgement call: bounds the orthonormality error of the Gram route; looser inputs fall back to
# the SVD. Same subspace and mode count as the SVD route to 1 - 1.6e-13 on the benchmark cases.
_GRAM_ORTHOGONALITY_TOLERANCE = 1e-10
"""Largest loss of orthonormality accepted from the Gram route.

An eigenvalue of the smaller Gram matrix ``G`` (``S S^T`` or ``S^T S``) is only accurate to
``eps * lambda_max``, so a mode with ``lambda_k / lambda_max = q`` has subspace error (and,
after the back-projection of the ``S S^T`` case, orthonormality error) about ``eps / q``. The
Gram route is used only when that stays below this bound; otherwise the SVD runs.
"""


def _resolve_rank(singular_values: torch.Tensor, rank: float, max_rank: int) -> int:
    """Resolve a mode count from a fixed count or an energy-capture threshold.

    Args:
        singular_values (torch.Tensor): Singular values, descending (from
            ``torch.linalg.svd``, or the square roots of the Gram eigenvalues).
        rank (int | float): Fixed mode count (int) or minimum cumulative
            captured energy (float in (0, 1], e.g. 0.9999 - matches
            Nikolopoulos et al. 2024, §4.1: "r=8 ... over 99.99% of the
            variance").
        max_rank (int): Upper bound (``min(n_samples, n_dofs)``).

    Returns:
        int: Resolved mode count, clamped to ``max_rank``.

    Raises:
        ValueError: If ``rank`` is a float outside (0, 1], or an int
            exceeding ``max_rank``.
    """
    if isinstance(rank, float):
        if not (0.0 < rank <= 1.0):
            raise ValueError(f"rank as an energy threshold must be in (0, 1], got {rank}")
        cumulative = torch.cumsum(singular_values.pow(2), dim=0)
        # Normalize by the last cumulative entry, not ``sum()``: the two add in different
        # orders, and an ulp gap keeps every ratio below 1.0, so ``rank=1.0`` would pick
        # up eps-level tail modes depending on the platform's summation order.
        cumulative = cumulative / cumulative[-1]
        resolved = int((cumulative < rank).sum().item()) + 1
        return min(resolved, max_rank)

    if rank > max_rank:
        raise ValueError(f"rank ({rank}) cannot exceed min(n_samples, n_dofs) ({max_rank})")
    return rank


def _gram_basis(snapshots: torch.Tensor, rank: float, max_rank: int) -> torch.Tensor | None:
    """POD basis from the eigendecomposition of the smaller Gram matrix, if accurate enough.

    ``N <= n``: ``eigh(S S^T)`` (``N x N``) gives the left singular vectors ``u_i`` and
    ``sigma_i^2``; the modes are back-projected, ``phi_i = S^T u_i / sigma_i``. ``N > n``:
    ``eigh(S^T S)`` (``n x n``) gives the right singular vectors, which are the modes
    themselves, so nothing is back-projected.

    Cost:
        ``N`` = snapshots, ``n`` = dofs, ``m = min(N, n)``, ``M = max(N, n)``, ``r`` =
        retained modes, ``V = 8`` bytes per ``float64``. ``W = 2 M m^2`` (Gram GEMM, one
        multiply-add per term; using the symmetry of the Gram matrix would halve it)
        ``+ ~9 m^3`` (``eigh`` with eigenvectors) ``+ 2 n N r`` (back-projection, ``N <= n``
        only), against ``~6 M m^2 + 20 m^3`` for the thin SVD (R-SVD with thin ``U``,
        ``Sigma`` and ``V``): about a third of its flops when ``M >> m`` and ``11/26``
        (about 0.4) at ``N = n``. ``Q = O(V (n N + m^2))`` (the snapshots are read by the
        Gram product and, for ``N <= n``, by the back-projection; ``G`` and its
        eigenvectors move through ``eigh``). ``D = O(m)``: the tridiagonalization in
        ``eigh`` is a chain of about a third the length of the SVD's bidiagonalization
        chain (``~60 m``), plus ``ceil(log2 M) + 1`` per GEMM. ``L = O(1)`` (a few
        library calls against one for the SVD) and ``S = O(1)`` (the rank resolution and
        the accuracy test each read one value).
        Roofline: the Gram GEMM has ``W/Q`` of about ``m / 16`` flops per byte, so it is
        compute-bound from ``m`` of a few tens; the back-projection is memory-bound.
        Work-depth: ``W/D`` is large in the GEMMs and lowest in ``eigh``'s chain, which
        bounds the parallel speed-up of the fit.

    Args:
        snapshots (torch.Tensor): Snapshot matrix, shape ``(N, n)``.
        rank (int | float): Mode count or energy threshold, as in ``compute_pod_basis``.
        max_rank (int): ``min(N, n)``.

    Returns:
        torch.Tensor | None: Basis ``(n, k)`` spanning the same subspace the thin SVD gives,
            or ``None`` when the selected modes are too small relative to the leading one
            (or the snapshots are zero or non-finite) for squared conditioning to be safe.
    """
    n_samples, n_dofs = snapshots.shape
    samples_side = n_samples <= n_dofs
    gram = snapshots @ snapshots.mT if samples_side else snapshots.mT @ snapshots
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)  # ascending
    energy = eigenvalues.flip(0).clamp_min(0.0)  # sigma^2, descending
    resolved_rank = _resolve_rank(energy.sqrt(), rank, max_rank)
    smallest_ratio = torch.finfo(snapshots.dtype).eps / _GRAM_ORTHOGONALITY_TOLERANCE
    if not energy[resolved_rank - 1] > smallest_ratio * energy[0]:
        return None
    leading = eigenvectors.flip(1)[:, :resolved_rank]
    if not samples_side:
        return leading.contiguous()  # (n, k): right singular vectors, orthonormal columns
    # Scale the (N, k) factor, not the (n, k) result: u_i / sigma_i, then project onto S.
    scaled = leading / energy[:resolved_rank].sqrt()
    return (snapshots.mT @ scaled).contiguous()  # (n, k), orthonormal columns


def _svd_basis(snapshots: torch.Tensor, rank: float, max_rank: int) -> torch.Tensor:
    """POD basis from the thin SVD of the snapshots, the route that never squares ``cond(S)``.

    Args:
        snapshots (torch.Tensor): Snapshot matrix, shape ``(N, n)``.
        rank (int | float): Mode count or energy threshold, as in ``compute_pod_basis``.
        max_rank (int): ``min(N, n)``.

    Returns:
        torch.Tensor: Basis ``(n, k)`` with orthonormal columns.
    """
    _, s, vh = torch.linalg.svd(snapshots, full_matrices=False)  # vh: (max_rank, n)
    resolved_rank = _resolve_rank(s, rank, max_rank)
    # Contiguous copy, not a transposed view: transfers multiply by it every cycle
    # (1.4-3x faster than the view) and the rest of ``vh`` is released.
    return vh[:resolved_rank].T.contiguous()  # (n, r), orthonormal columns


def compute_pod_basis(
    snapshots: torch.Tensor,
    rank: float,
    dtype: torch.dtype | None = None,
    row_scales: torch.Tensor | None = None,
    inner_product: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build a truncated POD basis from a snapshot ensemble (snapshot method).

    Implements the reduced-basis construction of Nikolopoulos et al. (2024),
    §3.3, eq. 26-27. The unweighted basis eigendecomposes the smaller of the two
    Gram matrices, for every shape: ``S S^T`` (``n_samples x n_samples``, the
    snapshot method, eigenvectors projected back through ``S``) when
    ``n_samples <= n_dofs``, and ``S^T S`` (``n_dofs x n_dofs``, whose eigenvectors
    are the modes) otherwise. That is a third to 0.4 of the flops of the thin SVD
    of ``S`` (which computes all ``min(n_samples, n_dofs)`` triplets although only
    the leading ``r`` are kept) and 3 times shallower, but it squares the condition
    number of ``S``: an eigenvalue is only accurate to ``eps * lambda_max``. The
    Gram result is therefore kept only when the selected modes keep a subspace
    error below ``1e-10`` (smallest selected ``sigma_r^2 / sigma_1^2 > eps /
    1e-10``); otherwise a ``RuntimeWarning`` is emitted and ``torch.linalg.svd``
    computes the same modes without forming a Gram matrix, after the Gram attempt.
    In float32 the bound can never hold, so the SVD runs directly, without a warning. Both routes span the same subspace and select the same
    mode count to rounding; only the signs and the basis of a degenerate
    (repeated-``sigma``) eigenspace may differ.

    Unlike the reference (``neuralls.domain.solver``), this port has no
    numpy in/out boundary: ``torch.linalg.svd`` was always an internal
    implementation detail in the reference too (it converted numpy -> torch
    -> numpy purely to cross the array-library boundary shared by the rest
    of that codebase), so removing the boundary is a pure simplification,
    not a behavior change. Two consequences of dropping that boundary:

    - **dtype**: still preserves the caller's input dtype by default (the
      reference's deliberate choice, called out explicitly in its own
      docstring) - unlike the rest of ``torchalg``'s solver stack, which
      defaults to ``float64`` throughout. ``dtype`` remains an explicit
      opt-in override, not a forced upcast.
    - **device**: the reference hardcoded ``device="cpu"`` because crossing
      the numpy boundary required picking *some* device to land the
      intermediate torch tensor on. With that boundary gone, there is
      nothing left to hardcode: ``snapshots`` is already a ``torch.Tensor``
      wherever the caller put it, and the SVD (and the returned basis)
      simply run on that same device - preserved implicitly, exactly like
      dtype, with no separate ``device`` parameter needed.

    Cost:
        ``N`` = ``n_samples``, ``n`` = ``n_dofs``, ``k`` = ``min(N, n)``, ``K`` =
        ``max(N, n)``, ``r`` = retained modes. Unweighted, Gram route (well-conditioned):
        ``W ~ 2 K k^2 + 9 k^3``, plus ``2 n N r`` for the back-projection when ``N <= n``
        (see ``_gram_basis`` for ``Q``, ``D``, ``L``, ``S`` and the roofline). SVD fallback,
        paid on top of the Gram attempt: ``W ~ 6 K k^2 + 20 k^3``, ``Q = O(V (n N + k^2))``
        with ``V = 8`` bytes per ``float64``, ``D`` about ``60 k`` (the bidiagonalization
        chain), ``L = 1``, ``S = O(1)``. Weighted (``inner_product``):
        ``W = O(n k^2 + k nnz(W))``, ``D = O(k)`` (the thin QR and the ``k x k``
        factorizations are chains over ``k``).
        Roofline: ``W/Q`` is large for every route (``O(k)`` flops per byte), so the fit is
        compute-bound; the flop count, not the traffic, is the cost. Fitting is offline,
        once per family of matrices, and is the dominant offline flop term when ``k`` is
        large because it grows as ``K k^2``.
        Work-depth: ``W/D`` is large in the BLAS3 stages, bounded by the factorization
        chain (``D = O(k)``).

    Args:
        snapshots (torch.Tensor): Solution snapshot ensemble, shape
            (n_samples, n_dofs) - one row per high-fidelity solution vector.
        rank (int | float): Either a fixed number of POD modes to retain
            (int, largest singular values first), or a minimum fraction of
            cumulative captured energy to retain (float in (0, 1] - e.g.
            0.9999 retains the smallest r with sum(sigma_1^2..sigma_r^2) /
            sum(sigma_i^2) >= rank, matching how the paper itself selects r).
        dtype (torch.dtype | None): Target dtype for the SVD. Defaults to
            ``snapshots.dtype`` - the caller's own precision is preserved
            unless an explicit override is given.
        row_scales (torch.Tensor | None): Optional per-snapshot scale,
            shape (n_samples,). When given, each row is multiplied by its
            scale before the SVD: ``snapshots' = row_scales[:, None] *
            snapshots``, so ``snapshots'^T snapshots' = sum_k
            row_scales_k^2 e_k e_k^T`` - a weighted covariance - without
            changing the SVD's (Euclidean) inner product. ``None`` (default)
            reproduces the unweighted basis exactly. See
            ``preconditioners.implementations.pod.weighting`` for schemes
            that compute this vector (raw/L2/A-normalized,
            smoother-persistence).
        inner_product (torch.Tensor | None): Optional SPD weight ``W``, shape
            (n_dofs, n_dofs), strided or sparse CSR. When given, POD minimizes the
            snapshot projection error in the ``W``-norm instead of the Euclidean norm
            (``W = A`` is energy-weighted POD). ``W`` enters only through ``W @ Q``,
            where ``S^T = Q R`` is the thin QR of the (row-scaled) snapshots: with
            ``B = Q^T W Q = C C^T`` (Cholesky) and ``svd(R^T C) = U Sigma Z^T``,
            ``S W S^T = (R^T C)(R^T C)^T``, so ``Sigma`` are exactly the
            ``W``-weighted singular values, and the modes ``Phi_r = Q C^{-T} Z_r``
            satisfy ``Phi_r^T W Phi_r = I``. The modes lie in the snapshot span, as
            weighted POD modes always do, so no ``n_dofs x n_dofs`` factorization is
            needed: ``O(n_dofs * k^2 + k * nnz(W))`` time and ``O(n_dofs * k)``
            memory for ``k = min(n_samples, n_dofs)``, and no Gram matrix squares the
            condition number. ``B`` is positive definite whenever ``W`` is, even for
            rank-deficient snapshots, since ``Q`` is orthonormal. The singular values,
            and so an energy-threshold ``rank``, are those of the weighted problem, so a
            threshold tuned for the Euclidean basis does not carry over. ``None``
            (default) keeps the Euclidean basis exactly.

    Returns:
        torch.Tensor: POD basis Phi_r, shape (n_dofs, r), in the resolved
            dtype, on the same device as ``snapshots``.

    Raises:
        ValueError: If ``rank`` is a float outside (0, 1], an int exceeding
            ``min(n_samples, n_dofs)``, ``row_scales`` has a length other
            than ``n_samples``, or ``inner_product`` is not an ``(n_dofs, n_dofs)``
            strided or sparse-CSR matrix that is symmetric on the snapshot span.
        torch.linalg.LinAlgError: If ``inner_product`` is not positive definite on
            the snapshot span.

    References:
        - Nikolopoulos, S., Kalogeris, I., Papadopoulos, V., & Stavroulakis, G.
          (2024). AI-enhanced iterative solvers for accelerating the solution of
          large-scale parametrized systems. International Journal for Numerical
          Methods in Engineering, 125(2), e7372. doi:10.1002/nme.7372 (preprint
          arXiv:2207.02543, 2022).
    """
    n_samples, n_dofs = snapshots.shape
    max_rank = min(n_samples, n_dofs)

    snapshots_t = snapshots if dtype is None else snapshots.to(dtype=dtype)

    if row_scales is not None:
        if row_scales.shape != (n_samples,):
            raise ValueError(
                f"row_scales must have shape ({n_samples},), got {tuple(row_scales.shape)}"
            )
        snapshots_t = snapshots_t * row_scales.to(dtype=snapshots_t.dtype).unsqueeze(-1)

    if inner_product is None:
        # Below this precision the guard can never pass (eps / tolerance >= 1), so the
        # SVD is the only route and no Gram attempt or warning is spent on it.
        if torch.finfo(snapshots_t.dtype).eps >= _GRAM_ORTHOGONALITY_TOLERANCE:
            return _svd_basis(snapshots_t, rank, max_rank)
        gram_basis = _gram_basis(snapshots_t, rank, max_rank)
        if gram_basis is not None:
            return gram_basis
        warnings.warn(
            "compute_pod_basis: the selected modes are too small for the Gram eigenproblem's "
            f"squared conditioning in {snapshots_t.dtype} (or the snapshots are zero or "
            "non-finite); falls back to the thin SVD",
            RuntimeWarning,
            stacklevel=2,
        )
        return _svd_basis(snapshots_t, rank, max_rank)

    if inner_product.layout not in (torch.strided, torch.sparse_csr):
        raise ValueError(
            "inner_product must be a strided or sparse CSR tensor, "
            f"got layout {inner_product.layout}"
        )
    if inner_product.shape != (n_dofs, n_dofs):
        raise ValueError(
            f"inner_product must have shape ({n_dofs}, {n_dofs}), got {tuple(inner_product.shape)}"
        )
    weight = inner_product.to(device=snapshots_t.device, dtype=snapshots_t.dtype)
    q, r = torch.linalg.qr(snapshots_t.mT)  # S^T = Q R; Q: (n_dofs, k), R: (k, n_samples)
    projected = q.mT @ (weight @ q)  # B = Q^T W Q, (k, k)
    # Cholesky reads only the lower triangle, so an asymmetric W would be accepted silently.
    if not torch.allclose(projected, projected.mT):
        raise ValueError("inner_product must be symmetric")
    factor = torch.linalg.cholesky(projected)  # B = C C^T
    _, s, zh = torch.linalg.svd(r.mT @ factor, full_matrices=False)  # R^T C = U S Z^T
    resolved_rank = _resolve_rank(s, rank, max_rank)
    # Phi_r = Q C^{-T} Z_r: W-orthonormal columns. Row-major like the Euclidean branch,
    # since transfers multiply by it every cycle.
    coefficients = torch.linalg.solve_triangular(factor.mT, zh[:resolved_rank].mT, upper=True)
    return (q @ coefficients).contiguous()  # (n_dofs, r)
