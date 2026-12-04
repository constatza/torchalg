"""Per-edge algebraic-distance strength of connection for Bootstrap AMG, sparse-CSR sibling.

Sparse-CSR counterpart of
``preconditioners.implementations.amg._algebraic_distance.algebraic_distance``
(dense; kept unmodified for comparison).
Same algorithm, separate implementation, tested against the dense result: the
sparse tree never imports the dense tree (enforced by ``tach.toml``). The dense version
computes a full dense ``(n, n)`` ``cross``/
``coefficients``/``residual`` chain and only masks it by the neighborhood
*after* computing every pair - ``O(n^2 * k)`` work to produce something
that's provably sparse. This reformulates the identical [AD11] eq. 4.3
closed-form as a **gather-dot over the neighborhood's nonzero pattern
only**: for every stored edge ``(i, j)``, gather row ``i``'s
residual-corrected test vector and row ``j``'s raw test vector, and reduce
over the test-vector axis in one vectorized op - ``O(nnz(neighborhood) *
k)``, no ``(n, n, k)`` intermediate, no Python loop, no dense matmul.

``r_ij`` is a **one-sided, directional** measure - see the dense module's
own docstring - computed only at ``sparse_depth_neighborhood``'s pattern,
in the same directional, unsymmetrized form the dense function returns
(the later union-symmetrization ``BAMGCoarsening._coarse_mask`` applies to
the pruned boolean strength graph happens one step downstream of this
function, not here - this function's job is an exact parity port of
``algebraic_distance`` alone).

References:
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2011). An algebraic
      distances measure of AMG strength of connection. arXiv:1106.5990.
      Cited as [AD11]: eq. 4.2 (the depth-``d`` neighborhood ``V_i`` the
      distance is evaluated on), eq. 4.3 (the one-sided LS distance
      ``r_ij`` this module computes).
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2015). Bootstrap
      algebraic multigrid: status report, open problems, and outlook. Numer.
      Math. Theor. Meth. Appl. 8(1), 112-135. arXiv:1406.1819. Cited as
      [STATUS14]: eq. 3.2 (the residual correction applied to row ``i``'s
      test vector before the fit).
"""

from __future__ import annotations

import torch

from torchalg.utils.test_vector_weights import test_vector_weights

from .depth_neighborhood import sparse_depth_neighborhood
from .lsr_correction import sparse_lsr_correction
from .triangular import _expand_row_index, _require_csr

_NEAR_ZERO_ENERGY_TOL = 1e-14
"""Matches the dense sibling's tolerance - see its docstring."""

_MIN_RESIDUAL_RTOL = 1e-14
"""Matches the dense sibling's tolerance - see its docstring."""


def sparse_algebraic_distance(
    test_vectors: torch.Tensor,
    matrix: torch.Tensor,
    depth: int = 1,
    weights: torch.Tensor | None = None,
    product: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pairwise caliber-one algebraic distance ``r_ij`` ([AD11] eq. 4.3), sparse CSR.

    Cost:
        ``W = 3 z_d k + 7 z_d + 6 n k``, ``Q = V (2 z_d k + z_d + 4 n k) + 2 w z_d``,
        ``D = 2 ceil(log2 k) + 8``, ``L = 35`` (unverified), ``S = 0``, with ``k`` test
        vectors, ``z = nnz`` and ``z_d`` the stored size of the depth-``d`` neighborhood.
        These are the kernel's own terms; the callees add ``sparse_depth_neighborhood``
        (integer work), the product ``2 z k`` when ``product`` is not passed,
        ``test_vector_weights`` when ``weights`` is not passed, and
        ``sparse_lsr_correction``.

        Complexity: ``O(z_d k)`` time, ``O(z_d k)`` workspace (the gathered ``(z_d, k)`` rows).

        Roofline: ``W/Q`` is about ``3 / (2 V) = 0.19`` flop per byte for large ``k``
        (memory-bound). executed: the two row gathers and their product are materialised as
        ``(z_d, k)`` temporaries, about three times the one-pass traffic.

        Work-depth: ``W/D = z_d k / (2 ceil(log2 k) + 8)`` (parallel: every edge is
        independent, only the reduction over ``k`` is a chain).

    Args:
        test_vectors (torch.Tensor): Test vectors ``V``, shape ``(n, k)``.
        matrix (torch.Tensor): Sparse CSR fine-grid matrix ``A``, shape
            ``(n, n)``.
        depth (int): Search depth ``d`` defining the neighborhood ``V_i``
            (default ``1``).
        weights (torch.Tensor | None): Per-test-vector weights ``omega_kappa``
            (``test_vector_weights``), shape ``(k,)``; ``None`` computes the ``T = I``
            reduction here. A caller that also fits interpolation to the same vectors
            passes the weights it computed once for both.
        product (torch.Tensor | None): ``matrix @ test_vectors``, shape ``(n, k)``,
            shared by the weights and the LSR correction; ``None`` computes it here.

    Returns:
        torch.Tensor: Sparse CSR algebraic-distance matrix ``r``, shape
        ``(n, n)``, stored only within the depth-``d`` neighborhood. Not
        symmetric in general.

    Raises:
        ValueError: If ``matrix`` is not sparse CSR.
    """
    _require_csr(matrix, "sparse_algebraic_distance")
    n = matrix.shape[0]
    neighborhood = sparse_depth_neighborhood(matrix, depth)
    if product is None:
        product = matrix @ test_vectors
    if weights is None:
        weights = test_vector_weights(test_vectors, matrix, product=product)
    corrected = sparse_lsr_correction(
        test_vectors, matrix, torch.arange(n, device=matrix.device), product=product
    )

    row = _expand_row_index(neighborhood)
    col = neighborhood.col_indices()

    predictor_energy = (test_vectors**2 * weights).sum(dim=1)
    predictor_safe = torch.where(
        predictor_energy.abs() > _NEAR_ZERO_ENERGY_TOL,
        predictor_energy,
        torch.ones_like(predictor_energy),
    )
    target_energy = (corrected**2 * weights).sum(dim=1)

    cross = (corrected[row] * weights * test_vectors[col]).sum(dim=1)
    coefficients = cross / predictor_safe[col]
    residual = target_energy[row] - coefficients * cross
    floor = (_MIN_RESIDUAL_RTOL * target_energy[row]).clamp(min=torch.finfo(residual.dtype).tiny)
    residual = torch.maximum(residual, floor)
    values = 1.0 / residual

    return torch.sparse_csr_tensor(
        neighborhood.crow_indices(),
        neighborhood.col_indices(),
        values,
        size=(n, n),
        check_invariants=False,
    )
