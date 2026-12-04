"""Per-test-vector weighting for Bootstrap AMG, shared by the dense and sparse trees.

Promoted out of ``preconditioners.implementations.amg._algebraic_distance``
(same "one legitimate shared edge" precedent as
``torchalg.utils.spectral``'s ``approximate_spectral_radius``, which both trees
import while the sparse tree never imports the dense one): the only
format-dependent operations here are ``matrix @ test_vectors``/``T @
test_vectors``, plain matrix-vector products that dispatch correctly
whether ``matrix``/``T`` are dense or sparse CSR, so the function itself
never needs to branch on format - only a caller choosing a dense or sparse
``matrix`` does.

References:
    - Brandt, A., Brannick, J., Kahl, K., & Livshits, I. (2015). Bootstrap
      algebraic multigrid: status report, open problems, and outlook. Numer.
      Math. Theor. Meth. Appl. 8(1). arXiv:1406.1819. Cited as [STATUS14].
"""

from __future__ import annotations

import torch

_NEAR_ZERO_ENERGY_TOL = 1e-14
"""Test-vector energies with magnitude below this are treated as 1.0 when
computing weights, protecting against division by near-zero."""


def test_vector_weights(
    test_vectors: torch.Tensor,
    matrix: torch.Tensor,
    composite: torch.Tensor | None = None,
    product: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-test-vector weights ``omega_kappa``.

    ``omega_kappa = <T v^(kappa), v^(kappa)> / <A v^(kappa), v^(kappa)>``.
    ``T = C^T C`` is the composite-interpolation Gram operator ``P_l^H P_l``
    ([STATUS14] Sec. 4) of the composite interpolation ``C``;
    ``<T v, v> = ||C v||^2``, so the weights take ``C`` and never form the
    ``(n, n)`` matrix ``T``. ``composite = None`` uses the ``T = I``
    reduction to a pure ``A``-energy weighting, valid "on the finest level,
    or before any MGE enrichment" - i.e. whenever no composite
    interpolation has been built yet, which is every level when MGE
    (``k_e``) is disabled, and the finest level regardless.
    **TODO(bamg-fidelity, needs-check):** the ``T``-weighted generalization
    used here for ``k_e > 0`` is not confirmed against [STATUS14], which
    states ``omega_kappa`` only via ``||v||_A^2`` (no ``T`` term); see
    ``_mge.py``'s module docstring for the full status of this gap.

    Cost:
        ``W = 4 n k + 3 k``, ``Q = V (2 n k + k)``, ``D = ceil(log2 n) + 5``, ``L = 11``, ``S = 0``,
        for ``k`` test vectors of length ``n``: the ``A``-energy ``<A v, v>`` and the numerator
        ``||v||^2``, each a product and a column sum (``2 n k``), then a guarded divide. ``Q`` is
        the ideal one-pass traffic; executed, each elementwise step writes an ``n k`` temporary.

        Breakdown: Added when the arguments ask for it: the product ``A V`` (``2 z k``, ``D =
        ceil(log2 m) + 1``) when ``product`` is ``None``, and for ``composite`` with ``z_C`` entries
        and ``m`` rows the product ``2 z_C k + 2 m k`` in place of the numerator's ``2 n k``.

        Complexity: ``O(n k)`` time, ``O(n k)`` workspace.

        Roofline: ``W/Q`` is about 0.25 flop per byte (memory-bound).

        Work-depth: ``W/D = 4 n k / (ceil(log2 n) + 5)`` (parallel: columns are
        independent, the sum over ``n`` is a tree).

    Args:
        test_vectors (torch.Tensor): Test vectors ``V``, shape ``(n, k)``.
        matrix (torch.Tensor): Dense or sparse CSR matrix ``A``, shape
            ``(n, n)``.
        composite (torch.Tensor | None): Composite interpolation ``C``
            (dense or sparse CSR), shape ``(m, n)``; ``None`` for the
            ``T = I`` reduction.
        product (torch.Tensor | None): ``matrix @ test_vectors``, shape ``(n, k)``,
            when the caller already holds it; ``None`` computes it here.

    Returns:
        torch.Tensor: Weight vector, shape ``(k,)``.
    """
    if product is None:
        product = matrix @ test_vectors
    energy = (test_vectors * product).sum(dim=0)
    energy_safe = torch.where(energy.abs() > _NEAR_ZERO_ENERGY_TOL, energy, torch.ones_like(energy))
    numerator = (
        (test_vectors**2).sum(dim=0)
        if composite is None
        else ((composite @ test_vectors) ** 2).sum(dim=0)
    )
    return numerator / energy_safe
