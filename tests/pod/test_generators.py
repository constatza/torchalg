"""Tests for the torch snapshot generators of the POD and Ritz pipeline."""

from __future__ import annotations

import pytest
import torch

from torchalg import AutogradUnsupported, BatchedPCGSolver, NativeLoopUnavailable
from torchalg.models.execution import RefusalReason
from torchalg.preconditioners.implementations import JacobiPreconditioner
from torchalg.preconditioners.implementations.pod.generators import (
    SmoothedOperator,
    _damped_block,
    _gaussian,
    _torch_damped_block,
    damped_subspace_iteration,
    pcg_error_snapshots,
)
from torchalg.utils import native
from torchalg.utils.spans import TrialSpan

from .conftest import (
    GENERATOR_COUNT,
    GENERATOR_SEED,
    GENERATOR_STEPS,
    GENERATOR_SWEEPS,
    GENERATOR_WIDTH,
)

NATIVE_ATOL = 1e-12
"""Projector agreement of the native loop and the torch oracle: faer and LAPACK differ only in
column signs and rounding, float64, ``n = 64``."""
CSR_DENSE_ATOL = 1e-10
"""Snapshot-row agreement of the CSR and dense PCG paths, float64, ``n = 64``."""
PROJECTOR_ATOL = 1e-9
"""Projector agreement between two orthonormalisations of one span, float64, ``n = 64``."""


def _projector(basis: torch.Tensor) -> torch.Tensor:
    q, _ = torch.linalg.qr(basis)
    return q @ q.mT


def _damped(problems: list[SmoothedOperator], **overrides: int) -> TrialSpan:
    arguments = {
        "width": GENERATOR_WIDTH,
        "sweeps": GENERATOR_SWEEPS,
        "qr_every": 3,
        "seed": GENERATOR_SEED,
    } | overrides
    return damped_subspace_iteration(problems, **arguments)


def _hand_loop(operator: SmoothedOperator, seed: int, qr_every: int) -> torch.Tensor:
    """The prototype loop, written out independently of the implementation."""
    matrix = operator.matrix
    generator = torch.Generator().manual_seed(seed)
    e = torch.randn(matrix.shape[0], GENERATOR_WIDTH, dtype=matrix.dtype, generator=generator)
    done = 0
    while done < GENERATOR_SWEEPS:
        chunk = min(qr_every, GENERATOR_SWEEPS - done)
        for _ in range(chunk):
            e = e - operator.preconditioner.apply(matrix @ e)
        done += chunk
        e, _ = torch.linalg.qr(e)
    return e


def test_damped_deterministic(smoothed_dense: SmoothedOperator) -> None:
    first = _damped([smoothed_dense])
    again = _damped([smoothed_dense])
    other = _damped([smoothed_dense], seed=GENERATOR_SEED + 1)
    assert torch.equal(first.basis, again.basis)
    assert not torch.allclose(_projector(first.basis), _projector(other.basis))


def test_outputs_are_ordinary_tensors(smoothed_dense: SmoothedOperator) -> None:
    """An inference tensor would refuse in-place writes and autograd downstream."""
    span = _damped([smoothed_dense])
    snapshots = pcg_error_snapshots(
        [smoothed_dense], GENERATOR_COUNT, GENERATOR_STEPS, GENERATOR_SEED
    )
    assert not span.basis.is_inference()
    assert not snapshots.rows.is_inference()


def test_damped_matches_hand_loop(smoothed_dense: SmoothedOperator) -> None:
    span = _damped([smoothed_dense])
    expected = _hand_loop(smoothed_dense, GENERATOR_SEED, qr_every=3)
    assert torch.allclose(_projector(span.basis), _projector(expected), atol=PROJECTOR_ATOL)


def test_damped_pools_problems(
    smoothed_dense: SmoothedOperator, smoothed_shifted: SmoothedOperator
) -> None:
    span = _damped([smoothed_dense, smoothed_shifted])
    assert span.basis.shape == (64, 2 * GENERATOR_WIDTH)


def test_damped_qr_every_invariance(smoothed_dense: SmoothedOperator) -> None:
    often = _damped([smoothed_dense], qr_every=1)
    once = _damped([smoothed_dense], qr_every=GENERATOR_SWEEPS)
    assert torch.allclose(_projector(often.basis), _projector(once.basis), atol=PROJECTOR_ATOL)


ORACLE_SWEEPS = 300
"""Sweeps for the dominant-eigenspace oracle: the fixture's gap ratio is about 0.90, so the
span error is about ``0.90 ** 300``, far below ``PROJECTOR_ATOL``."""
ORACLE_MIN_GAP = 0.05
"""Smallest relative gap between the ``width``-th and next ``|1 - mu|`` the oracle accepts."""


def test_damped_spans_dominant_eigenspace(
    smoothed_dense: SmoothedOperator, generator_matrix: torch.Tensor
) -> None:
    """The span is the dominant eigenspace of ``I - M A`` (dense eigensolve oracle).

    With ``M = D^-1``, ``M A = D^-1/2 S D^1/2`` for symmetric ``S = D^-1/2 A D^-1/2``, so the
    eigenvectors of ``I - M A`` are ``D^-1/2 v`` with eigenvalues ``1 - sigma(S)``. Undamped
    Jacobi on the grid Laplacian has a spectrum symmetric about 0, so the dominant space holds
    the smooth modes and their checkerboard mirrors alike.
    """
    inv_sqrt_diag = torch.diagonal(generator_matrix).rsqrt()
    symmetric = inv_sqrt_diag[:, None] * generator_matrix * inv_sqrt_diag[None, :]
    sigma, vectors = torch.linalg.eigh(symmetric)
    magnitude, order = (1.0 - sigma).abs().sort(descending=True)
    gap = 1.0 - float(magnitude[GENERATOR_WIDTH] / magnitude[GENERATOR_WIDTH - 1])
    assert gap > ORACLE_MIN_GAP, f"fixture has no eigen-gap at width {GENERATOR_WIDTH}: {gap}"
    expected = inv_sqrt_diag[:, None] * vectors[:, order[:GENERATOR_WIDTH]]

    span = _damped([smoothed_dense], sweeps=ORACLE_SWEEPS, qr_every=5)

    assert torch.allclose(_projector(span.basis), _projector(expected), atol=PROJECTOR_ATOL)


def test_damped_csr_matches_dense(
    smoothed_dense: SmoothedOperator, smoothed_csr: SmoothedOperator
) -> None:
    dense = _damped([smoothed_dense])
    sparse = _damped([smoothed_csr])
    assert torch.allclose(_projector(dense.basis), _projector(sparse.basis), atol=PROJECTOR_ATOL)


def test_pcg_error_rows_match_direct_solve(smoothed_dense: SmoothedOperator) -> None:
    snapshots = pcg_error_snapshots(
        [smoothed_dense], count=GENERATOR_COUNT, steps=GENERATOR_STEPS, seed=GENERATOR_SEED
    )
    matrix = smoothed_dense.matrix
    generator = torch.Generator().manual_seed(GENERATOR_SEED)
    z = torch.randn(matrix.shape[0], GENERATOR_COUNT, dtype=matrix.dtype, generator=generator)
    x = BatchedPCGSolver(smoothed_dense.preconditioner).solve(
        matrix, matrix @ z, iterations=GENERATOR_STEPS
    )
    assert snapshots.rows.shape == (GENERATOR_COUNT, 64)
    assert torch.allclose(snapshots.rows, (z - x).T)


def test_pcg_error_pools_problems(
    smoothed_dense: SmoothedOperator, smoothed_shifted: SmoothedOperator
) -> None:
    snapshots = pcg_error_snapshots(
        [smoothed_dense, smoothed_shifted],
        count=GENERATOR_COUNT,
        steps=GENERATOR_STEPS,
        seed=GENERATOR_SEED,
    )
    assert snapshots.rows.shape == (2 * GENERATOR_COUNT, 64)


def test_pcg_error_deterministic(smoothed_dense: SmoothedOperator) -> None:
    def run(seed: int) -> torch.Tensor:
        return pcg_error_snapshots(
            [smoothed_dense], count=GENERATOR_COUNT, steps=GENERATOR_STEPS, seed=seed
        ).rows

    assert torch.equal(run(GENERATOR_SEED), run(GENERATOR_SEED))
    assert not torch.allclose(run(GENERATOR_SEED), run(GENERATOR_SEED + 1))


def test_pcg_error_csr_matches_dense(
    smoothed_dense: SmoothedOperator, smoothed_csr: SmoothedOperator
) -> None:
    def run(problem: SmoothedOperator) -> torch.Tensor:
        return pcg_error_snapshots(
            [problem], count=GENERATOR_COUNT, steps=GENERATOR_STEPS, seed=GENERATOR_SEED
        ).rows

    assert torch.allclose(run(smoothed_dense), run(smoothed_csr), atol=CSR_DENSE_ATOL)


@pytest.mark.parametrize(
    "override",
    [{"width": 0}, {"sweeps": 0}, {"qr_every": 0}],
)
def test_damped_rejects_non_positive(
    smoothed_dense: SmoothedOperator, override: dict[str, int]
) -> None:
    with pytest.raises(ValueError):
        _damped([smoothed_dense], **override)


@pytest.mark.parametrize("override", [{"count": 0}, {"steps": 0}])
def test_pcg_error_rejects_non_positive(
    smoothed_dense: SmoothedOperator, override: dict[str, int]
) -> None:
    arguments = {"count": GENERATOR_COUNT, "steps": GENERATOR_STEPS, "seed": 0} | override
    with pytest.raises(ValueError):
        pcg_error_snapshots([smoothed_dense], **arguments)


def test_rejects_empty_problems() -> None:
    with pytest.raises(ValueError):
        _damped([])
    with pytest.raises(ValueError):
        pcg_error_snapshots([], count=1, steps=1, seed=0)


def test_rejects_mismatched_sizes(
    smoothed_dense: SmoothedOperator, smoothed_small: SmoothedOperator
) -> None:
    with pytest.raises(ValueError):
        _damped([smoothed_dense, smoothed_small])


def test_rejects_mismatched_dtypes(
    smoothed_dense: SmoothedOperator, smoothed_float32: SmoothedOperator
) -> None:
    with pytest.raises(ValueError):
        _damped([smoothed_dense, smoothed_float32])


def test_smoothed_operator_rejects_non_square(non_square_matrix: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        SmoothedOperator(non_square_matrix, JacobiPreconditioner())


def test_damped_rejects_width_above_size(
    smoothed_dense: SmoothedOperator, smoothed_csr: SmoothedOperator
) -> None:
    """Dense (torch) and CSR (native) raise alike, before any dispatch."""
    for problem in (smoothed_dense, smoothed_csr):
        with pytest.raises(ValueError, match="width"):
            _damped([problem], width=problem.matrix.shape[0] + 1)


def test_generators_reject_autograd(smoothed_requires_grad: SmoothedOperator) -> None:
    with pytest.raises(AutogradUnsupported):
        _damped([smoothed_requires_grad])
    with pytest.raises(AutogradUnsupported):
        pcg_error_snapshots(
            [smoothed_requires_grad], count=GENERATOR_COUNT, steps=GENERATOR_STEPS, seed=0
        )


def test_smoothed_operator_rejects_unready_preconditioner(generator_matrix: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        SmoothedOperator(generator_matrix, JacobiPreconditioner())


def _oracle_projector(operator: SmoothedOperator, qr_every: int) -> torch.Tensor:
    """The torch loop's projector from the very start block the native path uses."""
    block = _gaussian(operator.matrix, GENERATOR_WIDTH, GENERATOR_SEED)
    return _projector(_torch_damped_block(operator, block, GENERATOR_SWEEPS, qr_every))


@pytest.mark.parametrize("qr_every", [1, 3, GENERATOR_SWEEPS, 100])
def test_native_damped_matches_torch_oracle(
    smoothed_native: SmoothedOperator, qr_every: int
) -> None:
    native_block = _damped_block(
        smoothed_native, GENERATOR_WIDTH, GENERATOR_SWEEPS, qr_every, GENERATOR_SEED
    )
    assert torch.allclose(
        _projector(native_block), _oracle_projector(smoothed_native, qr_every), atol=NATIVE_ATOL
    )


def test_native_damped_qr_schedule(smoothed_native: SmoothedOperator) -> None:
    every, once = (
        _projector(
            _damped_block(
                smoothed_native, GENERATOR_WIDTH, GENERATOR_SWEEPS, qr_every, GENERATOR_SEED
            )
        )
        for qr_every in (1, GENERATOR_SWEEPS)
    )
    assert torch.allclose(every, once, atol=NATIVE_ATOL)


def test_native_damped_block_is_orthonormal(smoothed_native: SmoothedOperator) -> None:
    block = _damped_block(smoothed_native, GENERATOR_WIDTH, GENERATOR_SWEEPS, 3, GENERATOR_SEED)
    identity = torch.eye(GENERATOR_WIDTH, dtype=block.dtype)
    assert torch.allclose(block.mT @ block, identity, atol=NATIVE_ATOL)


def test_native_damped_refuses_an_unexportable_preconditioner(
    smoothed_unexportable: SmoothedOperator,
) -> None:
    with pytest.raises(NativeLoopUnavailable) as raised:
        _damped_block(smoothed_unexportable, GENERATOR_WIDTH, GENERATOR_SWEEPS, 3, GENERATOR_SEED)
    assert raised.value.reason is RefusalReason.NO_EXPORT


def test_damped_subspace_iteration_refuses_an_unexportable_preconditioner(
    smoothed_unexportable: SmoothedOperator,
) -> None:
    with pytest.raises(NativeLoopUnavailable):
        _damped([smoothed_unexportable])


def test_csr_runs_native_and_dense_runs_torch(
    monkeypatch: pytest.MonkeyPatch,
    smoothed_csr: SmoothedOperator,
    smoothed_dense: SmoothedOperator,
) -> None:
    calls: list[int] = []
    run = native.damped_block

    def spy(
        matrix: torch.Tensor,
        start: torch.Tensor,
        preconditioner: native.PcgPreconditioner,
        sweeps: int,
        qr_every: int,
    ) -> torch.Tensor:
        calls.append(1)
        return run(matrix, start, preconditioner, sweeps, qr_every)

    monkeypatch.setattr(native, "damped_block", spy)
    _damped([smoothed_dense])
    assert calls == []
    _damped([smoothed_csr])
    assert calls == [1]
