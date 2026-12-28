"""Autograd is unsupported: every public boundary raises ``AutogradUnsupported``."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from tests.support.depth import capped_at
from torchalg import AutogradUnsupported, flexible_cg, pcg
from torchalg.batched_cg import BatchedPCGSolver
from torchalg.conjugate_gradient import PCGSolver
from torchalg.deflation import Deflation
from torchalg.factories import deflated_pcg
from torchalg.multigrid import AMGPreconditioner, Compiled, PreparedHierarchy, Refused, VCycle
from torchalg.preconditioners.implementations.pod import PODCoarseningStrategy
from torchalg.sparse.preconditioners.amg.variants import vcycle_amg
from torchalg.sparse.preconditioners.jacobi import JacobiPreconditioner
from torchalg.utils.pod_basis import BasisRoute, FixedRank, fit_pod
from torchalg.utils.span_selection import Euclidean, select_ritz
from torchalg.utils.spans import CoarseBasis, Snapshots, TrialSpan
from torchalg.utils.spectral import approximate_spectral_radius

_SIDE = 6
_RANK = 2


@pytest.fixture
def matrix() -> torch.Tensor:
    """The 2-D Laplacian on a ``_SIDE``-square grid, float64 CSR."""
    eye = torch.eye(_SIDE, dtype=torch.float64)
    line = 2.0 * eye - torch.diag(torch.ones(_SIDE - 1, dtype=torch.float64), 1)
    line = line - torch.diag(torch.ones(_SIDE - 1, dtype=torch.float64), -1)
    return (torch.kron(line, eye) + torch.kron(eye, line)).to_sparse_csr()


@pytest.fixture
def rhs(matrix: torch.Tensor) -> torch.Tensor:
    """A seeded right-hand side."""
    generator = torch.Generator().manual_seed(3)
    return torch.rand(matrix.shape[0], generator=generator, dtype=torch.float64)


@pytest.fixture
def tracked_matrix(matrix: torch.Tensor) -> torch.Tensor:
    """``matrix`` requiring grad."""
    return matrix.clone().requires_grad_()


@pytest.fixture
def tracked_rhs(rhs: torch.Tensor) -> torch.Tensor:
    """``rhs`` requiring grad."""
    return rhs.clone().requires_grad_()


@pytest.fixture
def snapshots(matrix: torch.Tensor) -> torch.Tensor:
    """Seeded snapshots, one per row."""
    generator = torch.Generator().manual_seed(5)
    return torch.rand(4, matrix.shape[0], generator=generator, dtype=torch.float64)


@pytest.fixture
def tracked_snapshots(snapshots: torch.Tensor) -> torch.Tensor:
    """``snapshots`` requiring grad."""
    return snapshots.clone().requires_grad_()


@pytest.fixture
def tracked_basis(snapshots: torch.Tensor) -> torch.Tensor:
    """A POD basis requiring grad."""
    basis = fit_pod(Snapshots(snapshots), FixedRank(_RANK), BasisRoute.SVD).basis
    return basis.clone().requires_grad_()


@pytest.fixture
def rhs_basis(rhs: torch.Tensor) -> torch.Tensor:
    """A one-column POD basis of ``rhs``."""
    return fit_pod(Snapshots(rhs[None]), FixedRank(1), BasisRoute.SVD).basis


type Call = Callable[[], object]


@pytest.fixture
def solve_calls(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    tracked_matrix: torch.Tensor,
    tracked_rhs: torch.Tensor,
    tracked_basis: torch.Tensor,
    rhs_basis: torch.Tensor,
) -> dict[str, Call]:
    """Every solve entry point, each given one tracked operand ."""
    block = torch.stack([rhs, rhs], dim=1)
    return {
        "pcg-matrix": lambda: pcg(tracked_matrix, rhs),
        "pcg-rhs": lambda: pcg(matrix, tracked_rhs),
        "pcg-x0": lambda: pcg(matrix, rhs, x0=tracked_rhs),
        "pcg-x-exact": lambda: pcg(matrix, rhs, x_exact=tracked_rhs),
        "solver-class": lambda: PCGSolver().solve(tracked_matrix, rhs),
        "fcg": lambda: flexible_cg(matrix, tracked_rhs),
        "deflated-basis": lambda: deflated_pcg(
            matrix, rhs, deflation=Deflation.build(matrix, tracked_basis)
        ),
        "deflated-matrix": lambda: deflated_pcg(
            tracked_matrix, rhs, deflation=Deflation.build(matrix, rhs_basis)
        ),
        "deflated-rhs": lambda: deflated_pcg(
            matrix,
            tracked_rhs,
            deflation=Deflation.build(matrix, rhs_basis),
        ),
        "deflated-x0": lambda: deflated_pcg(
            matrix,
            rhs,
            deflation=Deflation.build(matrix, rhs_basis),
            x0=tracked_rhs,
        ),
        "batched-solve": lambda: BatchedPCGSolver().solve(tracked_matrix, block, iterations=2),
        "batched-trace": lambda: BatchedPCGSolver().trace(
            matrix, block.clone().requires_grad_(), iterations=2
        ),
    }


@pytest.mark.parametrize(
    "name",
    [
        "pcg-matrix",
        "pcg-rhs",
        "pcg-x0",
        "pcg-x-exact",
        "solver-class",
        "fcg",
        "deflated-basis",
        "deflated-matrix",
        "deflated-rhs",
        "deflated-x0",
        "batched-solve",
        "batched-trace",
    ],
)
def test_solve_entry_points_raise(solve_calls: dict[str, Call], name: str) -> None:
    with pytest.raises(AutogradUnsupported):
        solve_calls[name]()


def test_preconditioner_setup_raises(tracked_matrix: torch.Tensor) -> None:
    with pytest.raises(AutogradUnsupported):
        JacobiPreconditioner().setup(tracked_matrix)
    with pytest.raises(AutogradUnsupported):
        vcycle_amg(depth=capped_at(2)).setup(tracked_matrix)


def test_pod_inputs_raise(
    snapshots: torch.Tensor,
    tracked_matrix: torch.Tensor,
    tracked_snapshots: torch.Tensor,
    tracked_basis: torch.Tensor,
) -> None:
    with pytest.raises(AutogradUnsupported):
        Snapshots(tracked_snapshots)
    with pytest.raises(AutogradUnsupported):
        TrialSpan(tracked_snapshots.mT)
    with pytest.raises(AutogradUnsupported):
        select_ritz(TrialSpan(snapshots.mT), tracked_matrix, FixedRank(_RANK), Euclidean())
    with pytest.raises(AutogradUnsupported):
        PODCoarseningStrategy(CoarseBasis(tracked_basis))


def test_spectral_radius_raises(tracked_matrix: torch.Tensor) -> None:
    with pytest.raises(AutogradUnsupported):
        approximate_spectral_radius(tracked_matrix, lambda n: torch.ones(n, dtype=torch.float64))


def test_no_grad_keeps_a_tracked_operand_usable(
    tracked_matrix: torch.Tensor, rhs: torch.Tensor
) -> None:
    """The boundary refuses recording, not the tensor: under ``no_grad`` nothing records."""
    with torch.no_grad():
        _, result = pcg(tracked_matrix, rhs)

    assert result.converged


@pytest.fixture
def amg_over_tracked_matrix(tracked_matrix: torch.Tensor) -> AMGPreconditioner:
    """A hierarchy set up under ``no_grad`` over a tensor that requires grad."""
    with torch.no_grad():
        return vcycle_amg(depth=capped_at(2)).setup(tracked_matrix)


def test_apply_under_grad_rejects_a_tracked_residual(
    amg_over_tracked_matrix: AMGPreconditioner, tracked_rhs: torch.Tensor
) -> None:
    with pytest.raises(AutogradUnsupported):
        amg_over_tracked_matrix.apply(tracked_rhs)


def test_setup_stores_a_detached_matrix(amg_over_tracked_matrix: AMGPreconditioner) -> None:
    assert not amg_over_tracked_matrix.matrix.requires_grad


@pytest.fixture
def amg_over_parameter(matrix: torch.Tensor) -> AMGPreconditioner:
    """A hierarchy set up under ``no_grad`` over an ``nn.Parameter`` matrix."""
    with torch.no_grad():
        return vcycle_amg(depth=capped_at(2)).setup(torch.nn.Parameter(matrix))


def test_move_after_a_detached_setup_keeps_the_matrix_untracked(
    amg_over_parameter: AMGPreconditioner, rhs: torch.Tensor
) -> None:
    """``.to()`` re-applies over the stored matrix: it stays detached and the torch cycle applies."""
    amg_over_parameter.to(torch.float64)

    assert not amg_over_parameter.matrix.requires_grad
    assert not amg_over_parameter.apply(rhs).requires_grad


@pytest.fixture(params=[Compiled, Refused], ids=["compiled", "refused"])
def prepared_form(
    request: pytest.FixtureRequest, matrix: torch.Tensor
) -> tuple[PreparedHierarchy, VCycle]:
    """A prepared hierarchy whose form is ``Compiled`` or ``Refused``, with its cycle."""
    amg = vcycle_amg(depth=capped_at(2)).setup(matrix)
    hierarchy = amg._hierarchy
    assert hierarchy is not None
    assert isinstance(hierarchy.form, Compiled)
    if request.param is Refused:
        hierarchy = hierarchy.levels.exported(Refused())
    assert isinstance(amg._cycle, VCycle)
    return hierarchy, amg._cycle


def test_cycle_apply_rejects_a_tracked_rhs(
    prepared_form: tuple[PreparedHierarchy, VCycle], tracked_rhs: torch.Tensor
) -> None:
    hierarchy, cycle = prepared_form
    with pytest.raises(AutogradUnsupported):
        cycle.apply(hierarchy, tracked_rhs)


@pytest.fixture
def jacobi_over_matrix(matrix: torch.Tensor) -> JacobiPreconditioner:
    """A Jacobi preconditioner set up over the untracked Laplacian."""
    return JacobiPreconditioner().setup(matrix)


def test_apply_rejects_tracked_residual_only_outside_inference_mode(
    jacobi_over_matrix: JacobiPreconditioner, tracked_rhs: torch.Tensor
) -> None:
    with pytest.raises(AutogradUnsupported):
        jacobi_over_matrix.apply(tracked_rhs)

    with torch.inference_mode():
        out = jacobi_over_matrix.apply(tracked_rhs)

    assert not out.requires_grad
