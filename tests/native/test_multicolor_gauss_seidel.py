"""Multicolour symmetric Gauss-Seidel: colouring, a scalar reference, and every path.

The native sweeps, the sparse torch sweeps and the dense sweeps are each checked against
a scalar loop over the rows in colour order (rounding class: rel <= 1e-12), and against
each other; the greedy colouring is checked to be proper and first-fit.
"""

from __future__ import annotations

import pickle

import pytest
import torch

from torchalg.preconditioners.implementations.amg.smoothers import (
    MulticolorGaussSeidelSmoother as DenseMulticolorGaussSeidelSmoother,
)
from torchalg.sparse.preconditioners.amg import _gauss_seidel as gauss_seidel_module
from torchalg.sparse.preconditioners.amg._gauss_seidel import (
    ZERO_PIVOT_TOL,
    NativeSymmetricGaussSeidel,
    PreparedMulticolorGaussSeidel,
    SweepProducts,
    prepare_csr_gauss_seidel,
)
from torchalg.sparse.preconditioners.amg.smoothers import MulticolorGaussSeidelSmoother
from torchalg.utils import native
from torchalg.utils.device import moved_to

REL_TOL = 1e-12
STEPS = 2
EXPLICIT = SweepProducts.EXPLICIT


def _close(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    return bool((actual - expected).norm() <= REL_TOL * expected.norm())


def _scalar_reference(
    dense: torch.Tensor,
    color: torch.Tensor,
    rhs: torch.Tensor,
    x: torch.Tensor,
    steps: int,
    rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Row-by-row symmetric Gauss-Seidel visiting rows by ascending ``(colour, row)``.

    A zero pivot sets its row to ``b_i`` minus the products over the columns not yet
    visited in this sweep (later colours forward, earlier colours backward).
    """
    n = dense.shape[0]
    order = sorted(range(n), key=lambda i: (int(color[i]), i))
    active = set(range(n)) if rows is None else {int(i) for i in rows}
    x = x.clone()
    for _ in range(steps):
        for forward, sequence in ((True, order), (False, order[::-1])):
            for i in sequence:
                if i not in active:
                    continue
                pivot = dense[i, i]
                if pivot.abs() > ZERO_PIVOT_TOL:
                    off = dense[i] @ x - pivot * x[i]
                    x[i] = (rhs[i] - off) / pivot
                    continue
                later = color > color[i] if forward else color < color[i]
                x[i] = rhs[i] - torch.where(later, dense[i], 0.0) @ x
    return x


@pytest.fixture
def mc_dense(ilu_dense: torch.Tensor) -> torch.Tensor:
    """Symmetric and nonsymmetric dense test matrices."""
    return ilu_dense


@pytest.fixture
def mc_csr(ilu_csr: torch.Tensor) -> torch.Tensor:
    """``mc_dense`` as CSR, in both index widths."""
    return ilu_csr


@pytest.fixture
def zero_pivot_dense(spd_dense: torch.Tensor) -> torch.Tensor:
    """``spd_dense`` with ``a_33 = 0``: that row freezes to its target."""
    zeroed = spd_dense.clone()
    zeroed[3, 3] = 0.0
    return zeroed


@pytest.fixture
def zero_pivot_csr(zero_pivot_dense: torch.Tensor) -> torch.Tensor:
    """``zero_pivot_dense`` as CSR with the zero diagonal stored."""
    pattern = zero_pivot_dense.clone()
    pattern[3, 3] = 1.0
    csr = pattern.to_sparse_csr()
    return torch.sparse_csr_tensor(
        csr.crow_indices(),
        csr.col_indices(),
        zero_pivot_dense[pattern != 0],
        csr.shape,
        check_invariants=False,
    )


@pytest.fixture(params=[None, 1, 4], ids=["vector", "k1", "k4"])
def columns(request: pytest.FixtureRequest) -> int | None:
    """Right-hand-side width: ``(n,)`` or ``(n, k)``."""
    return request.param


def _pair(n: int, columns: int | None, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    shape = (n,) if columns is None else (n, columns)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float64),
        torch.randn(shape, generator=generator, dtype=torch.float64),
    )


@pytest.fixture
def mc_pair(mc_dense: torch.Tensor, columns: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded ``(rhs, x)`` for ``mc_dense``."""
    return _pair(mc_dense.shape[0], columns, 17)


@pytest.fixture
def zero_pivot_pair(zero_pivot_dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Seeded vector ``(rhs, x)`` for ``zero_pivot_dense``."""
    return _pair(zero_pivot_dense.shape[0], None, 23)


@pytest.fixture
def every_third_row(mc_dense: torch.Tensor) -> torch.Tensor:
    """Updatable rows of a masked sweep."""
    return torch.arange(0, mc_dense.shape[0], 3)


def _native(matrix: torch.Tensor) -> NativeSymmetricGaussSeidel:
    prepared = prepare_csr_gauss_seidel(matrix, EXPLICIT, "multicolor")
    assert isinstance(prepared, NativeSymmetricGaussSeidel)
    assert prepared.order == "multicolor"
    return prepared


def _torch(matrix: torch.Tensor) -> PreparedMulticolorGaussSeidel:
    prepared = gauss_seidel_module._prepare_torch(matrix, EXPLICIT, native.SweepOrder.MULTICOLOR)
    assert isinstance(prepared, PreparedMulticolorGaussSeidel)
    return prepared


class TestSweepOrderBoundary:
    @pytest.mark.parametrize("order", [native.SweepOrder.MULTICOLOR, "multicolor"])
    def test_string_and_member_prepare_the_same_smoother(
        self, mc_csr: torch.Tensor, order: native.SweepOrder | str
    ) -> None:
        prepared = prepare_csr_gauss_seidel(mc_csr, EXPLICIT, order)
        assert isinstance(prepared, NativeSymmetricGaussSeidel)
        assert prepared.order is native.SweepOrder.MULTICOLOR

    def test_unknown_order_raises(self, mc_csr: torch.Tensor) -> None:
        with pytest.raises(ValueError, match="not a valid SweepOrder"):
            prepare_csr_gauss_seidel(mc_csr, EXPLICIT, "reverse")


class TestGreedyColoring:
    def test_no_stored_entry_joins_two_rows_of_one_colour(
        self, mc_csr: torch.Tensor, mc_dense: torch.Tensor
    ) -> None:
        color = native.greedy_coloring(mc_csr)
        linked = ((mc_dense != 0) | (mc_dense.T != 0)).fill_diagonal_(False)
        assert not (linked & (color[:, None] == color[None, :])).any()

    def test_each_row_takes_the_smallest_colour_its_earlier_neighbours_leave(
        self, mc_csr: torch.Tensor, mc_dense: torch.Tensor
    ) -> None:
        color = native.greedy_coloring(mc_csr).tolist()
        linked = (mc_dense != 0) | (mc_dense.T != 0)
        for i in range(len(color)):
            taken = {color[j] for j in range(i) if linked[i, j]}
            assert color[i] == min(set(range(len(taken) + 1)) - taken)


class TestScalarReference:
    def test_native_matches(
        self, mc_csr: torch.Tensor, mc_dense: torch.Tensor, mc_pair: tuple[torch.Tensor, ...]
    ) -> None:
        rhs, x = mc_pair
        color = native.greedy_coloring(mc_csr)
        expected = _scalar_reference(mc_dense, color, rhs, x, STEPS)
        assert _close(_native(mc_csr).smooth(rhs, x, STEPS), expected)

    def test_torch_matches(
        self, mc_csr: torch.Tensor, mc_dense: torch.Tensor, mc_pair: tuple[torch.Tensor, ...]
    ) -> None:
        rhs, x = mc_pair
        color = native.greedy_coloring(mc_csr)
        expected = _scalar_reference(mc_dense, color, rhs, x, STEPS)
        assert _close(_torch(mc_csr).smooth(rhs, x, STEPS), expected)

    def test_dense_matches(
        self, mc_csr: torch.Tensor, mc_dense: torch.Tensor, mc_pair: tuple[torch.Tensor, ...]
    ) -> None:
        rhs, x = mc_pair
        color = native.greedy_coloring(mc_csr)
        expected = _scalar_reference(mc_dense, color, rhs, x, STEPS)
        dense = DenseMulticolorGaussSeidelSmoother().prepare(mc_dense)
        assert _close(dense.smooth(rhs, x, STEPS), expected)

    def test_masked_rows_match(
        self,
        mc_csr: torch.Tensor,
        mc_dense: torch.Tensor,
        mc_pair: tuple[torch.Tensor, ...],
        every_third_row: torch.Tensor,
    ) -> None:
        rhs, x = mc_pair
        color = native.greedy_coloring(mc_csr)
        expected = _scalar_reference(mc_dense, color, rhs, x, STEPS, every_third_row)
        native_out = _native(mc_csr).smooth(rhs, x, STEPS, rows=every_third_row)
        torch_out = _torch(mc_csr).smooth(rhs, x, STEPS, rows=every_third_row)
        assert _close(native_out, expected)
        assert _close(torch_out, expected)
        frozen = torch.ones(x.shape[0], dtype=torch.bool)
        frozen[every_third_row] = False
        assert torch.equal(native_out[frozen], x[frozen])

    def test_zero_pivot_freezes_on_every_path(
        self,
        zero_pivot_csr: torch.Tensor,
        zero_pivot_dense: torch.Tensor,
        zero_pivot_pair: tuple[torch.Tensor, ...],
    ) -> None:
        rhs, x = zero_pivot_pair
        color = native.greedy_coloring(zero_pivot_csr)
        expected = _scalar_reference(zero_pivot_dense, color, rhs, x, STEPS)
        dense = DenseMulticolorGaussSeidelSmoother().prepare(zero_pivot_dense)
        assert _close(_native(zero_pivot_csr).smooth(rhs, x, STEPS), expected)
        assert _close(_torch(zero_pivot_csr).smooth(rhs, x, STEPS), expected)
        assert _close(dense.smooth(rhs, x, STEPS), expected)


class TestPathsAgree:
    def test_sparse_smoother_matches_the_dense_oracle(
        self, mc_csr: torch.Tensor, mc_dense: torch.Tensor, mc_pair: tuple[torch.Tensor, ...]
    ) -> None:
        rhs, _ = mc_pair
        sparse = MulticolorGaussSeidelSmoother().prepare(mc_csr)
        dense = DenseMulticolorGaussSeidelSmoother().prepare(mc_dense)
        assert _close(sparse.smooth_from_zero(rhs, STEPS), dense.smooth_from_zero(rhs, STEPS))

    def test_native_matches_torch_from_zero(
        self, mc_csr: torch.Tensor, mc_pair: tuple[torch.Tensor, ...]
    ) -> None:
        rhs, _ = mc_pair
        expected = _torch(mc_csr).smooth_from_zero(rhs, STEPS)
        assert _close(_native(mc_csr).smooth_from_zero(rhs, STEPS), expected)


class TestOrderSurvives:
    def test_pickle_keeps_the_order(
        self, mc_csr: torch.Tensor, mc_pair: tuple[torch.Tensor, ...]
    ) -> None:
        rhs, x = mc_pair
        prepared = _native(mc_csr)
        loaded = pickle.loads(pickle.dumps(prepared))
        assert isinstance(loaded, NativeSymmetricGaussSeidel)
        assert loaded.order == "multicolor"
        assert torch.equal(loaded.smooth(rhs, x, STEPS), prepared.smooth(rhs, x, STEPS))

    def test_float32_move_resolves_the_torch_multicolour_sweeps(
        self, mc_csr: torch.Tensor, mc_pair: tuple[torch.Tensor, ...]
    ) -> None:
        rhs, _ = mc_pair
        moved = moved_to(_native(mc_csr), torch.device("cpu"), torch.float32)
        assert isinstance(moved, PreparedMulticolorGaussSeidel)
        expected = _torch(mc_csr.to(torch.float32)).smooth_from_zero(rhs.float(), STEPS)
        assert torch.equal(moved.smooth_from_zero(rhs.float(), STEPS), expected)

    def test_float64_host_move_resolves_the_native_multicolour_sweeps(
        self, mc_csr: torch.Tensor, mc_pair: tuple[torch.Tensor, ...]
    ) -> None:
        rhs, x = mc_pair
        torch_path = _torch(mc_csr)
        moved = moved_to(torch_path, torch.device("cpu"), torch.float64)
        assert isinstance(moved, NativeSymmetricGaussSeidel)
        assert moved.order == "multicolor"
        assert _close(moved.smooth(rhs, x, STEPS), torch_path.smooth(rhs, x, STEPS))
