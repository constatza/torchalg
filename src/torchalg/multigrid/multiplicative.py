"""The multiplicative composite of cycles: its order, its sweep and its decided form.

A composite applies ``r`` cycles ``B_0 .. B_{r-1}`` one after another, each correcting the
residual the previous ones left (multiplicative Schwarz). Both ways of running it live here:
the torch ``multiplicative_sweep`` and ``composite_form``, the pure decision of whether the
composite compiles to one native handle, from the forms of its hierarchies.

``MultiplicativeComposite`` sweeps preconditioners the caller built (an AMG, a coarse-only POD
projection, ...). It compiles through ``COMPOSITE_EXPORT_BY_DEVICE``, filled per device type
like the single-cycle registry, so the dense and sparse trees, which never import each other,
both reach it.

On the native contract the composite is one extension call when every component compiled.
A ``Refused`` component refuses the whole composite, and ``apply`` then raises
``NativeLoopUnavailable`` on a float64 CPU residual, as ``compiled_for`` does for one cycle:
the torch sweep is no fallback on that contract. Off it (float32, a strided matrix) the
components' own ``apply`` run in the torch sweep.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from enum import Enum, auto
from types import MappingProxyType
from typing import TYPE_CHECKING, assert_never

import torch
from torch import nn

from torchalg.preconditioners.base import (
    MatrixSetupPreconditioner,
    Placement,
    PreconditionerNotReadyError,
)

from .cycle import compiled_for, cycle_export
from .hierarchy import Compiled, DecidedForm, Refused, TorchCycle
from .protocols import CompiledCycle

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Self

    from torchalg.preconditioners.base import PreconditionerContext
    from torchalg.utils import native

    from .protocols import ExposesCycleForm

__all__ = [
    "COMPOSITE_EXPORT_BY_DEVICE",
    "CompositeCompiler",
    "CompositeOrder",
    "MultiplicativeComposite",
    "application_order",
    "compile_composite",
    "composite_form",
    "multiplicative_sweep",
    "register_composite_export",
]

type CompositeCompiler = Callable[
    [torch.Tensor, Sequence[CompiledCycle], Sequence[int]], Compiled | Refused
]
"""Compiles a composite over a matrix, its all-compiled cycles and the visit order, or refuses."""


class CompositeOrder(Enum):
    """Order in which a composite applies its ``r`` hierarchies ``B_0 .. B_{r-1}``.

    Attributes:
        MULTIPLICATIVE: ``B_0, ..., B_{r-1}``, one pass.
        SYMMETRIZED: ``B_0, ..., B_{r-1}, ..., B_0`` (TOMS Section 7.3, reference
            ``solver_type = 1``): symmetric when every cycle is, at ``r - 1`` extra cycles.
            Equal to ``MULTIPLICATIVE`` for one hierarchy.
    """

    MULTIPLICATIVE = auto()
    SYMMETRIZED = auto()


def application_order[T](hierarchies: tuple[T, ...], order: CompositeOrder) -> tuple[T, ...]:
    """The hierarchies (or their indices) in the order one composite application visits them.

    Cost:
        Host-side bookkeeping over ``r`` items, no tensor is touched: ``W = 0``, ``Q = 0``,
        ``D = r`` (building the tuple), ``L = 0``, ``S = 0``.

        Complexity: O(r) time and memory.

        Roofline: no data is touched (W = 0, Q = 0); not a flop roofline.

        Work-depth: W/D = 0, trivial.

    Args:
        hierarchies (tuple[T, ...]): ``B_0, ..., B_{r-1}``.
        order (CompositeOrder): Composite order.

    Returns:
        tuple[T, ...]: ``B_0 .. B_{r-1}``, or ``B_0 .. B_{r-1} .. B_0``.
    """
    match order:
        case CompositeOrder.MULTIPLICATIVE:
            return hierarchies
        case CompositeOrder.SYMMETRIZED:
            return hierarchies + hierarchies[-2::-1]


def composite_form(
    forms: Sequence[DecidedForm],
    order: CompositeOrder,
    compile: Callable[[Sequence[CompiledCycle], Sequence[int]], Compiled | Refused],
) -> DecidedForm:
    """The composite's form, decided from its hierarchies' forms.

    ``Refused`` when any hierarchy is; otherwise the first hierarchy's ``TorchCycle`` when
    any is (a half-native composite never exists); otherwise ``compile`` over the compiled
    cycles, visited in ``order`` by their indices.

    Cost:
        Host-side decision over ``r`` forms; ``compile`` is the caller's and states its own
        cost. ``W = 0``, ``Q = 0``, ``D = r``, ``L = 0``, ``S = 0``.

        Complexity: O(r) time and memory, besides ``compile``.

        Roofline: no data is touched (W = 0, Q = 0); not a flop roofline.

        Work-depth: W/D = 0, trivial.

    Args:
        forms (Sequence[DecidedForm]): The form of ``B_0, ..., B_{r-1}``.
        order (CompositeOrder): Composite order.
        compile (Callable[[Sequence[CompiledCycle], Sequence[int]], Compiled | Refused]):
            Compiles the cycles of all-compiled ``forms``, given in the order of the
            hierarchies, and the indices into them one application visits.

    Returns:
        DecidedForm: How the composite runs.
    """
    cycles: list[CompiledCycle] = []
    torch_form: TorchCycle | None = None
    for form in forms:
        match form:
            case Refused():
                return form
            case Compiled(cycle=cycle):
                cycles.append(cycle)
            case TorchCycle():
                torch_form = torch_form or form
            case unreachable:
                assert_never(unreachable)
    if torch_form is not None:
        return torch_form
    return compile(cycles, application_order(tuple(range(len(forms))), order))


def multiplicative_sweep(
    matrix: torch.Tensor,
    applies: Sequence[Callable[[torch.Tensor], torch.Tensor]],
    order: CompositeOrder,
    residual: torch.Tensor,
) -> torch.Tensor:
    """Sweep the cycles over the residual in ``order``, each correcting what is left.

    From ``x = 0``, each visited cycle adds ``x += B_j (r - A x)``.

    Cost:
        Per call with ``k`` columns and ``s`` visits (``s = 2r - 1`` symmetrized, ``r``
        multiplicative), ``z = nnz(A)`` (``n^2`` dense), ``m`` the largest row count, ``V = 8``
        bytes per ``float64``, ``w`` the index width of a sparse matrix, each visit's cycle
        costing ``W_j``, ``Q_j``, ``D_j``, ``L_j``: ``W = s (2 z + 2 n) k + sum W_j`` (the
        product, a subtraction, the correction), ``Q = s z (V + w) + sum Q_j`` (one matrix
        read per visit), ``D = sum [D_j + ceil(log2 m) + 3]`` (the visits chain), ``L = sum
        (3 + L_j)`` and ``S = 0``.

        Complexity: O(s z k) time besides the cycles, O(n k) workspace.

        Roofline: W/Q about 0.15 flop per byte besides the cycles (memory-bound SpMVs).

        Work-depth: the visits chain, so the depth is ``s`` times one visit's; the SpMV
        inside is parallel.

    Args:
        matrix (torch.Tensor): The system matrix ``A``, dense or sparse CSR, ``(n, n)``.
        applies (Sequence[Callable[[torch.Tensor], torch.Tensor]]): ``B_0, ..., B_{r-1}``,
            each mapping a residual to its correction.
        order (CompositeOrder): Order in which the cycles are visited.
        residual (torch.Tensor): The residual ``r``, shape ``(n,)`` or ``(n, k)``.

    Returns:
        torch.Tensor: The accumulated correction, same shape as ``residual``.
    """
    x = torch.zeros_like(residual)
    for apply in application_order(tuple(applies), order):
        x = x + apply(residual - matrix @ x)
    return x


_COMPILERS: dict[str, CompositeCompiler] = {}

COMPOSITE_EXPORT_BY_DEVICE: Mapping[str, CompositeCompiler] = MappingProxyType(_COMPILERS)
"""The one place that maps a device type to its whole-composite compiler, read-only.

Filled by ``register_composite_export`` (the sparse AMG package registers ``"cpu"``); on the
native contract an unlisted device type is ``Refused``."""


def register_composite_export(device_type: str, compiler: CompositeCompiler) -> None:
    """Make ``compiler`` compile every on-contract composite over a matrix on ``device_type``.

    Args:
        device_type (str): ``torch.device.type`` the compiler serves, e.g. ``"cpu"``.
        compiler (CompositeCompiler): Compiles a composite over that matrix and cycles, or
            refuses.
    """
    _COMPILERS[device_type] = compiler


def _no_compiler(
    matrix: torch.Tensor, cycles: Sequence[CompiledCycle], visits: Sequence[int]
) -> Refused:
    """The ``CompositeCompiler`` of a device nothing registered: on the contract, no native form."""
    del matrix, cycles, visits
    return Refused()


def compile_composite(
    matrix: torch.Tensor, cycles: Sequence[CompiledCycle], visits: Sequence[int]
) -> Compiled | Refused:
    """Compile a composite over ``matrix`` with the compiler registered for its device type.

    The one route every composite takes to a native handle (``BootCMatchPreconditioner`` and
    ``MultiplicativeComposite`` alike); a device type nothing registered is ``Refused``.

    Args:
        matrix (torch.Tensor): The finest matrix every cycle was compiled over.
        cycles (Sequence[CompiledCycle]): Each component's compiled cycle.
        visits (Sequence[int]): Application order, indices into ``cycles``.

    Returns:
        Compiled | Refused: The compiled composite, or the refusal.
    """
    compiler = COMPOSITE_EXPORT_BY_DEVICE.get(matrix.device.type, _no_compiler)
    return compiler(matrix, cycles, visits)


class MultiplicativeComposite(MatrixSetupPreconditioner, nn.Module):
    """A fixed linear preconditioner sweeping its components multiplicatively.

    From ``z = 0``, each component ``B_j`` visited in ``order`` adds ``z += B_j (r - A z)``.
    ``SYMMETRIZED`` over ``(M, C)`` is ``z = M r; z += C (r - A z); z += M (r - A z)``: SPD
    when ``M`` and ``C`` are. Components are given built but not set up; the composite deep
    copies them, so it owns them and one component object given to two composites is two
    independent states. ``setup`` sets each copy up on the matrix, so every component and the
    composite share one ``A``. The components that are ``nn.Module`` are submodules and the
    matrix is a buffer: ``.to(device or dtype)`` moves them all and decides the form again
    over the moved components, as ``BootCMatchComposite`` does, so a composite set up on the
    CPU stays ready after a move without a new ``setup``.

    ``placement`` is ``SEQUENTIAL_SWEEP`` when any component's is (the composite is as
    sequential as its most sequential part), else ``SPMV_BOUND``.

    Cost:
        ``r`` components, ``s`` visits (``s = 2r - 1`` symmetrized, ``r`` multiplicative),
        ``z = nnz(A)``, ``k`` right-hand-side columns, component ``j`` costing ``W_j``,
        ``Q_j``, ``D_j``, ``L_j`` per apply and ``W_s,j``, ``Q_s,j`` to set up.

        Setup:
            ``r`` component setups in sequence plus one copy of ``A`` into the composite
            handle (``compile_native_composite``) on the native contract: ``W = sum_j W_s,j``,
            ``Q = sum_j Q_s,j + z (V + w) + n w``, ``D = sum_j D_s,j + O(z)``, ``L = sum_j L_s,j``
            and ``S = sum_j S_s,j``.

            Complexity: sum of the components' setups plus O(z) time and memory.

            Roofline: that of the components; the copy is integer-bound (W = 0).

            Work-depth: components set up one after another; the copy is sequential.
        Apply, per call with ``k`` columns:
            ``multiplicative_sweep``'s over the ``s`` visits with the components' applies,
            ``W = s (2 z + 2 n) k + sum W_j`` over the visits, ``Q = s z (V + w) + sum Q_j``,
            ``D = sum [D_j + ceil(log2 m) + 3]``, ``L = sum (3 + L_j)`` and ``S = 0`` on the torch
            path.

            Breakdown: the compiled composite applies its first visit's component to ``r``
            directly, skipping the product ``A * 0``, so it runs ``s - 1`` products, not ``s``:
            ``W = (s - 1) (2 z + 2 n) k + sum W_j``, ``Q = (s - 1) z (V + w) + sum Q_j``,
            ``D = sum D_j + (s - 1) (ceil(log2 m) + 3)`` and ``L = 1`` (one extension call
            instead of the torch path's launches).

            Complexity: O(s z k + sum of the components' applies) time, O(n k) workspace.

            Roofline: about 0.15 flops per byte besides the components (memory-bound SpMVs).

            Work-depth: the visits chain, so the depth is ``s`` visits' sum; the SpMV
            inside is parallel.

    Args:
        components (tuple[ExposesCycleForm, ...]): ``B_0, ..., B_{r-1}``, at least one, none
            nonlinear (``requires_flexible_cg``), each applied linearly to a residual. A
            component that compiles natively must compile to a single-hierarchy cycle (an
            ``AMGPreconditioner``); a ``BootCMatchPreconditioner`` or another composite is
            ``Refused`` by the whole-composite compiler.
        order (CompositeOrder): Order in which ``apply`` visits the components.

    Raises:
        ValueError: If ``components`` is empty or a component requires flexible CG.
    """

    def __init__(self, components: tuple[ExposesCycleForm, ...], order: CompositeOrder) -> None:
        """Own a copy of the components and hold the order; ``setup`` binds a matrix.

        Args:
            components (tuple[ExposesCycleForm, ...]): ``B_0, ..., B_{r-1}``, not yet set up.
            order (CompositeOrder): Composite order.

        Raises:
            ValueError: If ``components`` is empty or a component requires flexible CG.
        """
        nn.Module.__init__(self)
        if not components:
            raise ValueError("a composite needs at least one component.")
        for component in components:
            if component.requires_flexible_cg:
                raise ValueError(
                    f"{type(component).__name__} requires flexible CG: a fixed multiplicative "
                    "composite holds only linear components."
                )
        self._components: tuple[ExposesCycleForm, ...] = copy.deepcopy(components)
        self._component_modules = nn.ModuleList(
            c for c in self._components if isinstance(c, nn.Module)
        )
        self._order = order
        self.placement = (
            Placement.SEQUENTIAL_SWEEP
            if any(
                getattr(component, "placement", Placement.SPMV_BOUND) is Placement.SEQUENTIAL_SWEEP
                for component in self._components
            )
            else Placement.SPMV_BOUND
        )
        self._form: DecidedForm | None = None
        self._matrix: torch.Tensor | None
        self.register_buffer("_matrix", None)

    @property
    def is_ready(self) -> bool:
        """Whether ``setup`` has bound a matrix and decided the form.

        Returns:
            bool: ``True`` once ``setup`` succeeded.
        """
        return self._matrix is not None

    def setup(
        self,
        matrix: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> Self:
        """Set every component up on ``matrix`` and decide the composite's form over them.

        The bound state is cleared first and assigned after every component is set up and
        the form decided, so a failure leaves the composite not ready rather than holding
        the old matrix over components that were already set up on the new one.

        Args:
            matrix (torch.Tensor): System matrix ``A``, dense or sparse CSR, ``(n, n)``.
            context (PreconditionerContext | None): Ignored (the composite is stateless
                w.r.t. solver iteration).

        Returns:
            Self: This composite, ready for ``apply``.
        """
        self._matrix = None
        self._form = None
        for component in self._components:
            component.setup(matrix)
        self._form = self._decide_form(matrix)
        self._matrix = matrix
        return self

    def _decide_form(self, matrix: torch.Tensor) -> DecidedForm:
        """The composite's form over ``matrix`` from its components' current forms."""
        return composite_form(
            [component.cycle_form() for component in self._components],
            self._order,
            lambda cycles, order: compile_composite(matrix, cycles, order),
        )

    def _apply(self, fn: Callable, recurse: bool = True) -> Self:
        """Decide the form again over the components after a real device/dtype move.

        ``nn.Module.to()`` moves the matrix buffer and each component submodule (which
        moves its own hierarchy); the compiled composite handle copies the old matrix, so
        the form is decided again over the moved components, once, here.

        Args:
            fn (Callable): Conversion applied to each parameter/buffer.
            recurse (bool): Whether to recurse into submodules.

        Returns:
            Self: This module.
        """
        before = None if self._matrix is None else (self._matrix.device, self._matrix.dtype)
        result = super()._apply(fn, recurse=recurse)
        matrix = self._matrix
        if matrix is not None and (matrix.device, matrix.dtype) != before:
            self._form = self._decide_form(matrix)
        return result

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore a pickled composite and decide its form again over the loaded components.

        A pickle carries no compiled copy (``Compiled.__reduce__``), and each loaded
        component has decided its own form again; the composite then compiles over them.

        Args:
            state (dict[str, object]): The pickled ``__dict__``.
        """
        super().__setstate__(state)
        matrix = self._matrix
        self._form = None if matrix is None else self._decide_form(matrix)

    @property
    def requires_flexible_cg(self) -> bool:
        """Whether Flexible CG is required.

        Returns:
            bool: ``False``: construction refused every nonlinear component.
        """
        return False

    def cycle_form(self) -> DecidedForm:
        """How ``apply`` runs, for a solver loop to apply the compiled composite directly.

        Returns:
            DecidedForm: ``Compiled(NativeCycle)`` over the composite handle, ``TorchCycle``
                or ``Refused``.

        Raises:
            PreconditionerNotReadyError: If ``setup()`` has not been called.
        """
        return self._require_bound("cycle_form")[1]

    def native_pcg_preconditioner(self) -> native.PcgExport:
        """The native PCG loop's form of the composite, or why it has none.

        Returns:
            native.PcgExport: The compiled composite's export, else the refusal.

        Raises:
            PreconditionerNotReadyError: If ``setup()`` has not been called.
        """
        return cycle_export(self.cycle_form())

    def apply(
        self,
        residual: torch.Tensor,
        context: PreconditionerContext | None = None,
    ) -> torch.Tensor:
        """Apply the compiled composite, else sweep the components in torch.

        Args:
            residual (torch.Tensor): Current residual vector ``r_k``, shape ``(n,)`` or ``(n, k)``.
            context (PreconditionerContext | None): Ignored.

        Returns:
            torch.Tensor: The accumulated correction, same shape as ``residual``.

        Raises:
            NativeLoopUnavailable: ``NO_EXPORT`` when the composite is ``Refused`` and
                ``residual`` is float64 on the CPU.
        """
        matrix, form = self._require_bound("apply")
        compiled = compiled_for(form, residual)
        if compiled is not None:
            return compiled(residual)
        return multiplicative_sweep(
            matrix,
            [component.apply for component in self._components],
            self._order,
            residual,
        )

    def _require_bound(self, caller: str) -> tuple[torch.Tensor, DecidedForm]:
        """The bound matrix and form, or the not-ready error naming ``caller``."""
        if self._matrix is None or self._form is None:
            raise PreconditionerNotReadyError(
                f"{type(self).__name__}.setup() must be called before {caller}()."
            )
        return self._matrix, self._form
