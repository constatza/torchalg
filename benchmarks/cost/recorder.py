"""ATen cost recorder: every op reaching the dispatcher is mapped to W, Q, L and S totals.

- ``flops`` (W): floating-point work. Products count ``2 * m * k * n`` (sparse: ``2 * nnz``
  per right-hand side), elementwise ops one per output element, reductions one per input
  element (norms, variances two), factorizations their textbook leading term.
- ``bytes`` (Q): compulsory traffic of an ideal single-pass kernel, every distinct input
  operand read once plus every output written once, at the tensors' real value and index
  widths. Creation ops only write; gathers read the source only where they index it;
  in-place indexed updates touch only the addressed elements of ``self``.
- ``launches`` (L): dispatched ops that do work. Views, aliasing results, uninitialized
  allocations, metadata queries and sparse constructors over existing buffers move nothing
  and are free.
- ``syncs`` (S): host synchronisations on an accelerator. Explicit scalar reads (the ops
  in :data:`HOST_SYNC_OPS`) count, and so does every op whose output shape depends on
  tensor values (:data:`DATA_DEPENDENT_SHAPE_OPS`, boolean-mask indexing,
  ``repeat_interleave`` without ``output_size``): the host must read the size back before
  it can allocate the result. The convention is the accelerator's even though the recorder
  runs anywhere; on CPU these ops do not wait. Device-to-host copies (``.cpu()``,
  ``.tolist()``) of a CPU tensor dispatch nothing and are invisible here.

The counts depend only on the ops a call dispatches and the shapes it sees, so two runs of
the same code on the same input agree exactly; a change is a change in the work done.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, fields

import torch
from torch._ops import OpOverload
from torch.utils._python_dispatch import TorchDispatchMode

HOST_SYNC_OPS = frozenset(
    {"aten.item.default", "aten.is_nonzero.default", "aten._local_scalar_dense.default"}
)
"""Dispatch names of the ops that block on a device value (``.item()``, ``bool(tensor)``).

Under ``torch.inference_mode`` those calls dispatch as ``item`` and ``is_nonzero``; outside
it both decompose to ``_local_scalar_dense`` before reaching the mode, so all three are
needed. ``.tolist()`` dispatches no op in either mode and is not counted. The test-suite
``DispatchCounter`` counts exactly these; the recorder's ``syncs`` adds the data-dependent
shapes below.
"""

DATA_DEPENDENT_SHAPE_OPS = frozenset(
    {
        "aten.nonzero.default",
        "aten.nonzero_numpy.default",
        "aten.argwhere.default",
        "aten.where.default",
        "aten.masked_select.default",
        "aten._unique.default",
        "aten._unique2.default",
        "aten.unique_dim.default",
        "aten.unique_consecutive.default",
        "aten.unique_dim_consecutive.default",
        "aten.bincount.default",
    }
)
"""Dispatch names of the ops whose output size is a function of tensor values.

``torch.where(cond)``, ``argwhere`` and ``nonzero(as_tuple=True)`` reach the mode as
``nonzero`` outside ``torch.inference_mode`` and undecomposed inside it, so all spellings
are listed; ``aten.where.default`` is only the one-argument form. ``bincount`` sizes its
output by the largest value. ``nonzero_static`` takes its size as an argument and is absent.
"""

_SIZED_BY_REPEATS = frozenset(
    {"aten.repeat_interleave.Tensor", "aten.repeat_interleave.self_Tensor"}
)
"""``repeat_interleave`` with tensor repeats: data-sized unless ``output_size`` is passed."""

_MASK_INDEXED = frozenset(
    {"index", "index_put", "index_put_", "_index_put_impl", "_index_put_impl_"}
)
"""Advanced indexing: a boolean (or byte) index tensor is a mask converted by ``nonzero``."""

_MASK_DTYPES = frozenset({torch.bool, torch.uint8})

_COMPRESSED_ROW = frozenset({torch.sparse_csr, torch.sparse_bsr})
_COMPRESSED_COLUMN = frozenset({torch.sparse_csc, torch.sparse_bsc})

_FREE_OPS = frozenset(
    {
        "empty",
        "empty_like",
        "empty_strided",
        "new_empty",
        "new_empty_strided",
        "sparse_compressed_tensor",
        "_sparse_compressed_tensor_unsafe",
        "sparse_csr_tensor",
        "_sparse_csr_tensor_unsafe",
        "sparse_coo_tensor",
        "_sparse_coo_tensor_unsafe",
        "_sparse_coo_tensor_with_dims_and_tensors",
        "_nnz",
        "is_coalesced",
        "sparse_dim",
        "dense_dim",
        "is_same_size",
        "_has_compatible_shallow_copy_type",
    }
)
"""Allocations without a fill, metadata queries and sparse wrappers of existing buffers."""

_CREATION_OPS = frozenset(
    {
        "zeros",
        "ones",
        "full",
        "arange",
        "eye",
        "rand",
        "randn",
        "randint",
        "randperm",
        "zeros_like",
        "ones_like",
        "full_like",
        "rand_like",
        "randn_like",
        "new_zeros",
        "new_ones",
        "new_full",
        "scalar_tensor",
    }
)
"""Ops that write their output without reading any input tensor."""

_OVERWRITE_OPS = frozenset({"copy_", "fill_", "zero_", "normal_", "uniform_", "bernoulli_"})
"""In-place ops that overwrite ``self`` without reading it."""

_GATHER_OPS = frozenset({"index", "index_select", "gather", "take"})
"""Ops that read their source (the first argument) only at the gathered positions."""

_ACCUMULATING_UPDATES = frozenset(
    {"index_add_", "scatter_add_", "scatter_reduce_", "index_reduce_"}
)
_INDEXED_UPDATES = _ACCUMULATING_UPDATES | {"index_put_", "index_copy_", "index_fill_", "scatter_"}
"""In-place updates that touch only the addressed elements of ``self``."""

_MATMUL_OPS = frozenset(
    {
        "mm",
        "mv",
        "matmul",
        "bmm",
        "addmm",
        "addmv",
        "_sparse_mm",
        "_sparse_addmm",
        "_sparse_csr_mm",
        "_spmm",
        "_sparse_sparse_matmul",
    }
)
_BIAS_FIRST_MATMULS = frozenset({"addmm", "addmv", "_sparse_addmm"})
"""Products whose first operand is the added term, not a factor."""

_DOT_OPS = frozenset({"dot", "vdot", "inner", "linalg_vecdot"})

_ELEMENTWISE_FLOPS = {
    **dict.fromkeys(
        (
            "add",
            "sub",
            "rsub",
            "mul",
            "div",
            "true_divide",
            "pow",
            "neg",
            "abs",
            "sqrt",
            "rsqrt",
            "reciprocal",
            "exp",
            "log",
            "square",
            "sign",
            "maximum",
            "minimum",
            "clamp",
            "clamp_min",
            "clamp_max",
            "sin",
            "cos",
            "tanh",
        ),
        1,
    ),
    **dict.fromkeys(("addcmul", "addcdiv", "lerp"), 2),
}
"""Flops per output element; in-place variants (trailing ``_``) share the entry."""

_REDUCTION_FLOPS = {
    **dict.fromkeys(("sum", "mean", "prod", "max", "min", "amax", "amin", "cumsum", "cumprod"), 1),
    **dict.fromkeys(("linalg_vector_norm", "linalg_norm", "norm", "var", "std"), 2),
}
"""Flops per element of the reduced input."""

_SCATTER_ADD_OPS = frozenset(
    {"index_add", "scatter_add", "scatter_reduce", "index_add_", "scatter_add_"}
    | _ACCUMULATING_UPDATES
)
"""Indexed accumulations: one flop per source element (the last tensor argument)."""

_TRIANGULAR_SOLVES = {"linalg_solve_triangular": (0, 1), "triangular_solve": (1, 0)}
"""Argument positions of the (triangle, right-hand side) operands."""


def _square(matrix: torch.Tensor) -> int:
    return matrix.shape[-1]


def _columns(rhs: torch.Tensor) -> int:
    return 1 if rhs.dim() == 1 else rhs.shape[-1]


def _svd_flops(matrix: torch.Tensor) -> int:
    rows, cols = matrix.shape[-2:]
    return 22 * max(rows, cols) * min(rows, cols) ** 2


_FACTORIZATION_FLOPS: dict[str, Callable[[list[torch.Tensor]], int]] = {
    **dict.fromkeys(
        ("linalg_lu_factor_ex", "linalg_lu_factor", "linalg_lu"),
        lambda t: 2 * _square(t[0]) ** 3 // 3,
    ),
    **dict.fromkeys(("linalg_cholesky_ex", "linalg_cholesky"), lambda t: _square(t[0]) ** 3 // 3),
    **dict.fromkeys(
        ("_linalg_solve_ex", "linalg_solve_ex", "linalg_solve"),
        lambda t: 2 * _square(t[0]) ** 3 // 3 + 2 * _square(t[0]) ** 2 * _columns(t[1]),
    ),
    "linalg_lu_solve": lambda t: 2 * _square(t[0]) ** 2 * _columns(t[-1]),
    "cholesky_solve": lambda t: 2 * _square(t[1]) ** 2 * _columns(t[0]),
    **dict.fromkeys(("_linalg_svd", "linalg_svd"), lambda t: _svd_flops(t[0])),
    **dict.fromkeys(("_linalg_eigh", "linalg_eigh"), lambda t: 9 * _square(t[0]) ** 3),
    **dict.fromkeys(
        ("linalg_eig", "linalg_eigvals", "_linalg_eigvals"), lambda t: 25 * _square(t[0]) ** 3
    ),
    **dict.fromkeys(
        ("linalg_qr", "_linalg_qr"),
        lambda t: 2 * t[0].shape[-2] * _square(t[0]) ** 2 - 2 * _square(t[0]) ** 3 // 3,
    ),
    "linalg_lstsq": lambda t: 2 * t[0].shape[-2] * _square(t[0]) ** 2,
    **dict.fromkeys(("linalg_inv_ex", "linalg_inv"), lambda t: 2 * _square(t[0]) ** 3),
}
"""Leading-term flops of dense factorizations and solves, from their tensor arguments."""


@dataclass(frozen=True, slots=True)
class OpCounts:
    """W flops, Q bytes, L launches and S host syncs of one call (or a difference of two)."""

    flops: int
    bytes: int
    launches: int
    syncs: int

    def __add__(self, other: OpCounts) -> OpCounts:
        """Field-wise sum."""
        return OpCounts(*(a + b for a, b in zip(self.values(), other.values(), strict=True)))

    def __sub__(self, other: OpCounts) -> OpCounts:
        """Field-wise difference (negative where ``other`` is larger)."""
        return OpCounts(*(a - b for a, b in zip(self.values(), other.values(), strict=True)))

    def values(self) -> tuple[int, int, int, int]:
        return (self.flops, self.bytes, self.launches, self.syncs)

    @classmethod
    def from_json(cls, raw: Mapping[str, object]) -> OpCounts:
        """Parse the ``counts`` object of a stored measurement."""
        values: list[int] = []
        for spec in fields(cls):
            value = raw[spec.name]
            if not isinstance(value, int):
                raise TypeError(f"count {spec.name!r} must be an integer, got {value!r}")
            values.append(value)
        return cls(*values)


NO_COUNTS = OpCounts(flops=0, bytes=0, launches=0, syncs=0)


def _tensors(value: object) -> Iterator[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _tensors(item)


def _dense_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _bytes(tensor: torch.Tensor) -> int:
    """Bytes of the tensor's logical content: values plus index arrays for sparse layouts."""
    if tensor.layout in _COMPRESSED_ROW:
        indices = (tensor.crow_indices(), tensor.col_indices())
    elif tensor.layout in _COMPRESSED_COLUMN:
        indices = (tensor.ccol_indices(), tensor.row_indices())
    elif tensor.layout == torch.sparse_coo:
        return _dense_bytes(tensor._values()) + _dense_bytes(tensor._indices())
    else:
        return _dense_bytes(tensor)
    return _dense_bytes(tensor.values()) + sum(_dense_bytes(index) for index in indices)


def _is_sparse(tensor: torch.Tensor) -> bool:
    return tensor.layout != torch.strided


def _elements(tensor: torch.Tensor) -> int:
    return tensor._nnz() if _is_sparse(tensor) else tensor.numel()


def _batch(tensor: torch.Tensor) -> int:
    return math.prod(tensor.shape[:-2])


def _spgemm_flops(left: torch.Tensor, right: torch.Tensor) -> int:
    """``2 * sum over stored a_ik of nnz(row k of B)``: one multiply-add per product term."""
    left, right = (t if t.layout == torch.sparse_csr else t.to_sparse_csr() for t in (left, right))
    row_counts = torch.diff(right.crow_indices())
    return 2 * int(row_counts[left.col_indices().long()].sum())


def _matmul_flops(left: torch.Tensor, right: torch.Tensor) -> int:
    if _is_sparse(left) and _is_sparse(right):
        return _spgemm_flops(left, right)
    if _is_sparse(left):
        return 2 * left._nnz() * _columns(right)
    if _is_sparse(right):
        return 2 * right._nnz() * (1 if left.dim() == 1 else left.shape[-2])
    rows = 1 if left.dim() == 1 else left.shape[-2]
    cols = 1 if right.dim() == 1 else right.shape[-1]
    return 2 * max(_batch(left), _batch(right)) * rows * left.shape[-1] * cols


def _flops(name: str, inputs: list[torch.Tensor], outputs: list[torch.Tensor]) -> int:
    if name in _MATMUL_OPS:
        left, right = inputs[1:3] if name in _BIAS_FIRST_MATMULS else inputs[:2]
        return _matmul_flops(left, right)
    if name in _DOT_OPS:
        return 2 * inputs[0].numel()
    if name in _TRIANGULAR_SOLVES:
        triangle, rhs = (inputs[i] for i in _TRIANGULAR_SOLVES[name])
        if _is_sparse(triangle):
            return 2 * triangle._nnz() * _columns(rhs)
        return _square(triangle) ** 2 * _columns(rhs)
    if name in _FACTORIZATION_FLOPS:
        return _FACTORIZATION_FLOPS[name](inputs)
    if name in _SCATTER_ADD_OPS:
        return inputs[-1].numel()
    per_element = _ELEMENTWISE_FLOPS.get(name.removesuffix("_"))
    if per_element is not None:
        return per_element * max((_elements(t) for t in outputs), default=0)
    per_input = _REDUCTION_FLOPS.get(name)
    if per_input is not None:
        return per_input * _elements(inputs[0])
    return 0


def _read(tensors: list[torch.Tensor]) -> int:
    """Bytes of the distinct tensors among ``tensors``: an operand passed twice is read once."""
    return sum(_bytes(t) for t in {id(t): t for t in tensors}.values())


def _traffic(name: str, inputs: list[torch.Tensor], outputs: list[torch.Tensor]) -> int:
    written = sum(_bytes(t) for t in outputs)
    if name in _CREATION_OPS:
        return written
    if name in _OVERWRITE_OPS:
        return _read(inputs[1:]) + written
    if name in _GATHER_OPS:
        # Indices are read whole; the source only at the gathered positions (~ output size).
        return _read(inputs[1:]) + 2 * written
    if name in _INDEXED_UPDATES:
        touched = inputs[-1].numel() * inputs[0].element_size()
        passes = 2 if name in _ACCUMULATING_UPDATES else 1
        return _read(inputs[1:]) + passes * touched
    return _read(inputs) + written


def _aliases_input(inputs: list[torch.Tensor], outputs: list[torch.Tensor]) -> bool:
    """True when every output is a strided view of an input's storage (``reshape``, ``to``)."""
    storages = {t.untyped_storage().data_ptr() for t in inputs if not _is_sparse(t) and t.numel()}
    return bool(outputs) and all(
        not _is_sparse(t) and t.numel() and t.untyped_storage().data_ptr() in storages
        for t in outputs
    )


def _waits_on_device(
    func: OpOverload, args: tuple[object, ...], kwargs: Mapping[str, object]
) -> bool:
    """True when the host must read a device value: a scalar read or a data-sized output."""
    op = str(func)
    if op in HOST_SYNC_OPS or op in DATA_DEPENDENT_SHAPE_OPS:
        return True
    if op in _SIZED_BY_REPEATS:
        return kwargs.get("output_size") is None
    if func.overloadpacket.__name__ in _MASK_INDEXED and len(args) > 1:
        return any(index.dtype in _MASK_DTYPES for index in _tensors(args[1]))
    return False


def op_counts(
    func: OpOverload, args: tuple[object, ...], kwargs: Mapping[str, object], out: object
) -> OpCounts:
    """Counts of one dispatched op given its arguments and its result."""
    name = func.overloadpacket.__name__
    inputs = [t for a in (*args, *kwargs.values()) for t in _tensors(a)]
    outputs = list(_tensors(out))
    sync = _waits_on_device(func, args, kwargs)
    if not sync and (
        func.is_view
        or name in _FREE_OPS
        or (not func._schema.is_mutable and _aliases_input(inputs, outputs))
    ):
        return NO_COUNTS
    return OpCounts(
        flops=_flops(name, inputs, outputs),
        bytes=_traffic(name, inputs, outputs),
        launches=1,
        syncs=int(sync),
    )


class CostRecorder(TorchDispatchMode):
    """Accumulates :func:`op_counts` of every op dispatched while the mode is active."""

    def __init__(self) -> None:
        """Start from zero counts."""
        super().__init__()
        self.totals = NO_COUNTS

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        """Run the op, then add its counts (the mode is inactive here, so nothing recurses)."""
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        self.totals += op_counts(func, args, kwargs, out)
        return out


def count_ops(fn: Callable[[], object]) -> OpCounts:
    """Run ``fn`` once under a :class:`CostRecorder` and return its totals."""
    with CostRecorder() as recorder:
        fn()
    return recorder.totals
