# Solver Models

`torchalg.models` contains immutable records shared by solver
orchestration, factories, and comparison reporting.

Configuration and result objects are frozen dataclasses. Tuple storage is used
for result histories, and `SolverConfig.extra_params` is copied into a read-only
mapping at construction so callers cannot mutate configuration state through a
nested dictionary after creation.

This module is a low-level dependency. It must not import solver orchestration,
monitoring, concrete preconditioners, or strategy implementations that would
invert the dependency direction.

Execution outputs live in `result.py`; iteration-time inputs live separately
in `context.py`. Keeping the two records apart prevents result reporting from
coupling to adaptive iteration collaborators.

`execution.py` holds the `ExecutionReport` that `SolverResult.execution` carries: the
device, the `PlacementDecision` and the loop as a `NativeLoop | TorchLoop` sum type,
with the `LoopPolicy` that constrains it and the `NativeLoopUnavailable` raised when the
native loop refuses a solve that must run it. The reasons are two closed types:
`DesignatedReason` (torch is the path: off the contract, `FORCED`, `NO_NATIVE_LOOP`,
`DIRECTION_STRATEGY` for FCG and reorthogonalized PCG), the only kind `TorchLoop`
carries, and `RefusalReason` (a native component cannot take an on-contract solve),
the only kind the solvers' refusal raises; `TorchReason` is their union, carried by
`NativeLoopUnavailable` because `LoopPolicy.NATIVE` raises for either. Their values are
distinct, since `StrEnum` members compare by value. `resolve_attempt(policy, outcome)` is the one
loop-policy resolution of a native attempt (a plan or final state, or its reason): a refusal
raises `NativeLoopUnavailable`, a designated reason raises under `NATIVE` and is handed back
otherwise. `NativeDirectionSpec` and `NativeStoppingSpec` are what
`DirectionStrategy.native_loop()` and `IConvergenceCriterion.native_loop()` return when the
native loop implements them (the stopping spec carries `rtol` and `atol`). The partition is the operation tree's (`torchalg/README.md`, "Native and torch paths"): a designated reason names a node whose path is torch (the FCG loop, an operand off the contract, an explicit `LoopPolicy.TORCH`), a refusal names a native node that could not take an operand on the contract. Autograd: unsupported (raises
`AutogradUnsupported`, `utils/grad_mode.py`, at every public boundary).
`OPERAND_OFF_PREPARED` names an apply-time operand (dtype, device or shape) off what a
native-prepared component was prepared for: the component never runs torch in its place, so
the caller moves the component or the operand.
`PRECONDITIONER_OFF_CONTRACT` names a multigrid preconditioner set up off the native
contract (float32, another device) meeting an on-contract solve, apart from
`TORCH_CYCLE_KEPT` (a cycle built with `keep_torch_cycle`, an explicit torch-cycle choice) and
`NO_EXPORT` (an on-contract preconditioner with no native form). It is pure data with no
dependency on the solvers that fill it.

`DirectionHistory` (`history.py`) is the one deliberately mutable record: an
append-only accumulator, owned by a single solve, holding FCG's last `m`
`(d_j, q_j)` pairs and their curvatures `(d_j, q_j)` in preallocated
`(capacity, n)` buffers (grown geometrically up to `m` plus `m // 2` rows of
slack, window shifted to the front once per `m // 2` appends). `window()`
returns a `DirectionWindow` of contiguous views so orthogonalization is two
matrix-vector products instead of a Python loop. `CGState` itself stays frozen and carries the first-breakdown
iteration as one device-side integer tensor.
