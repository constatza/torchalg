"""Sparse-CSR AMG building blocks: smoothers, coarsening, aggregation, transfer.

Importing this package registers ``compile_native_cycle`` as the CPU whole-cycle compiler
(``multigrid.cycle.CYCLE_EXPORT_BY_DEVICE``) and ``compile_native_composite`` as the CPU
whole-composite compiler (``multigrid.multiplicative.COMPOSITE_EXPORT_BY_DEVICE``), so every ``VCycle`` or ``WCycle`` over a
float64 CSR hierarchy compiles into ``NativeCycle`` at ``prepare``, however it was built
(preset, ``vcycle_amg``, hand-built ``AMGPreconditioner``, custom ``CoarseningStrategy``).
Every smoother that compiler takes lives in this package, so importing one registers it.

``variants.{vcycle_amg,wcycle_amg}`` are the end-to-end preset factories
(wire everything in this package plus the shared ``torchalg.multigrid``
engine into a ready-to-``apply()`` ``AMGPreconditioner``); ``coarse_solve
.dense_coarse_solve`` is the coarsest-level direct-solve adapter they inject.
"""

from torchalg.multigrid.cycle import register_cycle_export
from torchalg.multigrid.multiplicative import register_composite_export
from torchalg.sparse.preconditioners.amg._native_cycle import (
    compile_native_composite,
    compile_native_cycle,
)

register_cycle_export("cpu", compile_native_cycle)
register_composite_export("cpu", compile_native_composite)

__all__ = ["compile_native_cycle"]
