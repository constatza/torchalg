"""Sparse-CSR AMG building blocks: smoothers, coarsening, aggregation, transfer.

``export_cycle`` is the native ``CycleExport``: pass it as ``export=`` to a hand-built
``MultigridVCycle`` (for example POD2G) so its solve runs the native cycle and loop; the
presets already inject it.

``variants.{vcycle_amg,wcycle_amg}`` are the end-to-end preset factories
(wire everything in this package plus the shared ``torchalg.multigrid``
engine into a ready-to-``apply()`` ``AMGPreconditioner``); ``coarse_solve
.dense_coarse_solve`` is the coarsest-level direct-solve adapter they inject.
"""

from torchalg.sparse.preconditioners.amg._native_cycle import export_cycle

__all__ = ["export_cycle"]
