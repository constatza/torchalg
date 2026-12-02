"""Fallback events: every place torchalg leaves its fast path, collected on request.

A native kernel that declines an operand, a registry that has no entry for a device and a
native loop that reruns in torch all keep the solve correct, and so are silent by default.
Inside :func:`record` each of them appends a :class:`FallbackEvent` to the returned log;
outside it :func:`emit` costs one ``ContextVar`` read and builds nothing.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum

import torch


class FallbackReason(StrEnum):
    """Why a kernel left its fast path."""

    NOT_FLOAT64 = "not_float64"
    AUTOGRAD = "autograd"
    NO_DEVICE_ENTRY = "no_device_entry"
    CSR_OPERAND_REFUSED = "csr_operand_refused"
    NATIVE_RERUN = "native_rerun"
    NATIVE_CYCLE_DROPPED_ON_MOVE = "native_cycle_dropped_on_move"


@dataclass(frozen=True, slots=True)
class FallbackEvent:
    """One fallback: the ``kernel`` that gave up and the ``reason``."""

    kernel: str
    reason: FallbackReason


class FallbackLog:
    """The events recorded so far in one :func:`record` block."""

    __slots__ = ("_events",)

    def __init__(self) -> None:
        """Start empty."""
        self._events: list[FallbackEvent] = []

    @property
    def events(self) -> tuple[FallbackEvent, ...]:
        """The events in emission order."""
        return tuple(self._events)


_ACTIVE: ContextVar[FallbackLog | None] = ContextVar("torchalg_fallback_log", default=None)


@contextmanager
def record() -> Iterator[FallbackLog]:
    """Collect the fallbacks emitted in this block (and its asyncio tasks or threads that copy it).

    Yields:
        FallbackLog: The log, readable during and after the block.
    """
    log = FallbackLog()
    token = _ACTIVE.set(log)
    try:
        yield log
    finally:
        _ACTIVE.reset(token)


def emit(kernel: str, reason: FallbackReason) -> None:
    """Record a fallback when a :func:`record` block is active; otherwise do nothing.

    Args:
        kernel (str): The kernel that gave up.
        reason (FallbackReason): Why.
    """
    log = _ACTIVE.get()
    if log is not None:
        log._events.append(FallbackEvent(kernel, reason))


def dispatch[K, D](
    registry: Mapping[str, K], device: torch.device, kernel: str, default: D
) -> K | D:
    """The ``registry`` entry for ``device``'s type, or ``default`` after emitting a miss.

    Args:
        registry (Mapping[str, K]): Device type to kernel.
        device (torch.device): The operand's device.
        kernel (str): The kernel's name for the event.
        default (D): What an unlisted device runs.

    Returns:
        K | D: The entry, or ``default``.
    """
    entry = registry.get(device.type)
    if entry is not None:
        return entry
    emit(kernel, FallbackReason.NO_DEVICE_ENTRY)
    return default
