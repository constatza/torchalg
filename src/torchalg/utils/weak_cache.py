"""Memoization keyed on an object's lifetime, not on a size bound.

Every memo registers itself in a module-level ``WeakSet``, so ``fresh_memos()`` can
clear all live memos at once without keeping a per-setup memo (bootstrap builds one
per ``setup()``) alive past its setup.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from typing import Any
from weakref import WeakSet, finalize

import torch

_LIVE_MEMOS: WeakSet[WeakMemo[Any]] = WeakSet()


class WeakMemo[R]:
    """``function(subject, *key)`` memoized per ``subject`` object and ``key``.

    Entries are keyed on ``id(subject)`` and dropped by a finalizer when ``subject``
    is garbage collected, so the cache never keeps a subject alive. An
    ``lru_cache`` would hold strong references to every matrix it has seen until
    1024 later entries evict them. Identity keys avoid ``==`` on subjects, which
    for a ``torch.Tensor`` is elementwise and not usable for lookup.
    """

    def __init__(self, function: Callable[..., R]) -> None:
        """Wrap ``function`` and register the memo for ``fresh_memos()``.

        Args:
            function: Called as ``function(subject, *key)``; ``key`` parts must be hashable.
        """
        functools.update_wrapper(self, function)
        self._function = function
        self._entries: dict[int, dict[tuple[Hashable, ...], R]] = {}
        self._finalizers: dict[int, finalize] = {}
        _LIVE_MEMOS.add(self)

    def __call__(self, subject: object, *key: Hashable) -> R:
        """Return the memoized ``function(subject, *key)``, computing it on a miss.

        Args:
            subject: Object the entry lives with; must support weak references.
            *key: Remaining hashable arguments.

        Returns:
            R: The cached or freshly computed result.
        """
        subject_id = id(subject)
        per_subject = self._entries.get(subject_id)
        if per_subject is None:
            per_subject = self._entries[subject_id] = {}
            # The callback holds the dicts, not ``self``, so a live subject never pins the memo.
            self._finalizers[subject_id] = finalize(
                subject, _forget, self._entries, self._finalizers, subject_id
            )
        if key not in per_subject:
            per_subject[key] = self._function(subject, *key)
        return per_subject[key]

    def cache_clear(self) -> None:
        """Drop every entry, so each subject is recomputed on its next call."""
        for pending in self._finalizers.values():
            pending.detach()
        self._finalizers.clear()
        self._entries.clear()


def _forget(entries: dict[int, Any], finalizers: dict[int, finalize], subject_id: int) -> None:
    entries.pop(subject_id, None)
    finalizers.pop(subject_id, None)


def weak_memo[R](function: Callable[..., R]) -> WeakMemo[R]:
    """Memoize ``function(subject, *key)`` per ``subject`` object and ``key``.

    Args:
        function: Called as ``function(subject, *key)``; ``key`` parts must be hashable.

    Returns:
        WeakMemo[R]: Memoized ``function``, with ``cache_clear()``.
    """
    return WeakMemo(function)


class TensorMemo[R]:
    """A pure function of one tensor memoized per tensor object, until it is edited in place.

    ``WeakMemo`` keyed on the tensor's version counter, which every in-place write
    bumps, so a stale result is never served for a mutated matrix. Inference tensors
    carry no version counter, so they bypass the cache and are recomputed on every
    call. Entries of superseded versions stay until the tensor is collected.
    """

    def __init__(self, function: Callable[[torch.Tensor], R]) -> None:
        """Wrap ``function`` in a version-keyed ``WeakMemo``.

        Args:
            function (Callable[[torch.Tensor], R]): Pure function of the tensor's values.
        """
        functools.update_wrapper(self, function)
        self._function = function
        self._memo: WeakMemo[R] = WeakMemo(lambda tensor, _version: function(tensor))

    def __call__(self, tensor: torch.Tensor) -> R:
        """Return the memoized ``function(tensor)`` for this tensor version.

        Args:
            tensor (torch.Tensor): Argument; inference tensors bypass the cache.

        Returns:
            R: The cached or freshly computed result.
        """
        if tensor.is_inference():
            return self._function(tensor)
        return self._memo(tensor, tensor._version)

    def cache_clear(self) -> None:
        """Drop every entry, so each tensor is recomputed on its next call."""
        self._memo.cache_clear()


# Hidden identity cache by design: cycle protocols hand ``prepare``/``build_transfer`` only the
# matrix, so object identity is the sole channel to share one estimate between their two callers.
def tensor_memo[R](function: Callable[[torch.Tensor], R]) -> TensorMemo[R]:
    """Memoize a pure function of one tensor per tensor object, until it is edited in place.

    Args:
        function (Callable[[torch.Tensor], R]): Pure function of the tensor's values.

    Returns:
        TensorMemo[R]: Memoized ``function``, with ``cache_clear()``.
    """
    return TensorMemo(function)


def _clear_live_memos() -> None:
    for memo in list(_LIVE_MEMOS):
        memo.cache_clear()


@contextmanager
def fresh_memos() -> Iterator[None]:
    """Clear every live ``weak_memo``/``tensor_memo`` on entry and on exit.

    A benchmark that times a setup several times on one matrix object otherwise
    gets memo hits on every repetition after the first, so the timed setups skip
    the memoized work (the Arnoldi ``rho(D^-1 A)`` estimate, a cached aggregation
    build). Inside one block memos still share results, so the prolongator
    smoothing and the Jacobi relaxation of one level pay one estimate together.

    Yields:
        None: The block runs with every memo empty at its start.
    """
    _clear_live_memos()
    try:
        yield
    finally:
        _clear_live_memos()
