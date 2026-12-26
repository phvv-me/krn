"""Device memory krn keeps for later calls, which `krn.cache.clear` gives back."""

import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable

from .budget import BoundedMap

_HELD: weakref.WeakSet[Held] = weakref.WeakSet()
_CLEARS: list[Callable[[], None]] = []


class Held(ABC):
    """Device memory krn keeps for later calls: a library's workspace, a held launch, a compiled graph.

    `krn.cache.clear` clears every one (`clear_held`), so a device holds the memory of live tensors alone after it.
    Memory kept by anything else survives it, which the retention gate reads as a leak. A subclass registers each
    instance with `hold`."""

    @abstractmethod
    def clear(self) -> None:
        """Give back the device memory this keeps; a later call makes what it needs again."""

    def hold(self) -> None:
        """Register this for `clear_held`, which reaches it while it lives."""
        _HELD.add(self)


class HeldMap[K: Hashable, V](BoundedMap[K, V], Held):
    """A `BoundedMap` whose entries hold device memory, emptied by `krn.cache.clear`."""

    def __init__(self) -> None:
        super().__init__()
        self.hold()

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


class WeighedMap[K: Hashable, V](HeldMap[K, V]):
    """A `HeldMap` that also drops its oldest entries while the bytes `weight` gives its entries come to more than
    `budget`, keeping the newest one whatever its weight."""

    def __init__(self, budget: int, weight: Callable[[V], int]) -> None:
        super().__init__()
        self._budget, self._weight = budget, weight

    def _store(self, key: K, value: V) -> None:
        super()._store(key, value)
        while len(self._items) > 1 and sum(map(self._weight, self._items.values())) > self._budget:
            del self._items[next(iter(self._items))]


def hold_module(clear: Callable[[], None]) -> None:
    """Register the `clear` of memory a module keeps outside any one object, which `clear_held` calls."""
    _CLEARS.append(clear)


def clear_held() -> None:
    """Clear every `Held` that lives and every module's memory, which gives back the device memory each keeps."""
    for held in tuple(_HELD):
        held.clear()
    for clear in _CLEARS:
        clear()
