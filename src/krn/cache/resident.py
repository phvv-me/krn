"""A table kept on a device between launches: built and uploaded once, counted in bytes, and let go least recently used
first once the device holds more than its budget (`cache.device_bytes`). Any constant a kernel reads can be one: a
lookup table, a vocabulary, the Unicode case tables of `krn.data.strings`, which cutok keeps on its card the same way.
A table that a caller still holds stays alive after the cache lets it go: the budget bounds what krn retains, never what
a program uses."""

import threading
import weakref
from collections.abc import Callable
from dataclasses import fields, is_dataclass

from ..runtime.api import Device
from ..runtime.cuda_launch import LaunchTensor
from ..runtime.settings import current_settings
from .ledger import Entry, record, touch


class Resident[T]:
    """The table `build(device)` makes, kept on each device that reads it.

    `build` returns one device tensor or one struct of them. Define a `Resident` once, at module level, and ask it
    for the table where a kernel needs one: `TABLE.on(device)` builds it on the first call and hands back the kept one
    after. `krn.cache.usage()` lists what each device keeps and `krn.cache.clear()` lets it go."""

    def __init__(self, build: Callable[[Device], T]) -> None:
        self.build = build
        self.name = getattr(build, "__qualname__", repr(build))
        self._tables: weakref.WeakKeyDictionary[Device, T] = weakref.WeakKeyDictionary()
        self._lock = threading.Lock()

    def drop(self, device: Device) -> None:
        with self._lock:
            self._tables.pop(device, None)

    def on(self, device: Device) -> T:
        """The table on `device`: built on the first call, the kept one after."""
        with self._lock:
            table = self._tables.get(device)
        if table is not None:
            touch(device, self)
            return table
        table = self.build(device)
        with self._lock:
            self._tables[device] = table
        entry = Entry(name=self.name, nbytes=_nbytes(table), drop=self.drop)
        record(device, self, entry, current_settings().cache.device_bytes)
        return table


def _nbytes[V](table: V) -> int:
    """The device bytes a table spans: a tensor's storage span, or the sum over a struct's tensors."""
    if isinstance(table, LaunchTensor):
        return table.view.span_bytes
    if is_dataclass(table):
        return sum(_nbytes(getattr(table, member.name)) for member in fields(table))
    return 0
