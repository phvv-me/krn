import threading
import weakref
from collections.abc import Callable
from dataclasses import fields, is_dataclass

from ..runtime.api import Device
from ..runtime.launch_arguments import LaunchTensor
from ..runtime.settings import current_settings
from .ledger import Entry, record, touch


class Resident[T]:
    """The table `build(device)` makes, kept on each device that reads it."""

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
