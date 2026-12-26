import logging
import threading
import weakref
from collections.abc import Callable, Hashable

from .._internals.dataclass import value
from ..runtime.api import Device
from ..runtime.held import hold_module

log = logging.getLogger(__name__)
_ledgers: weakref.WeakKeyDictionary[Device, dict[Hashable, Entry]] = weakref.WeakKeyDictionary()
_lock = threading.Lock()


@value
class Entry:
    """One table a device keeps, as the ledger sees it: its name, its bytes, and how a device lets go of its copy."""

    name: str
    nbytes: int
    drop: Callable[[Device], None]


def _drop_tables() -> None:
    """Let go of the tables every device keeps."""
    with _lock:
        for device, ledger in _ledgers.items():
            for entry in ledger.values():
                entry.drop(device)
            ledger.clear()


def ledgers() -> dict[Device, tuple[Entry, ...]]:
    """The tables each device keeps, least recently used first."""
    with _lock:
        return {device: tuple(ledger.values()) for device, ledger in _ledgers.items()}


def record(device: Device, table: Hashable, entry: Entry, budget: int | None) -> None:
    """Note that `device` now keeps `table`, and let go of what passes `budget`."""
    with _lock:
        ledger = _ledgers.setdefault(device, {})
        ledger.pop(table, None)
        ledger[table] = entry
        while budget is not None and len(ledger) > 1 and sum(kept.nbytes for kept in ledger.values()) > budget:
            oldest = ledger.pop(next(iter(ledger)))
            log.info("device tables pass %d bytes: letting go of %s, which is built again on use", budget, oldest.name)
            oldest.drop(device)


def touch(device: Device, table: Hashable) -> None:
    """Note that `device` just used `table`, so it is let go of last."""
    with _lock:
        ledger = _ledgers.get(device, {})
        if (entry := ledger.pop(table, None)) is not None:
            ledger[table] = entry


hold_module(_drop_tables)
