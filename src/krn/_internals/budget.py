"""Bounded specialization caches. Reads take no lock; a write holds the map's own lock, so eviction never races an
insert. A holder keeps the value it read, so evicting an entry never invalidates a launch already in flight, and a
later call with an evicted key compiles it again rather than failing.

Exhaustion is legal reuse, never an error: a full map evicts its oldest entry and logs it, and the next use of that key
compiles the same specialization under the same settings snapshot, because the key holds every input of the build.

The key of every cached specialization is shape, type, layout and numerical policy: shape enters only through rank,
layout enters as its layout class (axis order, unit stride, alignment and divisibility classes, broadcast axes), never
as extents or addresses, so one specialization serves every view of one class, type is the dtype and struct Const
values, and numerical policy is the settings key.

The artifact directories on disk are bounded by count the same way, with eviction under a lock in `artifacts.py`.
"""

import logging
import threading
from collections.abc import Hashable, Iterator, ValuesView

log = logging.getLogger(__name__)

SPECIALIZATIONS = 128  # entries kept per map: launchers and programs per device, plans per launcher
STRIPES = 64  # build locks per table; a key shares a lock with some others, which only serializes their builds
ARTIFACTS = 512  # payloads kept on disk per artifact directory; the least recently used go first
ARTIFACT_GRACE = 60.0  # seconds a payload is protected after its last use, so a loader can open it before eviction


class BoundedMap[K: Hashable, V]:
    """A map of at most `SPECIALIZATIONS` entries that drops its oldest entry when a new key arrives."""

    def __init__(self) -> None:
        self._items: dict[K, V] = {}
        self._lock = threading.Lock()

    def __contains__(self, key: K) -> bool:
        return key in self._items

    def __getitem__(self, key: K) -> V:
        return self._items[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def values(self) -> ValuesView[V]:
        return self._items.values()

    def setdefault(self, key: K, value: V) -> V:
        """Store `value` unless `key` is present, evict the oldest entries past the limit, return the stored value."""
        with self._lock:
            if key in self._items:
                return self._items[key]
            self._store(key, value)
            return value

    def __setitem__(self, key: K, value: V) -> None:
        """Store `value` under `key`, replacing an entry the key already has, and evict as `setdefault` does."""
        with self._lock:
            self._store(key, value)

    def _store(self, key: K, value: V) -> None:
        self._items[key] = value
        while len(self._items) > SPECIALIZATIONS:
            log.info(
                "specialization map holds %d entries: evicting its oldest, which compiles again on use",
                SPECIALIZATIONS,
            )
            del self._items[next(iter(self._items))]


class Stripes:
    """A fixed table of build locks. One key always maps to the same lock, so its builds serialize and the table
    never grows with the number of programs."""

    def __init__(self) -> None:
        self._locks = tuple(threading.Lock() for _ in range(STRIPES))

    def __call__(self, key: Hashable) -> threading.Lock:
        return self._locks[hash(key) % STRIPES]
