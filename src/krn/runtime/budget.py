import logging
import threading
from collections.abc import Hashable, Iterator, ValuesView

from ..constants import SPECIALIZATIONS

STRIPES = 64

log = logging.getLogger(__name__)


class BoundedMap[K: Hashable, V]:
    """A map of at most `limit` entries, `SPECIALIZATIONS` by default, that drops its oldest entry when a new key
    arrives."""

    def __contains__(self, key: K) -> bool:
        return key in self._items

    def __getitem__(self, key: K) -> V:
        return self._items[key]

    def __init__(self, limit: int = SPECIALIZATIONS) -> None:
        self._items: dict[K, V] = {}
        self._limit = limit
        self._lock = threading.Lock()

    def __iter__(self) -> Iterator[K]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __setitem__(self, key: K, value: V) -> None:
        """Store `value` under `key`, replacing an entry the key already has, and evict as `setdefault` does."""
        with self._lock:
            self._store(key, value)

    def _store(self, key: K, value: V) -> None:
        self._items[key] = value
        while len(self._items) > self._limit:
            log.info(
                "map holds %d entries: evicting its oldest, which is built again on use",
                self._limit,
            )
            del self._items[next(iter(self._items))]

    def get(self, key: K) -> V | None:
        """The value under `key`, or None."""
        return self._items.get(key)

    def setdefault(self, key: K, value: V) -> V:
        """Store `value` unless `key` is present, and return the stored value.

        The oldest entries past the limit are evicted."""
        with self._lock:
            if key in self._items:
                return self._items[key]
            self._store(key, value)
            return value

    def values(self) -> ValuesView[V]:
        return self._items.values()


class Stripes:
    """A fixed table of build locks. One key always maps to the same lock, so its builds serialize and the table
    never grows with the number of programs."""

    def __call__(self, key: Hashable) -> threading.Lock:
        return self._locks[hash(key) % STRIPES]

    def __init__(self) -> None:
        self._locks = tuple(threading.Lock() for _ in range(STRIPES))
