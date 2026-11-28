import threading
from collections import defaultdict
from collections.abc import Callable

IDLE_LIMIT = 64


class SharedBufferPool[B]:
    """Buffers by byte length: `lease` hands out an idle one of that length or allocates one, and `give` takes one
    back. Each buffer is with one owner at a time, so no owner reads a buffer another wrote. At most `idle` are kept
    per size and at most `budget` bytes in all; a buffer past either is released to the allocator."""

    def __init__(self, allocate: Callable[[int], B], *, idle: int = IDLE_LIMIT, budget: int | None = None) -> None:
        self._allocate, self._idle_limit, self._budget = allocate, idle, budget
        self._idle: defaultdict[int, list[B]] = defaultdict(list)
        self._held = 0
        self._lock = threading.Lock()

    def clear(self) -> None:
        """Release every idle buffer to the allocator, as an allocation that found no free memory asks."""
        with self._lock:
            self._idle.clear()
            self._held = 0

    def give(self, nbytes: int, buffer: B) -> None:
        """Take back a buffer leased for `nbytes`, kept under that size.

        An allocator may round a buffer's own length up, so the length asked for is the key."""
        with self._lock:
            idle = self._idle[nbytes]
            if len(idle) < self._idle_limit and (self._budget is None or self._held + nbytes <= self._budget):
                idle.append(buffer)
                self._held += nbytes

    def lease(self, nbytes: int) -> B:
        with self._lock:
            idle = self._idle[nbytes]
            if idle:
                self._held -= nbytes
                return idle.pop()
        return self._allocate(nbytes)
