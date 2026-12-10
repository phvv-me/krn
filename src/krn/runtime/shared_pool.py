import threading
from collections import defaultdict
from collections.abc import Callable

from .constants import SPARE_BYTES, SPARE_PAGE, SPARES


def spares(nbytes: int) -> int:
    """The idle buffers of `nbytes` a device keeps for its next tensors of that size.

    At least `SPARES`, and as many as `SPARE_BYTES` holds with each counted as at least `SPARE_PAGE`: a loop of library
    calls frees its tensors a keep window at a time, and the eight an M4 GPU kept of each window sent 98 calls in 100
    to Metal for a new buffer, 5 us each. A window releases two buffers a launch for a call that allocates two of a
    size, as a row scan's parts and output, so a cap of its `KEEP_LIMIT` launches sent one a call to the driver's pool.
    """
    return max(SPARES, SPARE_BYTES // max(nbytes, SPARE_PAGE))


class SharedBufferPool[B]:
    """Buffers by byte length: `lease` hands out an idle one of that length or allocates one, and `give` takes one back,
    keeping `spares` of a length. Each buffer is with one owner at a time, so no owner reads a buffer another wrote."""

    def __init__(self, allocate: Callable[[int], B], *, budget: int | None = None) -> None:
        self._allocate, self._budget = allocate, budget
        self._idle: defaultdict[int, list[B]] = defaultdict(list)
        self._held = 0
        self._lock = threading.Lock()

    def clear(self) -> None:
        """Release every idle buffer to the allocator, as an allocation that found no free memory asks."""
        with self._lock:
            self._idle.clear()
            self._held = 0

    def give(self, nbytes: int, buffer: B) -> None:
        """Take back a buffer leased for `nbytes`, kept under that size."""
        with self._lock:
            idle = self._idle[nbytes]
            if len(idle) < spares(nbytes) and (self._budget is None or self._held + nbytes <= self._budget):
                idle.append(buffer)
                self._held += nbytes

    def lease(self, nbytes: int) -> B:
        with self._lock:
            idle = self._idle[nbytes]
            if idle:
                self._held -= nbytes
                return idle.pop()
        return self._allocate(nbytes)
