import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable

from .constants import KEEP_LIMIT, SPARE_BYTES, SPARE_PAGE, SPARES


def spares(nbytes: int) -> int:
    """Keep at least SPARES buffers per size and charge small buffers at least one page."""
    return max(SPARES, SPARE_BYTES // max(nbytes, SPARE_PAGE))


class SharedBufferPool[B]:
    """Recycle idle buffers by exact byte length, evicting the least recently returned size first.

    A buffer given back waits in a queue until a holder of the lock files it, so `give` never waits on the lock: a
    finalizer that a collection runs while its own thread holds the lock would otherwise wait forever. The last buffer
    in the queue goes to a lease of its size with no lock at all, which a loop of small calls repeats."""

    def __init__(self, allocate: Callable[[int], B], *, budget: int | None = None) -> None:
        self._allocate, self._budget = allocate, budget
        self._idle: OrderedDict[int, list[B]] = OrderedDict()
        self._held = 0
        self._lock = threading.Lock()
        self._returned: deque[tuple[int, B]] = deque()

    def _drop(self, buffers: Iterable[B]) -> None:
        """Let go of `buffers`, which a pool whose queued work only names them hands to that work instead."""

    def _file(self) -> None:
        """Keep every buffer given back so far, including those a collection gives back while this runs."""
        while self._returned:
            self._keep(*self._returned.popleft())

    def _keep(self, nbytes: int, buffer: B) -> None:
        """Keep one buffer given back, unless it passes the budget or its size has enough idle buffers."""
        budget = self._budget
        if budget is not None and nbytes > budget:
            self._drop((buffer,))
            return
        idle = self._idle.setdefault(nbytes, [])
        self._idle.move_to_end(nbytes)
        if len(idle) >= self._limit(nbytes):
            self._drop((buffer,))
            return
        while budget is not None and self._held + nbytes > budget:
            size, old = self._idle.popitem(last=False)
            self._held -= size * len(old)
            self._drop(old)
        idle.append(buffer)
        self._held += nbytes

    def _limit(self, nbytes: int) -> int:
        """The most idle buffers of `nbytes` to keep."""
        limit = spares(nbytes)
        if (budget := self._budget) is None:
            return limit
        return min(max(KEEP_LIMIT, limit), max(1, budget // (2 * max(nbytes, SPARE_PAGE))))

    def clear(self) -> None:
        """Release all idle buffers."""
        with self._lock:
            self._drop([buffer for _, buffer in self._returned])
            self._returned.clear()
            for idle in self._idle.values():
                self._drop(idle)
            self._idle.clear()
            self._held = 0

    def give(self, nbytes: int, buffer: B) -> None:
        """Take a buffer back for a later lease of its size.

        It is filed now if no one holds the lock, except a small one while few wait, which the next lease may take."""
        (returned := self._returned).append((nbytes, buffer))
        if (nbytes > SPARE_PAGE or len(returned) > SPARES) and self._lock.acquire(blocking=False):
            try:
                self._file()
            finally:
                self._lock.release()

    def lease(self, nbytes: int) -> B:
        """Reuse a returned buffer or allocate one outside the pool lock."""
        if returned := self._returned:
            try:
                last = returned.pop()
            except IndexError:
                pass
            else:
                if last[0] == nbytes:
                    return last[1]
                returned.append(last)
        with self._lock:
            self._file()
            if idle := self._idle.get(nbytes):
                self._held -= nbytes
                return idle.pop()
        return self._allocate(nbytes)
