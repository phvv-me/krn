"""Idle shared buffers, leased to one launch at a time and handed out again by their size.

A launch that can fail needs an error buffer of the size its kernel's records take. The device allocates each size once
and reuses it after the launch's completion settled it, so a failing launch costs no allocation.
"""

import threading
from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import Metal

IDLE_LIMIT = 8  # idle buffers kept per size; a burst past it is released to the allocator


class SharedBufferPool:
    """Shared buffers by byte length: `lease` hands out an idle one of that length or allocates one, and `give` takes
    a finished one back. Each buffer is with one launch at a time, so a launch never reads a buffer another wrote."""

    def __init__(self, allocate: Callable[[int], Metal.MTLBuffer]) -> None:
        self._allocate = allocate
        self._idle: defaultdict[int, list[Metal.MTLBuffer]] = defaultdict(list)
        self._lock = threading.Lock()

    def lease(self, nbytes: int) -> Metal.MTLBuffer:
        with self._lock:
            idle = self._idle[nbytes]
            if idle:
                return idle.pop()
        return self._allocate(nbytes)

    def give(self, buffer: Metal.MTLBuffer) -> None:
        with self._lock:
            idle = self._idle[buffer.length()]
            if len(idle) < IDLE_LIMIT:
                idle.append(buffer)
