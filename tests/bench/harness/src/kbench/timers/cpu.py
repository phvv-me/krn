"""The CPU's clock: a read of a large array flushes the caches, and a NumPy call returns once it has finished."""

import numpy as np

from ..protocol import Flush
from .timer import Timer

_FLUSH_BYTES = 256 * 2**20


class CPUTimer(Timer):
    """A read of a 256 MiB array flushes the caches, and a NumPy call returns once it has finished, so the host clock is
    the clock of the work."""

    flush_kind = Flush.READ

    def __init__(self) -> None:
        self._nbytes = _FLUSH_BYTES
        self._array = np.ones(_FLUSH_BYTES // np.dtype(np.uint64).itemsize, dtype=np.uint64)

    def flush(self) -> None:
        self._array.sum()

    def synchronize(self) -> None:
        """A CPU call returns when it has finished, so there is nothing to wait for."""
