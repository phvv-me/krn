import ctypes
from collections.abc import Callable
from functools import cache, partial
from typing import TYPE_CHECKING

import numpy as np

from ...errors import LaunchOrigin
from ...exceptions.program import PendingLaunch, ProgramErrors
from ...exceptions.transport import CAPACITY, HEADER_BYTES

if TYPE_CHECKING:
    from .core.stream import CoreStream


@cache
def _header(host: int) -> ctypes.c_uint64:
    """The counter and flags of a mapped buffer as one word."""
    return ctypes.c_uint64.from_address(host)


class FailureBuffer:
    """The mapped buffer one launch of a failing kernel writes its records into. `address` is the device pointer the
    kernel takes as its last parameter; `read` is called after the kernel is enqueued."""

    def __init__(self, stream: CoreStream, errors: ProgramErrors, capacity: int) -> None:
        self.stream, self.errors = stream, errors
        self.layout = errors.buffer(capacity)
        self.host, self.address = stream.lease_mapped(self.layout.nbytes)
        self.memory = np.ctypeslib.as_array((ctypes.c_uint8 * self.layout.nbytes).from_address(self.host))
        ctypes.memset(self.host, 0, HEADER_BYTES)
        ctypes.c_uint32.from_address(self.host + CAPACITY).value = self.layout.capacity

    def read(
        self, origin: Callable[[], LaunchOrigin] | None, release: Callable[[], None] | None = None
    ) -> PendingLaunch:
        """The launch that settles this buffer: it reads the records in place once the kernel has run, names `origin`
        for a failure, and gives the buffer back, to the pool unless `release` takes it."""
        return PendingLaunch(
            errors=self.errors,
            memory=self.memory,
            origin=origin,
            release=self.release if release is None else release,
            header=_header(self.host),
        )

    def release(self) -> None:
        self.stream.give_mapped(self.layout.nbytes, (self.host, self.address))


class HeldFailures:
    """The failure buffers of one pinned launch of a failing kernel. Each launch writes into a buffer of its own, which
    `slot` names when the launch is queued, and the marker that settles the launch gives the buffer back: to this launch
    while no record was written in it, so its header is still zero and the next launch takes it as it is, else to the
    pool. A launch then leases no buffer and writes no header."""

    def __init__(self, stream: CoreStream, errors: ProgramErrors, capacity: int, slot: ctypes.c_uint64) -> None:
        self.stream, self.errors, self.capacity, self.slot = stream, errors, capacity, slot
        self._quiet: list[FailureBuffer] = []

    def __del__(self) -> None:
        for failures in self._quiet:
            failures.release()

    def arm(self, origin: Callable[[], LaunchOrigin] | None) -> PendingLaunch:
        """The settlement of the next launch, whose buffer `slot` names from now on and whose failure names `origin`."""
        try:
            failures = self._quiet.pop()
        except IndexError:
            failures = FailureBuffer(self.stream, self.errors, self.capacity)
        self.slot.value = failures.address
        return failures.read(origin, partial(self._back, failures))

    def _back(self, failures: FailureBuffer) -> None:
        if _header(failures.host).value:
            failures.release()
        else:
            self._quiet.append(failures)
