"""The error buffer of one CUDA launch: allocated and cleared on its stream before the kernel, copied to page-locked
host memory after it, and read once the launch's marker completes. Only the transport header is cleared: the kernel
writes each record it claims before the counter is read, and the host reads only the counted records.
"""

import ctypes
from collections.abc import Callable
from functools import partial

import numpy as np

from krn.errors import LaunchOrigin
from krn.exceptions.program import PendingLaunch, ProgramErrors
from krn.exceptions.transport import CAPACITY, HEADER_BYTES

from .native_stream import NativeStream


class FailureBuffer:
    """The device buffer one launch of a failing kernel writes its records into, on `stream`. `address` is the pointer
    the kernel takes as its last parameter. `read` is called after the kernel is enqueued."""

    def __init__(self, stream: NativeStream, errors: ProgramErrors, capacity: int) -> None:
        self.stream, self.errors = stream, errors
        self.layout = errors.buffer(capacity)
        self.address = stream.allocate(self.layout.nbytes)
        stream.zero(self.address, HEADER_BYTES)  # the counter and flags start from nothing
        stream.write_word(self.address + CAPACITY, self.layout.capacity)

    def read(self, origin: Callable[[], LaunchOrigin] | None) -> PendingLaunch:
        """Copy the buffer to page-locked memory after the kernel, and the launch that settles the copy. The launch
        releases the device buffer and the copy once it has decoded them, and a failure names `origin`."""
        host = self.stream.download(self.address, self.layout.nbytes)
        memory = np.ctypeslib.as_array((ctypes.c_uint8 * self.layout.nbytes).from_address(host))
        return PendingLaunch(errors=self.errors, memory=memory, origin=origin, release=partial(self._release, host))

    def _release(self, host: int) -> None:
        self.stream.free(self.address)
        self.stream.free_host(host)
