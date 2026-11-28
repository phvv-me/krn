"""The error buffer of one CUDA launch: page-locked host memory mapped into the device, which the kernel writes its
records into and the host reads in place once the launch's marker completes. The host clears the transport header and
writes the capacity before the launch, so a launch that can fail costs no allocation, clear or copy on its stream, and
the buffer goes back to its stream's pool once read. Only the header is cleared: the kernel writes each record it claims
before the counter is read, and the host reads only the counted records. An atomic on mapped memory is atomic among the
device's threads, which is all the counter needs.
"""

import ctypes
from collections.abc import Callable
from functools import cache

import numpy as np

from ...errors import LaunchOrigin
from ...exceptions.program import PendingLaunch, ProgramErrors
from ...exceptions.transport import CAPACITY, HEADER_BYTES
from .native_stream import NativeStream


@cache
def _view(host: int, nbytes: int) -> np.ndarray:
    """The bytes of a mapped buffer as an array, built once a buffer.

    The pool keeps each buffer for the process, so its view is kept too."""
    return np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(host))


@cache
def _header(host: int) -> ctypes.c_uint64:
    """The counter and flags of a mapped buffer as one word.

    A launch that claimed no record leaves it zero."""
    return ctypes.c_uint64.from_address(host)


@cache
def _capacity(host: int) -> ctypes.c_uint32:
    """The capacity word of a mapped buffer's header."""
    return ctypes.c_uint32.from_address(host + CAPACITY)


class FailureBuffer:
    """The mapped buffer one launch of a failing kernel writes its records into. `address` is the device pointer the
    kernel takes as its last parameter; `read` is called after the kernel is enqueued."""

    def __init__(self, stream: NativeStream, errors: ProgramErrors, capacity: int) -> None:
        self.stream, self.errors = stream, errors
        self.layout = errors.buffer(capacity)
        self.host, self.address = stream.lease_mapped(self.layout.nbytes)
        self.memory = _view(self.host, self.layout.nbytes)
        ctypes.memset(self.host, 0, HEADER_BYTES)  # the counter and flags start from nothing
        _capacity(self.host).value = self.layout.capacity

    def read(self, origin: Callable[[], LaunchOrigin] | None) -> PendingLaunch:
        """The launch that settles this buffer: it reads the records in place once the kernel has run, names `origin`
        for a failure, and gives the buffer back."""
        return PendingLaunch(
            errors=self.errors, memory=self.memory, origin=origin, release=self._release, header=_header(self.host)
        )

    def _release(self) -> None:
        self.stream.give_mapped(self.layout.nbytes, (self.host, self.address))
