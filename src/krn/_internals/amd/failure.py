import ctypes
from collections import defaultdict
from collections.abc import Callable
from functools import partial

import numpy as np

from ...errors import LaunchOrigin
from ...exceptions.program import PendingLaunch, ProgramErrors
from ...runtime.settings import current_settings
from .hip import Copy, hip


class FailureBuffer:
    """The memory one launch of a failing kernel reports through: a buffer on the card, which the kernel takes as its
    last parameter, and the pinned host memory it is copied to. Lanes claim records with atomics, and a card makes
    those on its own memory whatever the bus it sits on carries."""

    def __init__(self, nbytes: int) -> None:
        self.nbytes, self.address, self.host = nbytes, ctypes.c_uint64(hip().allocate(nbytes)), hip().pin(nbytes)
        self.memory = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(self.host))
        self.header = ctypes.c_uint64.from_address(self.host)

    def free(self) -> None:
        hip().free(self.address.value)
        hip().unpin(self.host)


class FailureBuffers:
    """The failure buffers of one AMD GPU, kept by size for later launches, since `hipFree` waits for the card's
    queued work."""

    def __init__(self) -> None:
        self._idle: defaultdict[int, list[FailureBuffer]] = defaultdict(list)

    def lease(self, errors: ProgramErrors, stream: int) -> FailureBuffer:
        """An empty buffer for one launch, whose clearing is queued on `stream`."""
        layout = errors.buffer(current_settings().errors.capacity)
        try:
            buffer = self._idle[layout.nbytes].pop()
        except IndexError:
            buffer = FailureBuffer(layout.nbytes)
        buffer.memory[:] = layout.zeros()
        hip().copy(buffer.address.value, buffer.host, buffer.nbytes, Copy.HOST_TO_DEVICE, stream)
        return buffer

    def read(
        self, buffer: FailureBuffer, errors: ProgramErrors, origin: Callable[[], LaunchOrigin] | None, stream: int
    ) -> PendingLaunch:
        """The launch that settles `buffer`, whose copy to the host is queued on `stream` behind the kernel."""
        hip().copy(buffer.host, buffer.address.value, buffer.nbytes, Copy.DEVICE_TO_HOST, stream)
        return PendingLaunch(
            errors=errors,
            memory=buffer.memory,
            origin=origin,
            release=partial(self._idle[buffer.nbytes].append, buffer),
            header=buffer.header,
        )

    def release(self) -> None:
        """Free every idle buffer."""
        for idle in tuple(self._idle.values()):
            while idle:
                idle.pop().free()
