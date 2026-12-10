from abc import ABC, abstractmethod

import numpy as np

from .dlpack import Lease
from .multiprocessor import Multiprocessor
from .native_buffer import NativeBuffer
from .native_stream import NativeStream


class NativeDevice(ABC):
    """One GPU, as the device library exposes it. A thread drives it once its context is current there."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The device's name, as the library reports it."""

    @property
    @abstractmethod
    def compute_capability(self) -> tuple[int, int]:
        """The major and minor compute capability, such as (8, 9)."""

    @property
    @abstractmethod
    def cooperative_launch(self) -> bool:
        """Whether the device launches cooperative kernels, which a grid-wide barrier needs."""

    @property
    @abstractmethod
    def multiprocessor(self) -> Multiprocessor:
        """What one of its streaming multiprocessors holds at once, as the driver reports it."""

    @property
    @abstractmethod
    def multiprocessors(self) -> int:
        """The streaming multiprocessors, which with a kernel's occupancy bound the blocks resident at once."""

    @abstractmethod
    def set_current(self) -> None:
        """Make this device's primary context current on the calling thread."""

    @abstractmethod
    def create_stream(self) -> NativeStream:
        """A new in-order stream on this device."""

    @abstractmethod
    def allocate(self, nbytes: int, stream: NativeStream) -> NativeBuffer:
        """Device memory of `nbytes`, allocated in stream order on `stream`, freed when the buffer is released. The
        device's default pool, which refuses a stream that is capturing a graph."""

    @abstractmethod
    def release(self) -> None:
        """Return to the system the memory the default pool reserves for no live buffer. Only frees the host has
        observed through a synchronization count as unused."""

    @abstractmethod
    def return_freed(self) -> None:
        """Make the default pool give the memory of freed buffers past a bounded reserve back to the system at each
        synchronization, as a device whose memory is the host's RAM needs: a byte the pool keeps is a byte the host
        cannot use, and a byte it gives back is mapped anew by the next allocation that needs it."""

    @abstractmethod
    def adopt(self, address: int, nbytes: int, owner: Lease | np.ndarray) -> NativeBuffer:
        """Memory of `nbytes` at `address` that another exporter allocated: addressed, never freed here. `owner` keeps
        it alive while the buffer is held: the lease on the exporter's tensor, or the host array a device that shares
        host memory reads in place."""

    @abstractmethod
    def pinned(self, nbytes: int) -> int:
        """Page-locked host memory of `nbytes` in this device's context, returned by address. Release it with
        `free_pinned`."""

    @abstractmethod
    def free_pinned(self, address: int) -> None:
        """Release page-locked host memory from `pinned`."""

    @abstractmethod
    def page_locked(self, address: int) -> bool:
        """Whether the driver knows the host memory at `address`: page-locked, registered or managed.

        A copy from it to the device reads it after the call returns; a copy from pageable memory stages it first."""

    @abstractmethod
    def sync(self) -> None:
        """Block the host until the work queued on this device completes."""
