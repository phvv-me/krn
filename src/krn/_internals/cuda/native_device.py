"""The GPU a device library drives: its identity, its context, and the streams and memory it allocates."""

from abc import ABC, abstractmethod

from .dlpack import Lease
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
    def allocate_graph(self, nbytes: int, stream: NativeStream) -> NativeBuffer:
        """Device memory of `nbytes` for a graph captured on `stream`, freed when the buffer is released. The graph's
        own resource, the one a capturing stream allocates from."""

    @abstractmethod
    def adopt(self, address: int, nbytes: int, owner: Lease) -> NativeBuffer:
        """Device memory of `nbytes` at `address` that another exporter allocated: addressed, never freed here.
        `owner` is the lease on the exporter's tensor, which keeps the memory alive while the buffer is held."""

    @abstractmethod
    def pinned(self, nbytes: int) -> int:
        """Page-locked host memory of `nbytes` in this device's context, returned by address. Release it with
        `free_pinned`."""

    @abstractmethod
    def free_pinned(self, address: int) -> None:
        """Release page-locked host memory from `pinned`."""

    @abstractmethod
    def sync(self) -> None:
        """Block the host until the work queued on this device completes."""
