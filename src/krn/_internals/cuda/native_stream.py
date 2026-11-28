"""The queue a device library runs work on, which `CUDAStream` orders and captures through."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .native_event import NativeEvent
    from .native_graph import NativeGraph


class NativeStream(ABC):
    """An in-order device queue, as the device library exposes it."""

    @abstractmethod
    def begin_capture(self) -> None:
        """Start recording the work queued on this stream into a graph, instead of running it."""

    @property
    @abstractmethod
    def capturing(self) -> bool:
        """Whether a graph is being captured on this stream."""

    @abstractmethod
    def end_capture(self) -> NativeGraph:
        """Finish the capture and instantiate the graph it recorded."""

    @property
    @abstractmethod
    def handle(self) -> int:
        """The stream's handle, which the CUDA stream protocol and the libraries take."""

    @abstractmethod
    def record(self) -> NativeEvent:
        """An event that the device passes once the work queued so far completes."""

    @abstractmethod
    def sync(self) -> None:
        """Block the host until the work queued on this stream completes."""

    @abstractmethod
    def wait(self, event: NativeEvent) -> None:
        """Make the work queued later on this stream wait for `event`, without blocking the host."""

    @abstractmethod
    def allocate(self, nbytes: int) -> int:
        """Device memory of `nbytes`, allocated in stream order: work queued after this call may use it at once. Free
        it with `free`, after the work that reads it has completed."""

    @abstractmethod
    def free(self, address: int) -> None:
        """Release device memory from `allocate`, in stream order."""

    @abstractmethod
    def zero(self, address: int, nbytes: int) -> None:
        """Set the first `nbytes` of device memory at `address` to zero, in stream order."""

    @abstractmethod
    def write_word(self, address: int, word: int) -> None:
        """Store a 32-bit `word` at the device address, in stream order."""

    @abstractmethod
    def download(self, address: int, nbytes: int) -> int:
        """Copy `nbytes` of device memory into page-locked host memory, in stream order, and return the host address.
        The copy returns at once and lands once the work before it has run; release the memory with `free_host`."""

    @abstractmethod
    def lease_mapped(self, nbytes: int) -> tuple[int, int]:
        """A page-locked buffer of `nbytes` mapped into the device: its host address and its device address."""

    @abstractmethod
    def give_mapped(self, nbytes: int, buffer: tuple[int, int]) -> None:
        """Take back a mapped buffer once the launch that wrote it has been read."""

    @abstractmethod
    def free_host(self, address: int) -> None:
        """Release page-locked host memory from `download`."""

    @abstractmethod
    def upload(self, destination: int, source: int, nbytes: int) -> None:
        """Copy `nbytes` of host memory at `source` to device memory at `destination`, in stream order."""

    @abstractmethod
    def copy(self, destination: int, source: int, nbytes: int) -> None:
        """Copy `nbytes` of device memory at `source` to device memory at `destination`, in stream order."""

    @abstractmethod
    def read_to_host(self, destination: int, source: int, nbytes: int) -> None:
        """Copy `nbytes` of device memory at `source` to host memory at `destination`, in stream order: the host may
        read the destination once the stream has passed the copy."""
