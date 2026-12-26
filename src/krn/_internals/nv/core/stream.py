import weakref
from typing import ClassVar

from cuda.bindings import driver as cu
from cuda.core import EventOptions
from cuda.core import Stream as Core

from ..status import check
from .event import CoreEvent
from .graph import CoreGraph
from .mapped_pool import MappedPool


class CoreStream:
    """An in-order device queue of `cuda.core`. Events it records time the device, and block the host when it waits on
    them."""

    _mapped: ClassVar[MappedPool] = MappedPool()
    _owned_streams: ClassVar[weakref.WeakValueDictionary[int, CoreStream]] = weakref.WeakValueDictionary()

    @classmethod
    def from_handle(cls, handle: int) -> CoreStream:
        """The stream of a CUstream `handle` that another library created, which keeps it alive while work uses it."""
        return cls(Core.from_handle(handle))

    @classmethod
    def owned(cls, handle: int) -> CoreStream | None:
        """The stream krn created with this handle, None for another library's."""
        return cls._owned_streams.get(handle)

    @property
    def capturing(self) -> bool:
        """Whether a graph is being captured on this stream."""
        if self._owned:
            return self._capturing
        status, state = cu.cuStreamIsCapturing(self.core.handle)
        check(status, "cuStreamIsCapturing")
        return state != cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE

    @property
    def handle(self) -> int:
        """The stream's handle, which the CUDA stream protocol and the libraries take."""
        return self._handle

    def __init__(self, core: Core, *, owned: bool = False) -> None:
        self.core, self._owned, self._capturing = core, owned, False
        self._handle = int(core.handle)
        if owned:
            CoreStream._owned_streams[self.handle] = self

    def allocate(self, nbytes: int) -> int:
        """Device memory of `nbytes`, allocated in stream order, usable at once by work after this call.

        Free it with `free`, after the work that reads it has completed."""
        status, address = cu.cuMemAllocAsync(nbytes, self.core.handle)
        check(status, "cuMemAllocAsync")
        return int(address)

    def begin_capture(self) -> None:
        """Start recording the work queued on this stream into a graph, instead of running it.

        Relaxed, so a module load or a sync allocation on the capturing thread (a kernel's first compile inside the
        graph) is allowed. Thread-local invalidates the capture on such a call, and only the stream work is recorded."""
        mode = cu.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED
        check(cu.cuStreamBeginCapture(self.core.handle, mode)[0], "cuStreamBeginCapture")
        self._capturing = True

    def copy(self, destination: int, source: int, nbytes: int) -> None:
        """Copy `nbytes` of device memory at `source` to device memory at `destination`, in stream order."""
        check(cu.cuMemcpyDtoDAsync(destination, source, nbytes, self.core.handle)[0], "cuMemcpyDtoDAsync")

    def end_capture(self) -> CoreGraph:
        """Finish the capture and instantiate the graph it recorded."""
        status, graph = cu.cuStreamEndCapture(self.core.handle)
        self._capturing = False
        check(status, "cuStreamEndCapture")
        try:
            status, executable = cu.cuGraphInstantiate(graph, 0)
            check(status, "cuGraphInstantiate")
        finally:
            check(cu.cuGraphDestroy(graph)[0], "cuGraphDestroy")
        return CoreGraph(executable)

    def free(self, address: int) -> None:
        """Release device memory from `allocate`, in stream order."""
        check(cu.cuMemFreeAsync(address, self.core.handle)[0], "cuMemFreeAsync")

    def give_mapped(self, nbytes: int, buffer: tuple[int, int]) -> None:
        """Take back a mapped buffer once the launch that wrote it has been read."""
        self._mapped.give(nbytes, buffer)

    def lease_mapped(self, nbytes: int) -> tuple[int, int]:
        """A page-locked buffer of `nbytes` mapped into the device: its host address and its device address."""
        return self._mapped.lease(nbytes)

    def read_to_host(self, destination: int, source: int, nbytes: int) -> None:
        """Copy `nbytes` of device memory at `source` to host memory at `destination`, in stream order.

        The host may read the destination once the stream has passed the copy."""
        check(cu.cuMemcpyDtoHAsync(destination, source, nbytes, self.core.handle)[0], "cuMemcpyDtoHAsync")

    def record(self) -> CoreEvent:
        """An event that the device passes once the work queued so far completes."""
        return CoreEvent(self.core.record(options=EventOptions(timing_enabled=True, blocking_sync=True)))

    def sync(self) -> None:
        """Block the host until the work queued on this stream completes."""
        check(cu.cuStreamSynchronize(self.core.handle)[0], "cuStreamSynchronize")

    def upload(self, destination: int, source: int, nbytes: int) -> None:
        """Copy `nbytes` of host memory at `source` to device memory at `destination`, in stream order."""
        check(cu.cuMemcpyHtoDAsync(destination, source, nbytes, self.core.handle)[0], "cuMemcpyHtoDAsync")

    def wait(self, event: CoreEvent) -> None:
        """Make the work queued later on this stream wait for `event`, without blocking the host."""
        if not isinstance(event, CoreEvent):
            raise TypeError(f"a CUDA stream waits for a CUDA event, not {type(event).__name__}")
        self.core.wait(event.core)

    def zero(self, address: int, nbytes: int) -> None:
        """Set the first `nbytes` of device memory at `address` to zero, in stream order."""
        check(cu.cuMemsetD8Async(address, 0, nbytes, self.core.handle)[0], "cuMemsetD8Async")
