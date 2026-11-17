"""The `cuda.core` stream behind `NativeStream`, plus the driver's stream capture that `cuda.core` leaves out."""

from cuda.bindings import driver as cu
from cuda.core import EventOptions
from cuda.core import Stream as Core

from .core_event import CoreEvent
from .core_graph import CoreGraph
from .native_event import NativeEvent
from .native_stream import NativeStream
from .status import check


class CoreStream(NativeStream):
    """A `cuda.core` stream. Events it records time the device, and block the host when it waits on them."""

    def __init__(self, core: Core) -> None:
        self.core = core

    @classmethod
    def from_handle(cls, handle: int) -> CoreStream:
        """The stream of a CUstream `handle` that another library created, which keeps it alive while work uses it."""
        return cls(Core.from_handle(handle))

    def begin_capture(self) -> None:
        """Relaxed, so a module load or a sync allocation on the capturing thread (a kernel's first compile inside the
        graph) is allowed. Thread-local invalidates the capture on such a call, and only the stream work is recorded."""
        mode = cu.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED
        check(cu.cuStreamBeginCapture(self.core.handle, mode)[0], "cuStreamBeginCapture")

    @property
    def capturing(self) -> bool:
        status, state = cu.cuStreamIsCapturing(self.core.handle)
        check(status, "cuStreamIsCapturing")
        return state != cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE

    def end_capture(self) -> CoreGraph:
        status, graph = cu.cuStreamEndCapture(self.core.handle)
        check(status, "cuStreamEndCapture")
        try:
            status, executable = cu.cuGraphInstantiate(graph, 0)
            check(status, "cuGraphInstantiate")
        finally:
            check(cu.cuGraphDestroy(graph)[0], "cuGraphDestroy")
        return CoreGraph(executable)

    @property
    def handle(self) -> int:
        return int(self.core.handle)

    def record(self) -> NativeEvent:
        return CoreEvent(self.core.record(options=EventOptions(timing_enabled=True, blocking_sync=True)))

    def sync(self) -> None:
        check(cu.cuStreamSynchronize(self.core.handle)[0], "cuStreamSynchronize")

    def wait(self, event: NativeEvent) -> None:
        if not isinstance(event, CoreEvent):
            raise TypeError(f"a CUDA stream waits for a CUDA event, not {type(event).__name__}")
        self.core.wait(event.core)

    def allocate(self, nbytes: int) -> int:
        status, address = cu.cuMemAllocAsync(nbytes, self.core.handle)
        check(status, "cuMemAllocAsync")
        return int(address)

    def free(self, address: int) -> None:
        check(cu.cuMemFreeAsync(address, self.core.handle)[0], "cuMemFreeAsync")

    def zero(self, address: int, nbytes: int) -> None:
        check(cu.cuMemsetD8Async(address, 0, nbytes, self.core.handle)[0], "cuMemsetD8Async")

    def write_word(self, address: int, word: int) -> None:
        check(cu.cuMemsetD32Async(address, word, 1, self.core.handle)[0], "cuMemsetD32Async")

    def download(self, address: int, nbytes: int) -> int:
        status, host = cu.cuMemHostAlloc(nbytes, 0)
        check(status, "cuMemHostAlloc")
        check(cu.cuMemcpyDtoHAsync(int(host), address, nbytes, self.core.handle)[0], "cuMemcpyDtoHAsync")
        return int(host)

    def free_host(self, address: int) -> None:
        check(cu.cuMemFreeHost(address)[0], "cuMemFreeHost")

    def upload(self, destination: int, source: int, nbytes: int) -> None:
        check(cu.cuMemcpyHtoDAsync(destination, source, nbytes, self.core.handle)[0], "cuMemcpyHtoDAsync")

    def copy(self, destination: int, source: int, nbytes: int) -> None:
        check(cu.cuMemcpyDtoDAsync(destination, source, nbytes, self.core.handle)[0], "cuMemcpyDtoDAsync")

    def read_to_host(self, destination: int, source: int, nbytes: int) -> None:
        check(cu.cuMemcpyDtoHAsync(destination, source, nbytes, self.core.handle)[0], "cuMemcpyDtoHAsync")
