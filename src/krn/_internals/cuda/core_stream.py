"""The `cuda.core` stream behind `NativeStream`, plus the driver's stream capture that `cuda.core` leaves out."""

import threading
import weakref
from collections import defaultdict
from typing import ClassVar

from cuda.bindings import driver as cu
from cuda.core import EventOptions
from cuda.core import Stream as Core

from .core_event import CoreEvent
from .core_graph import CoreGraph
from .native_event import NativeEvent
from .native_stream import NativeStream
from .status import check

# mapped into the device and usable from every context, so one pool serves every stream of the process
MAPPED = int(cu.CU_MEMHOSTALLOC_DEVICEMAP) | int(cu.CU_MEMHOSTALLOC_PORTABLE)


class MappedPool:
    """Idle mapped buffers by byte length, each the host address and the device address of one allocation. Freeing
    page-locked memory waits for the whole device, so a released buffer is kept for the next launch of its size."""

    def __init__(self) -> None:
        self._idle: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
        self._lock = threading.Lock()  # a launch's buffer is released by the thread that settles it

    def lease(self, nbytes: int) -> tuple[int, int]:
        with self._lock:
            if idle := self._idle[nbytes]:
                return idle.pop()
        status, host = cu.cuMemHostAlloc(nbytes, MAPPED)
        check(status, "cuMemHostAlloc")
        status, device = cu.cuMemHostGetDevicePointer(host, 0)
        check(status, "cuMemHostGetDevicePointer")
        return int(host), int(device)

    def give(self, nbytes: int, buffer: tuple[int, int]) -> None:
        with self._lock:
            self._idle[nbytes].append(buffer)


MAPPED_POOL = MappedPool()


class CoreStream(NativeStream):
    """A `cuda.core` stream. Events it records time the device, and block the host when it waits on them.

    Page-locked buffers released with `free_host` are kept for the stream's life and given to the next `download` of
    their size: allocating and freeing them for each launch cost about 0.3 ms on an RTX 4090, since `cuMemFreeHost`
    waits for the whole device.

    A stream krn created (`owned`) begins and ends every capture on it, so it tracks its own capture state instead of
    asking the driver; a stream of another library may be captured by that library. The owned streams are kept by
    handle, so a launch given one by its handle finds the stream that tracks its capture."""

    _owned_streams: ClassVar[weakref.WeakValueDictionary[int, CoreStream]] = weakref.WeakValueDictionary()

    def __init__(self, core: Core, *, owned: bool = False) -> None:
        self.core, self._owned, self._capturing = core, owned, False
        self._handle = int(core.handle)  # read once: `cuda.core` builds it again at each read, and every launch asks
        self._sizes: dict[int, int] = {}  # the bytes of each page-locked buffer this stream allocated, by address
        self._spare: dict[int, list[int]] = {}  # the released ones by size
        self._lock = threading.Lock()  # a launch's buffer is released by the thread that settles it
        if owned:
            CoreStream._owned_streams[self.handle] = self

    @classmethod
    def from_handle(cls, handle: int) -> CoreStream:
        """The stream of a CUstream `handle` that another library created, which keeps it alive while work uses it."""
        return cls(Core.from_handle(handle))

    @classmethod
    def owned(cls, handle: int) -> CoreStream | None:
        """The stream krn created with this handle, None for another library's."""
        return cls._owned_streams.get(handle)

    def begin_capture(self) -> None:
        """Relaxed, so a module load or a sync allocation on the capturing thread (a kernel's first compile inside the
        graph) is allowed. Thread-local invalidates the capture on such a call, and only the stream work is recorded."""
        mode = cu.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED
        check(cu.cuStreamBeginCapture(self.core.handle, mode)[0], "cuStreamBeginCapture")
        self._capturing = True

    @property
    def capturing(self) -> bool:
        if self._owned:
            return self._capturing
        status, state = cu.cuStreamIsCapturing(self.core.handle)
        check(status, "cuStreamIsCapturing")
        return state != cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE

    def end_capture(self) -> CoreGraph:
        status, graph = cu.cuStreamEndCapture(self.core.handle)
        self._capturing = False  # an invalidated capture ends too, even when the driver refuses its graph
        check(status, "cuStreamEndCapture")
        try:
            status, executable = cu.cuGraphInstantiate(graph, 0)
            check(status, "cuGraphInstantiate")
        finally:
            check(cu.cuGraphDestroy(graph)[0], "cuGraphDestroy")
        return CoreGraph(executable)

    @property
    def handle(self) -> int:
        return self._handle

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
        with self._lock:
            spare = self._spare.get(nbytes)
            host = spare.pop() if spare else None
        if host is None:
            status, allocated = cu.cuMemHostAlloc(nbytes, 0)
            check(status, "cuMemHostAlloc")
            host = int(allocated)
            with self._lock:
                self._sizes[host] = nbytes
        check(cu.cuMemcpyDtoHAsync(host, address, nbytes, self.core.handle)[0], "cuMemcpyDtoHAsync")
        return host

    def lease_mapped(self, nbytes: int) -> tuple[int, int]:
        return MAPPED_POOL.lease(nbytes)

    def give_mapped(self, nbytes: int, buffer: tuple[int, int]) -> None:
        MAPPED_POOL.give(nbytes, buffer)

    def free_host(self, address: int) -> None:
        with self._lock:
            self._spare.setdefault(self._sizes[address], []).append(address)

    def upload(self, destination: int, source: int, nbytes: int) -> None:
        check(cu.cuMemcpyHtoDAsync(destination, source, nbytes, self.core.handle)[0], "cuMemcpyHtoDAsync")

    def copy(self, destination: int, source: int, nbytes: int) -> None:
        check(cu.cuMemcpyDtoDAsync(destination, source, nbytes, self.core.handle)[0], "cuMemcpyDtoDAsync")

    def read_to_host(self, destination: int, source: int, nbytes: int) -> None:
        check(cu.cuMemcpyDtoHAsync(destination, source, nbytes, self.core.handle)[0], "cuMemcpyDtoHAsync")
