import threading

import numpy as np
from cuda.bindings import driver as cu
from cuda.core import Buffer, DeviceMemoryResource, GraphMemoryResource
from cuda.core import Device as Core
from cuda.core._utils.cuda_utils import CUDAError as CoreError

from .core_stream import CoreStream
from .dlpack import Lease
from .native_buffer import NativeBuffer
from .native_device import NativeDevice
from .native_stream import NativeStream
from .status import check


class CoreBuffer(NativeBuffer):
    """Device memory of a `cuda.core` buffer, freed when the buffer is collected."""

    def __init__(self, core: Buffer) -> None:
        self.core = core

    @property
    def handle(self) -> int:
        return int(self.core.handle)

    def free(self, stream: NativeStream) -> None:
        if not isinstance(stream, CoreStream):
            raise TypeError(f"a cuda.core buffer frees on a cuda.core stream, not {type(stream).__name__}")
        self.core.close(stream.core)


class ForeignBuffer(NativeBuffer):
    """Memory another exporter allocated: addressed without freeing it, and kept alive by its owner, the lease on the
    exporter's tensor (whose deleter frees the memory when krn releases the buffer) or a host array read in place."""

    def __init__(self, address: int, nbytes: int, owner: Lease | np.ndarray) -> None:
        self.core = Buffer.from_handle(address, nbytes, owner=owner)

    @property
    def handle(self) -> int:
        return int(self.core.handle)

    def free(self, stream: NativeStream) -> None:
        """Nothing: the exporter frees its memory once krn releases the lease."""


class CoreDevice(NativeDevice):
    """A GPU of `cuda.core`. Its context is current on a thread after `set_current`."""

    def __init__(self, ordinal: int) -> None:
        self.core = Core(ordinal)
        self._graph_memory: GraphMemoryResource | None = None
        self._graph_memory_lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.core.name

    @property
    def compute_capability(self) -> tuple[int, int]:
        return self.core.compute_capability.major, self.core.compute_capability.minor

    @property
    def cooperative_launch(self) -> bool:
        return self.core.properties.cooperative_launch

    @property
    def multiprocessors(self) -> int:
        return self.core.properties.multiprocessor_count

    def set_current(self) -> None:
        self.core.set_current()

    def create_stream(self) -> NativeStream:
        return CoreStream(self.core.create_stream(), owned=True)

    @property
    def graph_memory(self) -> GraphMemoryResource:
        """The resource a graph captured on this device allocates from: the default pool refuses a capturing stream."""
        with self._graph_memory_lock:
            if self._graph_memory is None:
                self._graph_memory = GraphMemoryResource(self.core)
            return self._graph_memory

    def allocate(self, nbytes: int, stream: NativeStream) -> NativeBuffer:
        if not isinstance(stream, CoreStream):
            raise TypeError(f"a memory pool allocates on a cuda.core stream, not {type(stream).__name__}")
        try:
            return CoreBuffer(self.core.allocate(nbytes, stream=stream.core))
        except CoreError as error:
            if "CUDA_ERROR_OUT_OF_MEMORY" not in str(error):
                raise
            raise MemoryError(f"the device has no {nbytes} free bytes: {error}") from error

    def release(self) -> None:
        """cuda.core raises the default pool's release threshold, so a pool keeps every byte it ever reserved until it
        is trimmed. A device without memory pools allocates through a resource that keeps nothing."""
        if isinstance(resource := self.core.memory_resource, DeviceMemoryResource):
            resource.trim()

    def return_freed(self) -> None:
        if isinstance(resource := self.core.memory_resource, DeviceMemoryResource):
            resource.attributes.release_threshold = 0

    def allocate_graph(self, nbytes: int, stream: NativeStream) -> NativeBuffer:
        if not isinstance(stream, CoreStream):
            raise TypeError(f"a graph allocates on a cuda.core stream, not {type(stream).__name__}")
        return CoreBuffer(self.graph_memory.allocate(nbytes, stream=stream.core))

    def adopt(self, address: int, nbytes: int, owner: Lease | np.ndarray) -> NativeBuffer:
        return ForeignBuffer(address, nbytes, owner)

    def pinned(self, nbytes: int) -> int:
        status, address = cu.cuMemHostAlloc(nbytes, 0)
        check(status, "cuMemHostAlloc")
        return int(address)

    def free_pinned(self, address: int) -> None:
        check(cu.cuMemFreeHost(address)[0], "cuMemFreeHost")

    def sync(self) -> None:
        check(cu.cuCtxSynchronize()[0], "cuCtxSynchronize")
