from functools import cached_property

import numpy as np
import psutil
from cuda.bindings import driver as cu
from cuda.core import Device as Core
from cuda.core import DeviceMemoryResource
from cuda.core._utils.cuda_utils import CUDAError as CoreError

from ....errors import BackendUnavailable
from ....hw.occupancy import Multiprocessor
from ...dlpack_abi import Lease
from ..native_buffer import NativeBuffer
from ..status import check
from .buffer import CoreBuffer
from .foreign_buffer import ForeignBuffer
from .stream import CoreStream

POOL_SHARE = 16
ROOM_CHECKED_BYTES = 64 << 20


class CoreDevice:
    """A GPU of `cuda.core`, as the device library exposes it. A thread drives it once its context is current there,
    after `set_current`."""

    @cached_property
    def integrated(self) -> bool:
        """Whether the GPU's memory is the host's, as on Thor and GB10."""
        return self.core.properties.integrated

    @property
    def compute_capability(self) -> tuple[int, int]:
        """The major and minor compute capability, such as (8, 9)."""
        return self.core.compute_capability.major, self.core.compute_capability.minor

    @property
    def cooperative_launch(self) -> bool:
        """Whether the device launches cooperative kernels, which a grid-wide barrier needs."""
        return self.core.properties.cooperative_launch

    @property
    def multiprocessor(self) -> Multiprocessor:
        """What one of its streaming multiprocessors holds at once, as the driver reports it."""
        props = self.core.properties
        return Multiprocessor(
            threads=props.max_threads_per_multiprocessor,
            blocks=props.max_blocks_per_multiprocessor,
            registers=props.max_registers_per_multiprocessor,
            shared=props.max_shared_memory_per_multiprocessor,
            warp=props.warp_size,
        )

    @property
    def multiprocessors(self) -> int:
        """The streaming multiprocessors, which with a kernel's occupancy bound the blocks resident at once."""
        return self.core.properties.multiprocessor_count

    @property
    def name(self) -> str:
        """The device's name, as the library reports it."""
        return self.core.name

    @staticmethod
    def _host_room(nbytes: int) -> None:
        """Refuse an allocation the host's free memory cannot hold, less `1 / POOL_SHARE` of it kept for the system.

        An integrated GPU allocates the host's memory, and its driver grants more than is free: past it the kernel kills
        the process instead of failing the call (Thor, a convolution cell, 2026-12-21). Only allocations of
        `ROOM_CHECKED_BYTES` or more read the host, so a launch's small results pay nothing."""
        memory = psutil.virtual_memory()
        if nbytes > (room := memory.available - memory.total // POOL_SHARE):
            raise MemoryError(
                f"the device has no {nbytes} free bytes: this integrated GPU allocates the host's memory, which has "
                f"{memory.available} bytes available and keeps {memory.total // POOL_SHARE} for the system, so "
                f"{max(room, 0)} can be given. Instead: free host memory or run a smaller size"
            )

    def __init__(self, ordinal: int) -> None:
        self.core = Core(ordinal)

    def adopt(self, address: int, nbytes: int, owner: Lease | np.ndarray) -> NativeBuffer:
        """Memory of `nbytes` at `address` that another exporter allocated: addressed, never freed here.

        `owner` keeps it alive while the buffer is held: the lease on the exporter's tensor, or the host array a device
        that shares host memory reads in place."""
        return ForeignBuffer(address, nbytes, owner)

    def allocate(self, nbytes: int, stream: CoreStream) -> NativeBuffer:
        """Device memory of `nbytes`, allocated in stream order on `stream`, freed with its buffer.

        The device's default pool, which refuses a stream that is capturing a graph."""
        if not isinstance(stream, CoreStream):
            raise TypeError(f"a memory pool allocates on a cuda.core stream, not {type(stream).__name__}")
        if self.integrated and nbytes >= ROOM_CHECKED_BYTES:
            self._host_room(nbytes)
        try:
            return CoreBuffer(self.core.allocate(nbytes, stream=stream.core))
        except CoreError as error:
            if "CUDA_ERROR_OUT_OF_MEMORY" not in str(error):
                raise
            raise MemoryError(f"the device has no {nbytes} free bytes: {error}") from error

    def create_stream(self) -> CoreStream:
        """A new in-order stream on this device."""
        return CoreStream(self.core.create_stream(), owned=True)

    def free_pinned(self, address: int) -> None:
        """Release page-locked host memory from `pinned`."""
        check(cu.cuMemFreeHost(address)[0], "cuMemFreeHost")

    def page_locked(self, address: int) -> bool:
        """Whether the driver knows the host memory at `address`: page-locked, registered or managed.

        A copy from it to the device reads it after the call returns; a copy from pageable memory stages it first.

        Asked through the query of several attributes, which gives memory the driver does not know the type 0, where
        the query of one fails and compute-sanitizer reports an API error on every copy from pageable memory."""
        memory_type = cu.CUpointer_attribute.CU_POINTER_ATTRIBUTE_MEMORY_TYPE
        status, (kind,) = cu.cuPointerGetAttributes(1, [memory_type], address)
        check(status, "cuPointerGetAttributes")
        return kind != 0

    def pinned(self, nbytes: int) -> int:
        """Page-locked host memory of `nbytes` in this device's context, returned by address.

        Release it with `free_pinned`."""
        status, address = cu.cuMemHostAlloc(nbytes, 0)
        check(status, "cuMemHostAlloc")
        return int(address)

    def release(self) -> None:
        """Return to the system the memory the default pool reserves for no live buffer. Only frees the host has
        observed through a synchronization count as unused.

        cuda.core raises the default pool's release threshold, so a pool keeps every byte it ever reserved until it is
        trimmed. A device without memory pools allocates through a resource that keeps nothing."""
        if isinstance(resource := self.core.memory_resource, DeviceMemoryResource):
            (status,) = cu.cuMemPoolTrimTo(resource.handle, 0)
            check(status, "cuMemPoolTrimTo")

    def return_freed(self) -> None:
        """Make the default pool return freed memory past a bounded reserve to the system at each sync.

        A device whose memory is the host's RAM needs this: a byte the pool keeps is a byte the host cannot use, and
        a byte it gives back is mapped anew by the next allocation that needs it.

        Let the default pool keep `1 / POOL_SHARE` of the device's memory reserved past a synchronization.

        A pool that keeps nothing maps every result after a sync anew: on Thor a 4 MiB result then took 400 to 600 us
        to map, and a loop of library calls, whose keep window frees up to 256 MiB of results at once, ran 2 to 4
        times slower in the processes that synchronized before reusing them (softmax 1024x1024: 31 against 110 us)."""
        if isinstance(resource := self.core.memory_resource, DeviceMemoryResource):
            status, total = cu.cuDeviceTotalMem(self.core.device_id)
            check(status, "cuDeviceTotalMem")
            resource.attributes.release_threshold = total // POOL_SHARE

    def open(self) -> None:
        """Make this device's primary context, which a card without free memory cannot hold."""
        try:
            self.core.set_current()
        except CoreError as error:
            raise BackendUnavailable(f"its driver refuses a context: {error}") from error

    def set_current(self) -> None:
        """Make this device's primary context current on the calling thread."""
        self.core.set_current()

    def sync(self) -> None:
        """Block the host until the work queued on this device completes."""
        check(cu.cuCtxSynchronize()[0], "cuCtxSynchronize")

    def used_bytes(self) -> int:
        """The bytes of this device's memory in use, by this process and any other, as the driver counts them. Where
        that memory is the host's, only what this process's pool holds.

        The pool's reserve on an integrated GPU, where the driver would count the host's page cache and heap."""
        if self.integrated and isinstance(resource := self.core.memory_resource, DeviceMemoryResource):
            return resource.attributes.reserved_mem_current
        self.set_current()
        status, free, total = cu.cuMemGetInfo()
        check(status, "cuMemGetInfo")
        return total - free
