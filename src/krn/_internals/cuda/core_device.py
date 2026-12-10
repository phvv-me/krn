import numpy as np
from cuda.bindings import driver as cu
from cuda.core import Buffer, DeviceMemoryResource
from cuda.core import Device as Core
from cuda.core._utils.cuda_utils import CUDAError as CoreError

from .core_stream import CoreStream
from .dlpack import Lease
from .multiprocessor import Multiprocessor
from .native_buffer import NativeBuffer
from .native_device import NativeDevice
from .native_stream import NativeStream
from .status import check

# The share of a shared-memory device's RAM its default pool keeps reserved past a synchronization. A pool that keeps
# nothing maps every result after a sync anew: on Thor a 4 MiB result then took 400 to 600 us to map, and a loop of
# library calls, whose keep window frees up to 256 MiB of results at once, ran 2 to 4 times slower in the processes
# that synchronized before reusing them (softmax 1024x1024: 31 against 110 us).
POOL_SHARE = 16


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
    def multiprocessor(self) -> Multiprocessor:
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
        return self.core.properties.multiprocessor_count

    def set_current(self) -> None:
        self.core.set_current()

    def create_stream(self) -> NativeStream:
        return CoreStream(self.core.create_stream(), owned=True)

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
            status, total = cu.cuDeviceTotalMem(self.core.device_id)
            check(status, "cuDeviceTotalMem")
            resource.attributes.release_threshold = total // POOL_SHARE

    def adopt(self, address: int, nbytes: int, owner: Lease | np.ndarray) -> NativeBuffer:
        return ForeignBuffer(address, nbytes, owner)

    def pinned(self, nbytes: int) -> int:
        status, address = cu.cuMemHostAlloc(nbytes, 0)
        check(status, "cuMemHostAlloc")
        return int(address)

    def free_pinned(self, address: int) -> None:
        check(cu.cuMemFreeHost(address)[0], "cuMemFreeHost")

    def page_locked(self, address: int) -> bool:
        """Asked through the query of several attributes, which gives memory the driver does not know the type 0, where
        the query of one fails and compute-sanitizer reports an API error on every copy from pageable memory."""
        memory_type = cu.CUpointer_attribute.CU_POINTER_ATTRIBUTE_MEMORY_TYPE
        status, (kind,) = cu.cuPointerGetAttributes(1, [memory_type], address)
        check(status, "cuPointerGetAttributes")
        return kind != 0

    def sync(self) -> None:
        check(cu.cuCtxSynchronize()[0], "cuCtxSynchronize")
