import ctypes
from collections.abc import Sequence

from cuda.bindings import driver as cu
from cuda.core import Kernel, LaunchConfig, ObjectCode, launch

from ...c_arguments import Argument
from ..status import check
from .pinned_call import PinnedCall, Shape
from .stream import CoreStream


class CoreKernel:
    """A kernel of `cuda.core` object code, launched with its arguments by value."""

    @classmethod
    def from_cubin(cls, cubin: bytes, name: str) -> CoreKernel:
        """The kernel `name` of a cubin, loaded into the current device's context."""
        return cls(ObjectCode.from_cubin(cubin).get_kernel(name))

    def __init__(self, kernel: Kernel) -> None:
        self.kernel = kernel
        self._configs: dict[tuple[tuple[int, int, int], int, int, bool, tuple[int, int, int] | None], LaunchConfig] = {}
        self._packed: tuple[tuple[Argument, ...], ctypes.Array[ctypes.c_void_p]] = ((), (ctypes.c_void_p * 0)())

    def _attribute(self, device: int, attribute: cu.CUfunction_attribute) -> int:
        status, value = cu.cuKernelGetAttribute(attribute, self.kernel.handle, cu.CUdevice(device))
        check(status, "cuKernelGetAttribute")
        return value

    def launch(
        self,
        stream: CoreStream,
        grid: tuple[int, int, int],
        block: int,
        shared_bytes: int,
        arguments: tuple[Argument, ...],
        *,
        cooperative: bool = False,
        cluster: tuple[int, int, int] | None = None,
    ) -> None:
        """Queue one launch of a `grid` of blocks of `block` threads on `stream`, without waiting for it.

        `cooperative` keeps every block resident at once, and `cluster` runs the blocks in clusters of that shape."""
        if not isinstance(stream, CoreStream):
            raise TypeError(f"a CUDA kernel launches on a CUDA stream, not {type(stream).__name__}")
        if not cooperative and cluster is None:
            held, pointers = self._packed
            if held is not arguments:
                pointers = (ctypes.c_void_p * len(arguments))(*map(ctypes.addressof, arguments))
                self._packed = (arguments, pointers)
            x, y, z = grid
            status = cu.cuLaunchKernel(
                self.kernel.handle,
                x,
                y,
                z,
                block,
                1,
                1,
                shared_bytes,
                stream.core.handle,
                ctypes.addressof(pointers),
                0,
            )[0]
            check(status, "cuLaunchKernel")
            return
        key = (grid, block, shared_bytes, cooperative, cluster)
        if (config := self._configs.get(key)) is None:
            config = self._configs[key] = LaunchConfig(
                grid=_cluster_grid(grid, cluster),
                cluster=cluster,
                block=block,
                shmem_size=shared_bytes,
                is_cooperative=cooperative,
            )
        launch(stream.core, config, self.kernel, *arguments)

    def local_bytes(self, device: int) -> int:
        """Local memory per thread, including any stack allocations."""
        return self._attribute(device, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)

    def occupancy(self, device: int, block: int, shared_bytes: int) -> float:
        """Theoretical occupancy in percent: resident threads over the device's threads per multiprocessor."""
        status, threads = cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, device
        )
        check(status, "cuDeviceGetAttribute")
        return 100.0 * self.resident_blocks(block, shared_bytes) * block / threads

    def pinned(self, stream: CoreStream, shape: Shape, arguments: Sequence[Argument]) -> PinnedCall:
        """A launch of these values on `stream` that each call of the result queues again."""
        if not isinstance(stream, CoreStream):
            raise TypeError(f"a CUDA kernel launches on a CUDA stream, not {type(stream).__name__}")
        return PinnedCall(self.kernel, stream, shape, tuple(arguments))

    def raise_dynamic_shared_limit(self, device: int, nbytes: int) -> None:
        """Let a launch of this kernel on the CUDA ordinal `device` request `nbytes` of dynamic shared memory.
        Static and dynamic shared memory together are capped at 48 KB until the kernel opts in, so set this before the
        launch."""
        attribute = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        check(
            cu.cuKernelSetAttribute(attribute, nbytes, self.kernel.handle, cu.CUdevice(device))[0],
            "cuKernelSetAttribute",
        )

    def registers(self, device: int) -> int:
        """Registers allocated per thread by the loaded function."""
        return self._attribute(device, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS)

    def resident_blocks(self, block: int, shared_bytes: int) -> int:
        """Blocks of `block` threads that fit a multiprocessor with `shared_bytes` of dynamic shared memory."""
        return self.kernel.occupancy.max_active_blocks_per_multiprocessor(block, shared_bytes)


def _cluster_grid(grid: tuple[int, int, int], cluster: tuple[int, int, int] | None) -> tuple[int, int, int]:
    """The grid in the units `cuda.core` counts: clusters when a cluster is set, blocks otherwise. A grid the cluster
    does not divide is refused, since a partial cluster has no block to run in it."""
    if cluster is None:
        return grid
    if any(blocks % size for blocks, size in zip(grid, cluster, strict=True)):
        raise ValueError(
            f"grid {grid} is not a whole number of clusters of {cluster} blocks: pick a grid the cluster divides"
        )
    return (grid[0] // cluster[0], grid[1] // cluster[1], grid[2] // cluster[2])
