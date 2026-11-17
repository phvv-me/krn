"""The `cuda.core` kernel behind `NativeKernel`, loaded from the cubin bytes a cache or a compiler holds."""

from cuda.bindings import driver as cu
from cuda.core import Kernel, LaunchConfig, ObjectCode, launch

from .core_stream import CoreStream
from .native_kernel import Argument, NativeKernel
from .native_stream import NativeStream
from .status import check


class CoreKernel(NativeKernel):
    """A kernel of `cuda.core` object code, launched through `cuda.core` with its arguments by value."""

    def __init__(self, kernel: Kernel) -> None:
        self.kernel = kernel

    @classmethod
    def from_cubin(cls, cubin: bytes, name: str) -> CoreKernel:
        """The kernel `name` of a cubin, loaded into the current device's context."""
        return cls(ObjectCode.from_cubin(cubin).get_kernel(name))

    def launch(
        self,
        stream: NativeStream,
        grid: tuple[int, int, int],
        block: int,
        shared_bytes: int,
        arguments: tuple[Argument, ...],
        *,
        cooperative: bool = False,
        cluster: tuple[int, int, int] | None = None,
    ) -> None:
        if not isinstance(stream, CoreStream):
            raise TypeError(f"a CUDA kernel launches on a CUDA stream, not {type(stream).__name__}")
        config = LaunchConfig(
            grid=_cluster_grid(grid, cluster),
            cluster=cluster,
            block=block,
            shmem_size=shared_bytes,
            is_cooperative=cooperative,
        )
        launch(stream.core, config, self.kernel, *arguments)

    def resident_blocks(self, block: int, shared_bytes: int) -> int:
        return self.kernel.occupancy.max_active_blocks_per_multiprocessor(block, shared_bytes)

    def local_bytes(self, device: int) -> int:
        status, value = cu.cuKernelGetAttribute(
            cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, self.kernel.handle, cu.CUdevice(device)
        )
        check(status, "cuKernelGetAttribute")
        return value

    def occupancy(self, device: int, block: int, shared_bytes: int) -> float:
        status, threads = cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, device
        )
        check(status, "cuDeviceGetAttribute")
        return 100.0 * self.resident_blocks(block, shared_bytes) * block / threads

    def raise_dynamic_shared_limit(self, device: int, nbytes: int) -> None:
        attribute = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        check(
            cu.cuKernelSetAttribute(attribute, nbytes, self.kernel.handle, cu.CUdevice(device))[0],
            "cuKernelSetAttribute",
        )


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
