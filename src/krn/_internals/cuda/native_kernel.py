"""The kernel a device library loads from a cubin, which `CUDAKernel` launches."""

import ctypes
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .native_stream import NativeStream

# One kernel argument by value: a scalar of its C type, or a pointer already read from a device buffer.
type Argument = (
    ctypes.c_bool
    | ctypes.c_int8
    | ctypes.c_uint8
    | ctypes.c_int16
    | ctypes.c_uint16
    | ctypes.c_int32
    | ctypes.c_uint32
    | ctypes.c_int64
    | ctypes.c_uint64
    | ctypes.c_float
    | ctypes.c_double
)

# A plain launch's shape: its grid of blocks, the threads of a block and the bytes of dynamic shared memory.
type Shape = tuple[tuple[int, int, int], int, int]


class NativeKernel(ABC):
    """A kernel of a loaded module, as the device library launches it."""

    @abstractmethod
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
        """Queue one launch of a `grid` of blocks of `block` threads on `stream`, without waiting for it. `cooperative`
        keeps every block resident at once, and `cluster` runs the blocks in clusters of that shape."""

    @abstractmethod
    def resident_blocks(self, block: int, shared_bytes: int) -> int:
        """How many blocks of `block` threads with `shared_bytes` of dynamic shared memory fit one multiprocessor."""

    @abstractmethod
    def local_bytes(self, device: int) -> int:
        """The spill bytes per thread of this kernel on the CUDA ordinal `device`, as the driver reports them."""

    @abstractmethod
    def occupancy(self, device: int, block: int, shared_bytes: int) -> float:
        """Theoretical occupancy in percent: resident threads over the device's threads per multiprocessor."""

    def pinned(self, stream: NativeStream, shape: Shape, arguments: Sequence[Argument]) -> Callable[[], None]:
        """A plain launch of these values on `stream`, which each call of the result queues again.

        A library may build the driver's arguments once here; this default launches through `launch`."""
        grid, block, shared_bytes = shape
        return partial(self.launch, stream, grid, block, shared_bytes, tuple(arguments))

    @abstractmethod
    def raise_dynamic_shared_limit(self, device: int, nbytes: int) -> None:
        """Let a launch of this kernel on the CUDA ordinal `device` request `nbytes` of dynamic shared memory.
        Static and dynamic shared memory together are capped at 48 KB until the kernel opts in, so set this before
        the launch."""
