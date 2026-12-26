import ctypes
from functools import partial

from cuda.bindings import driver as cu
from cuda.core import Kernel

from ...c_arguments import Argument
from ..status import check
from .stream import CoreStream

type Shape = tuple[tuple[int, int, int], int, int]


class PinnedCall:
    """Reuse the driver launch configuration, arguments and stream."""

    __slots__ = ("_call", "_held", "stream_context")

    def __call__(self) -> None:
        if status := self._call()[0]:
            check(status, "cuLaunchKernelEx")

    def __init__(self, kernel: Kernel, stream: CoreStream, shape: Shape, arguments: tuple[Argument, ...]) -> None:
        (x, y, z), block, shared_bytes = shape
        pointers = (ctypes.c_void_p * len(arguments))(*map(ctypes.addressof, arguments))
        config = cu.CUlaunchConfig()
        config.gridDimX, config.gridDimY, config.gridDimZ = x, y, z
        config.blockDimX, config.blockDimY, config.blockDimZ = block, 1, 1
        config.sharedMemBytes = shared_bytes
        config.hStream = stream.core.handle
        handle = kernel.handle
        self.stream_context = isinstance(handle, cu.CUkernel) and stream.handle > 2
        self._call = partial(cu.cuLaunchKernelEx, config, handle, ctypes.addressof(pointers), 0)
        self._held = (kernel, stream, arguments, pointers)
