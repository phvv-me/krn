import ctypes

from cuda.bindings import driver as cu
from cuda.core import Kernel

from .core_stream import CoreStream
from .native_kernel import Argument, Shape
from .status import check


class PinnedCall:
    """A plain launch of a kernel with fixed values on a fixed stream, so that a call is one `cuLaunchKernel`."""

    __slots__ = ("_call", "_held")

    def __call__(self) -> None:
        check(cu.cuLaunchKernel(*self._call)[0], "cuLaunchKernel")

    def __init__(self, kernel: Kernel, stream: CoreStream, shape: Shape, arguments: tuple[Argument, ...]) -> None:
        (x, y, z), block, shared_bytes = shape
        pointers = (ctypes.c_void_p * len(arguments))(*map(ctypes.addressof, arguments))
        self._call = (
            kernel.handle,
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
        )
        self._held = (kernel, stream, arguments, pointers)
