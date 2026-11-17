"""A kernel launched on a CUDA stream, with the device buffers it was given held until the launch completes."""

import ctypes

from .buffer import DeviceBuffer
from .native_kernel import Argument, NativeKernel
from .stream import CUDAStream

type Parameter = DeviceBuffer | Argument


class CUDAKernel:
    """A kernel of a loaded module. A device buffer is passed as its address, and the stream holds the buffer until
    the launch completes; a scalar is passed by value as it is."""

    def __init__(self, native: NativeKernel) -> None:
        self.native = native

    def launch(
        self, stream: CUDAStream, grid: tuple[int, int, int], block: int, *parameters: Parameter, shared_bytes: int = 0
    ) -> None:
        """Queue one launch of a `grid` of blocks of `block` threads on `stream`, with `shared_bytes` of dynamic shared
        memory per block."""
        arguments = tuple(_by_value(parameter) for parameter in parameters)
        self.native.launch(stream.native, grid, block, shared_bytes, arguments)
        buffers = tuple(parameter for parameter in parameters if isinstance(parameter, DeviceBuffer))
        if buffers:
            stream.keep(*buffers)


def _by_value(parameter: Parameter) -> Argument:
    """The argument a launch passes: a buffer's address as a pointer, a scalar unchanged."""
    if isinstance(parameter, DeviceBuffer):
        return ctypes.c_uint64(parameter.address)
    return parameter
