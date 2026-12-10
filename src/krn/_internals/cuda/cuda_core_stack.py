from functools import cache, lru_cache

from cuda.bindings import driver as cu
from cuda.core import system

from ..budget import SPECIALIZATIONS
from .core_compiler import CoreCompiler
from .core_device import CoreDevice
from .core_kernel import CoreKernel
from .core_stack import CoreStack
from .core_stream import CoreStream
from .multiprocessor import Multiprocessor
from .native_compiler import NativeCompiler
from .native_device import NativeDevice
from .native_kernel import NativeKernel
from .native_stream import NativeStream
from .status import check


@cache
def _initialize() -> None:
    """Initialize the driver once per process: it refuses context queries until then, and a device queries first."""
    check(cu.cuInit(0)[0], "cuInit")


class CUDACoreStack(CoreStack):
    """`CoreStack` over `cuda.core`."""

    @classmethod
    def initialize(cls) -> None:
        _initialize()

    @classmethod
    def current_context(cls) -> int:
        status, context = cu.cuCtxGetCurrent()
        check(status, "cuCtxGetCurrent")
        return int(context)

    @classmethod
    def device(cls, ordinal: int) -> NativeDevice:
        return CoreDevice(ordinal)

    @classmethod
    def devices(cls) -> int:
        return system.get_num_devices()

    @classmethod
    def compiler(cls, arch: str) -> NativeCompiler:
        return CoreCompiler(arch, _multiprocessor(arch))

    @classmethod
    def kernel(cls, cubin: bytes, name: str) -> NativeKernel:
        return CoreKernel.from_cubin(cubin, name)

    @classmethod
    def stream(cls, handle: int) -> NativeStream:
        """The stream krn created with this handle, or the wrapper of a foreign one."""
        if (owned := CoreStream.owned(handle)) is not None:
            return owned
        return _foreign_stream(handle)


@cache
def _multiprocessor(arch: str) -> Multiprocessor | None:
    """What a multiprocessor of the first visible card of `arch` holds, None where none is visible."""
    capability = int(arch.removeprefix("sm_").removesuffix("a"))
    for ordinal in range(system.get_num_devices()):
        device = CoreDevice(ordinal)
        major, minor = device.compute_capability
        if 10 * major + minor == capability:
            return device.multiprocessor
    return None


@lru_cache(maxsize=SPECIALIZATIONS)
def _foreign_stream(handle: int) -> CoreStream:
    """The wrapper of a foreign CUstream. `cuda.core` keeps only the handle in it, so one wrapper serves every launch on
    the stream instead of a new one per launch."""
    return CoreStream.from_handle(handle)
