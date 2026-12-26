from functools import cache, lru_cache

from cuda.bindings import driver as cu
from cuda.core import system

from ....constants import SPECIALIZATIONS
from ....hw.occupancy import Multiprocessor
from ..status import check
from .compiler import CoreCompiler
from .device import CoreDevice
from .kernel import CoreKernel
from .stream import CoreStream


@cache
def _initialize() -> None:
    """Initialize the driver once per process: it refuses context queries until then, and a device queries first."""
    check(cu.cuInit(0)[0], "cuInit")


class CUDACoreStack:
    """The stack's entry points over `cuda.core`, as class methods so a test puts a fake stack in their place."""

    @classmethod
    def compiler(cls, arch: str) -> CoreCompiler:
        """The compiler of NVVM IR for `arch`, such as `sm_89`."""
        return CoreCompiler(arch, _multiprocessor(arch))

    @classmethod
    def current_context(cls) -> int:
        """The handle of the context current on the calling thread, 0 for none."""
        status, context = cu.cuCtxGetCurrent()
        check(status, "cuCtxGetCurrent")
        return int(context)

    @classmethod
    def device(cls, ordinal: int) -> CoreDevice:
        """The NVIDIA device of `ordinal`, whose context is made current with its `set_current`."""
        return CoreDevice(ordinal)

    @classmethod
    def devices(cls) -> int:
        """The NVIDIA devices visible to this process."""
        return system.get_num_devices()

    @classmethod
    def initialize(cls) -> None:
        """Initialize the driver for this process. Every other call refuses until it has run, so it runs first."""
        _initialize()

    @classmethod
    def kernel(cls, cubin: bytes, name: str) -> CoreKernel:
        """The kernel `name` of a cubin, loaded into the current device's context."""
        return CoreKernel.from_cubin(cubin, name)

    @classmethod
    def stream(cls, handle: int) -> CoreStream:
        """The stream of a CUstream handle that another library owns: the stream krn created with this handle, or the
        wrapper of a foreign one."""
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
