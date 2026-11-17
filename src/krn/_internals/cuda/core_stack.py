"""The device stack the cuda-python backend reaches: the device count, the NVVM compiler for an architecture, the
kernels of a cubin and the streams of foreign handles.

This module imports no `cuda.core`, so a test subclasses the contract on any host. `CUDACoreStack` implements it over
`cuda.core` in its own module.
"""

from abc import ABC, abstractmethod

from .native_compiler import NativeCompiler
from .native_device import NativeDevice
from .native_kernel import NativeKernel
from .native_stream import NativeStream


class CoreStack(ABC):
    """The stack's entry points, as class methods so a test puts a fake stack in their place."""

    @classmethod
    @abstractmethod
    def initialize(cls) -> None:
        """Initialize the driver for this process. Every other call refuses until it has run, so it runs first."""

    @classmethod
    @abstractmethod
    def current_context(cls) -> int:
        """The handle of the context current on the calling thread, 0 for none."""

    @classmethod
    @abstractmethod
    def device(cls, ordinal: int) -> NativeDevice:
        """The NVIDIA device of `ordinal`, whose context is made current with its `set_current`."""

    @classmethod
    @abstractmethod
    def devices(cls) -> int:
        """The NVIDIA devices visible to this process."""

    @classmethod
    @abstractmethod
    def compiler(cls, arch: str) -> NativeCompiler:
        """The compiler of NVVM IR for `arch`, such as `sm_89`."""

    @classmethod
    @abstractmethod
    def kernel(cls, cubin: bytes, name: str) -> NativeKernel:
        """The kernel `name` of a cubin, loaded into the current device's context."""

    @classmethod
    @abstractmethod
    def stream(cls, handle: int) -> NativeStream:
        """The stream of a CUstream handle that another library owns."""
