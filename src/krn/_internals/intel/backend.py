import ctypes
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from ...backends.compiling import Compiling
from ...backends.lowered import Lowered
from ...compiler.dtypes import BF16, Kind
from ...compiler.numerics import expressions
from ...compiler.plan import plan
from ...errors import CompileFailure, HardwareError, TargetError
from ...exceptions.program import PendingLaunch, ProgramErrors
from ...facts.targets import Intel, Target
from ...runtime.launcher import current_origin
from ...runtime.settings import current_settings
from ..card_launch import Addresses, CardLaunch
from ..dataclass import value
from ..il.llvm.dialect import SPIRV_TRIPLE
from ..jit import available
from . import level_zero as ze
from . import spirv

if TYPE_CHECKING:
    from ...compiler.ir import Kernel as IrKernel
    from ...frontend.geometry import Geometry
    from ...runtime.api import HostArgument, Stream

BUILD_FLAGS = "-cl-fp32-correctly-rounded-divide-sqrt"
BFLOAT = "SPV_KHR_bfloat16"
NO_BFLOAT = (
    f"LLVM's SPIR-V backend writes a bf16 value only with {BFLOAT}, which the Level Zero driver of this GPU does not "
    "take (and LLVM stops the process without it)",
    "convert the tensor to f32 or f16 before the launch, or run the kernel on a target that stores bf16",
)
NO_NARROW = (
    "LLVM's SPIR-V backend computes an integer below a byte in its whole byte, so a result would not wrap in its width",
    "compute in i8 or u8, or run the kernel on a target that has the type",
)


@value
class Program:
    """A kernel compiled to SPIR-V, independent of any device: each device builds it into a module of its own context
    (`LevelZeroDevice.load`)."""

    key: str
    spirv: bytes
    flags: str
    name: str
    kernel: IrKernel


class LevelZeroDevice(ABC):
    """An Intel GPU a Level Zero launch runs on: its context, and the kernel of each program built in it."""

    context: ze.Context

    @abstractmethod
    def load(self, program: Program) -> ze.Kernel:
        """The kernel of `program` in this GPU's context, built on the first call for its key and kept after."""


class LevelZeroStream(ABC):
    """A stream of an Intel GPU: the in-order queue its launches are appended to."""

    queue: ze.Queue

    @property
    @abstractmethod
    def device(self) -> LevelZeroDevice: ...


class IntelBackend(Compiling[Program]):
    """Prints each kernel in the SPIR-V dialect once per key, writes it as SPIR-V with LLVM's SPIR-V backend, and
    launches it through Level Zero on the in-order queue of whichever Intel GPU the stream belongs to."""

    family = Intel
    name = "intel"
    route = ("spirv", "LLVM's SPIR-V backend writes the printed text as SPIR-V, which the driver builds")

    def unavailable_reason(self) -> str | None:
        if not available():
            return "llvmlite is not installed, so the intel backend cannot compile kernels: install krn[intel]"
        try:
            gpus = ze.loader().gpus
        except HardwareError as error:
            return f"Level Zero cannot reach an Intel GPU: {error}"
        return None if gpus else "Level Zero lists no GPU on this machine"

    def _refuse(self, kernel: IrKernel, target: Target) -> None:
        bfloat = isinstance(target, Intel) and BFLOAT in target.spirv_extensions
        for found in expressions(kernel):
            dtype = found.dtype
            if not bfloat and BF16 in (dtype, dtype.part, dtype.lane):
                why, instead = NO_BFLOAT
            elif dtype.kind in (Kind.SINT, Kind.UINT) and 1 < dtype.bits < 8:
                why, instead = NO_NARROW
            else:
                continue
            raise TargetError(f"a {dtype} value in {kernel.name}", target.arch, why, instead, span=found.span)

    def _options(self, kernel: IrKernel, target: Target) -> tuple[str, ...]:
        """Correctly rounded f32 division and square root, as IEEE 754 asks and CUDA gives."""
        return (BUILD_FLAGS,)

    def _built(self, lowered: Lowered) -> Program:
        target = lowered.target
        if not isinstance(target, Intel):
            raise TypeError(f"the intel backend builds Intel targets, not {target.arch}")
        name = lowered.kernel.name
        binary = spirv.spirv(lowered.text, SPIRV_TRIPLE, target.spirv_extensions, name, target.arch)
        return Program(key=lowered.key, spirv=binary, flags=" ".join(lowered.options), name=name, kernel=lowered.kernel)

    def stage(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Encoded:
        program = self._program(lowered)
        native = self._loaded(_level_zero(stream).device, program, lowered.target)
        planned = plan(program.kernel, geometry, lowered.target)
        return Encoded(native, program.kernel, planned.grid, planned.threads, arguments)

    @staticmethod
    def _loaded(device: LevelZeroDevice, program: Program, target: Target) -> ze.Kernel:
        """The kernel of `program` on `device`, or the driver's refusal of its SPIR-V named with the build log."""
        try:
            return device.load(program)
        except ze.LevelZeroError as error:
            if error.status != ze.MODULE_BUILD_FAILURE:
                raise
            first = error.description.splitlines()[0] if error.description else str(error)
            raise CompileFailure(
                f"the Level Zero module of kernel {program.name}",
                target.arch,
                f"the driver refused the SPIR-V LLVM wrote: {first}",
                "keep the source by including source in debug.keep and report it with the build log",
                error.description,
            ) from error


class Encoded(CardLaunch):
    """A launch of a module's kernel through Level Zero, whose failures land in host memory the GPU writes."""

    def __init__(
        self,
        native: ze.Kernel,
        kernel: IrKernel,
        grid: tuple[int, int, int],
        threads: int,
        arguments: Sequence[HostArgument],
    ) -> None:
        super().__init__(kernel, grid, threads, arguments)
        self.native = native

    def appending(self, stream: Stream, addresses: Addresses) -> Callable[[], None]:
        return ze.Append(_level_zero(stream).queue, self.native, (self.threads, 1, 1), self.grid, addresses)

    def reporting(self, stream: Stream, errors: ProgramErrors) -> tuple[int, Callable[[], PendingLaunch]]:
        context, layout = _level_zero(stream).device.context, errors.buffer(current_settings().errors.capacity)
        address = context.host_memory(layout.nbytes)
        memory = np.ctypeslib.as_array((ctypes.c_uint8 * layout.nbytes).from_address(address))
        memory[:] = layout.zeros()
        return address, partial(
            PendingLaunch,
            errors=errors,
            memory=memory,
            origin=current_origin() or self.origin,
            release=partial(context.free, address),
            header=ctypes.c_uint64.from_address(address),
        )

    def rebound(self, arguments: Sequence[HostArgument]) -> Encoded:
        return Encoded(self.native, self.kernel, self.grid, self.threads, arguments)


def _level_zero(stream: Stream) -> LevelZeroStream:
    if not isinstance(stream, LevelZeroStream):
        raise TypeError(f"the intel backend launches on a Level Zero stream, not {type(stream).__name__}")
    return stream


backend = IntelBackend()
