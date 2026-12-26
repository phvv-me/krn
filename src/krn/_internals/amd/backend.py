from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING

from ... import debug
from ...backends.backend import Backend
from ...backends.compiling import Compiling
from ...backends.lowered import Lowered
from ...compiler.plan import plan
from ...errors import TargetError
from ...facts.targets import AMD, Target
from ...runtime.launcher import current_origin
from .. import jit
from ..card_launch import Addresses, CardLaunch
from ..dataclass import value
from .compiler import assembly, code_object, comgr
from .failure import FailureBuffers
from .hip import HIPError, hip

if TYPE_CHECKING:
    from ...compiler.ir import Kernel as IrKernel
    from ...exceptions.program import PendingLaunch, ProgramErrors
    from ...frontend.geometry import Geometry
    from ...runtime.api import HostArgument, Stream


@value
class Program:
    """A lowered kernel's HSA code object, which each device loads once (`Queue.function`)."""

    key: str
    image: bytes
    kernel: IrKernel


class Queue(ABC):
    """A HIP stream as a launch reads it: its handle, and what its device keeps for launches, the failure buffers and
    the function of a program it has loaded."""

    @property
    @abstractmethod
    def failures(self) -> FailureBuffers: ...

    @property
    @abstractmethod
    def handle(self) -> int: ...

    @property
    @abstractmethod
    def ordinal(self) -> int: ...

    @abstractmethod
    def function(self, program: Program) -> int:
        """The kernel of `program` on this stream's device, loaded on the first call for its key."""


class AMDBackend(Compiling[Program]):
    """Prints the legal IL as AMDGPU LLVM IR, which llvmlite optimizes and compiles and COMGR links into a code object,
    and launches it through HIP's runtime: llvmlite, COMGR and HIP, each reached without C."""

    family = AMD
    makes = Backend.makes | {debug.Artifact.ASSEMBLY}
    name = "amd"
    route = ("amdgpu", "the AMDGPU LLVM IR is compiled by llvmlite at O3 and linked by COMGR")

    def unavailable_reason(self) -> str | None:
        if not jit.available():
            return "llvmlite is not installed, so the amd backend cannot compile kernels: install krn[amd]"
        try:
            comgr()
            count = hip().count()
        except (TargetError, HIPError) as error:
            return str(error)
        return None if count else "no AMD device is visible to this process"

    def _refuse(self, kernel: IrKernel, target: Target) -> None:
        if kernel.cooperative:
            raise TargetError(
                f"{kernel.name}, a kernel that synchronizes its whole grid",
                target.arch,
                "the amd backend has no cooperative launch yet, so its blocks would not all be resident",
                "split the kernel at the grid barrier into two launches",
            )

    def _built(self, lowered: Lowered) -> Program:
        return Program(key=lowered.key, image=code_object(lowered.text, lowered.target.arch), kernel=lowered.kernel)

    def inspect(self, lowered: Lowered, kinds: frozenset[debug.Artifact]) -> dict[debug.Artifact, str | bytes]:
        if debug.Artifact.ASSEMBLY not in kinds:
            return {}
        return {debug.Artifact.ASSEMBLY: assembly(lowered.text, lowered.target.arch)}

    def stage(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Encoded:
        kernel = lowered.kernel
        planned = plan(kernel, geometry, lowered.target)
        return Encoded(self._program(lowered), planned.grid, planned.threads, arguments)


class Encoded(CardLaunch):
    """A launch of a code object's function through HIP."""

    def __init__(
        self, program: Program, grid: tuple[int, int, int], threads: int, arguments: Sequence[HostArgument]
    ) -> None:
        super().__init__(program.kernel, grid, threads, arguments)
        self.program = program

    def appending(self, stream: Stream, addresses: Addresses) -> Callable[[], None]:
        queue, block = _queue(stream), (self.threads, 1, 1)
        function = queue.function(self.program)
        return partial(hip().launch, queue.ordinal, function, self.grid, block, 0, queue.handle, addresses)

    def reporting(self, stream: Stream, errors: ProgramErrors) -> tuple[int, Callable[[], PendingLaunch]]:
        queue = _queue(stream)
        buffer = queue.failures.lease(errors, queue.handle)
        origin = current_origin() or self.origin
        return buffer.address.value, partial(queue.failures.read, buffer, errors, origin, queue.handle)

    def rebound(self, arguments: Sequence[HostArgument]) -> Encoded:
        return Encoded(self.program, self.grid, self.threads, arguments)


def _queue(stream: Stream) -> Queue:
    if not isinstance(stream, Queue):
        raise TypeError(f"the amd backend launches on a HIP stream, not {type(stream).__name__}")
    return stream


backend = AMDBackend()
