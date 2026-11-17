"""The Metal backend: the AIR text that `krn._internals.nvvm` prints for an Apple target, linked into a metallib by
the Metal toolchain and run as a compute pipeline on an Apple GPU.

Each kernel parameter slot is one buffer index, in the order the printer declares the parameters: a pointer slot binds
the storage buffer of its tensor, and every other slot binds the packed bytes of its number. A kernel that can fail
takes its error buffer after its slots. The metallib is built once per lowered key, and each device loads its pipeline
on first use. The module imports on any machine: PyObjC's Metal is read only where it is installed.
"""

import struct
import tempfile
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .. import debug
from .._internals.air.toolchain import AssemblyError, metallib, route
from .._internals.artifacts import ArtifactIdentity, ArtifactStore
from .._internals.dataclass import value
from .._internals.nvvm.argument_block import BIND_LIMIT, BOUND, WORD
from .._internals.nvvm.kernel_printer import KernelPrinter
from .._internals.nvvm.printing import prints
from .._internals.passes import PASSES
from ..compiler import boundary
from ..compiler.admission import target_refusal
from ..compiler.ir import Breakpoint, ParamType, Slot, TensorType, slots
from ..compiler.numerics import check as check_numerics
from ..compiler.plan import plan
from ..compiler.validity import walk
from ..errors import CompileFailure, TargetError, first_message
from ..exceptions.program import PendingLaunch, ProgramErrors
from ..facts.targets import Apple, Target, all_targets
from ..profile.launches import marked
from ..runtime.cuda_launch import FORMATS, LaunchTensor, Number, Value, flatten
from ..runtime.launcher import current_origin
from ..runtime.settings import current_settings
from ..runtime.validate import mismatched_kind, stores_as
from .backend import Backend, refuse_cluster_launch, refuse_compile_level, refuse_compile_setting, refuse_other_arch
from .lanes import admit_lanes, value_of
from .lowered import Lowered, launch_digest
from .staged import Staged

try:
    import Metal
except ImportError:  # the apple extra is not installed: the backend reports it as unavailable
    Metal = None

if TYPE_CHECKING:
    from Metal import MTLBuffer, MTLCommandBuffer, MTLComputePipelineState, MTLLogState

    from ..compiler.ir import Kernel as IrKernel
    from ..frontend.geometry import Geometry
    from ..runtime.api import Device, Event, Graph, HostArgument, Stream

INLINE_BYTES = 4096  # the bytes `setBytes` copies into a command, which Metal documents as its bound
_BUILDS = tempfile.TemporaryDirectory(prefix="krn-metal-")  # this process's metallibs, removed when the process exits


@value
class Program:
    """A compiled kernel, independent of any device: its metallib, the function it names and whether it prints. Each
    device loads the library into its own pipeline cache (`MetalDevice.load`)."""

    key: str
    library: Path
    name: str
    kernel: IrKernel
    prints: bool


class PrintSink(ABC):
    """The printed lines of one launch: the log state its command buffer carries, the counter of the lines its lanes
    emitted, and the flush that writes the lines the device delivered to file descriptor 1."""

    @property
    @abstractmethod
    def log_state(self) -> MTLLogState:
        """The log state that receives the lines of the launch's command buffer as the device writes them."""

    @property
    @abstractmethod
    def counter(self) -> MTLBuffer:
        """The buffer whose first word counts every line the launch's lanes emitted, kept or not."""

    @abstractmethod
    def flush(self) -> None:
        """Write the delivered lines in arrival order, and report how many emitted lines were lost. Runs once the
        launch's command buffer has completed."""


@value
class Dispatch:
    """One compute dispatch of the kernel `name`: its pipeline, the buffer of each index in order, the argument block
    bound after them (empty when the kernel has none, or when the block is the last buffer), the buffers it reaches
    only through the block and so must be made resident, its grid of threadgroups with the threads of each, the shared
    bytes a threadgroup reserves, and the sink of its printed lines when it prints."""

    name: str
    pipeline: MTLComputePipelineState
    buffers: tuple[MTLBuffer, ...]
    block: bytes
    reached: tuple[MTLBuffer, ...]
    grid: tuple[int, int, int]
    threads: int
    shared_bytes: int
    sink: PrintSink | None


class MetalDevice(ABC):
    """An Apple GPU that a Metal launch runs on: its shared-storage buffers and the pipelines of its programs."""

    @abstractmethod
    def buffer(self, nbytes: int) -> MTLBuffer:
        """A buffer of `nbytes` in shared storage, which the CPU and the GPU both address."""

    @abstractmethod
    def load(self, program: Program) -> MTLComputePipelineState:
        """The compute pipeline of `program` on this device, built on the first call for its key and kept after."""

    @abstractmethod
    def print_sink(self, name: str) -> PrintSink:
        """The sink of one launch of kernel `name`, which collects the lines its command buffer prints."""

    @abstractmethod
    def capture[**P](self, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        """The graph of the launches `fn` makes on this device: they are recorded once and replayed as one command."""


class MetalStream(ABC):
    """A stream of an Apple GPU: its launches encode on the device's command queue in the order they are queued."""

    @abstractmethod
    def record(self) -> Event:
        """A marker after the work queued so far, which completes once that work has run."""

    @abstractmethod
    def launched(self, command: MTLCommandBuffer | None) -> Event:
        """The event of the launch just submitted as `command`: that command buffer, a marker when the launch queued
        no work, or a complete event while a graph captures, since a captured launch queues no work."""

    @abstractmethod
    def submit(self, dispatch: Dispatch) -> MTLCommandBuffer | None:
        """Encode `dispatch` as one compute command buffer on the device's queue, commit it and return it. While a
        graph captures, keep the dispatch for the graph instead and return None."""

    @abstractmethod
    def defer_print(self, flush: Callable[[], None]) -> None:
        """Queue the flush of a launch's printed lines, which runs when a marker after the launch settles."""


class MetalTensor(LaunchTensor, ABC):
    """A device tensor whose storage is one buffer. A launch binds the buffer to the tensor's pointer slot, and
    `producer` is the stream whose queued work last wrote it."""

    producer: MetalStream | None

    @property
    @abstractmethod
    def buffer(self) -> MTLBuffer:
        """The shared-storage buffer that holds the tensor's storage."""


class ErrorReadback:
    """The error buffer of one launch of a kernel that can fail: zeroed before the launch, and read in place once the
    launch's marker has completed, where a failure names the launch's origin."""

    def __init__(self, device: MetalDevice, errors: ProgramErrors) -> None:
        self.errors = errors
        self.layout = errors.buffer(current_settings().errors.capacity)
        self.buffer = device.buffer(self.layout.nbytes)
        self.memory = contents(self.buffer, self.layout.nbytes)
        self.memory[:] = self.layout.zeros()

    def pending(self) -> PendingLaunch:
        """The launch that reads this buffer; it holds the buffer until it has settled."""
        return PendingLaunch(errors=self.errors, memory=self.memory, origin=current_origin(), release=self.close)

    def close(self) -> None:
        """Let go of the buffer once its launch has settled."""
        del self.buffer


@value
class Encoded(Staged):
    """One launch as Metal takes it: its dispatch, None for an empty grid that queues no work, the positions of the
    arguments the kernel writes, and the error buffer read back after it, if the kernel can fail."""

    name: str
    arch: str
    dispatch: Dispatch | None
    written: tuple[int, ...]
    readback: ErrorReadback | None = None

    def _queue(self, stream: Stream, arguments: Sequence[HostArgument]) -> MTLCommandBuffer | None:
        """Commit the dispatch and hold the arguments.

        Returns the command buffer, None when nothing was committed."""
        command = None
        if (dispatch := self.dispatch) is not None:
            queue = _metal_stream(stream)
            with marked(self.name, self.arch, id(stream), lambda: 0):
                command = queue.submit(dispatch)
            if dispatch.sink is not None:
                queue.defer_print(dispatch.sink.flush)
            if self.readback is not None:
                stream.expect(self.readback.pending())
        stream.produced(arguments[index] for index in self.written)
        stream.keep_launch(self.name, tuple(arguments))
        return command

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        self._queue(stream, arguments)

    def submit(self, stream: Stream, arguments: Sequence[HostArgument]) -> Event:
        command = self._queue(stream, arguments)
        return _metal_stream(stream).launched(command)


class MetalBackend(Backend):
    """Lowers each kernel to AIR text once per key, links it into a metallib, and dispatches its pipeline on the stream
    of whichever Apple GPU the stream belongs to. Its state is the program of each key, which no device owns."""

    name = "metal"
    makes = frozenset({debug.Artifact.IR, debug.Artifact.SOURCE, debug.Artifact.METALLIB})
    source_suffix = "ll"  # the AIR text is LLVM IR

    def __init__(self) -> None:
        self._programs: dict[str, Program] = {}
        self._programs_lock = threading.Lock()

    def unavailable_reason(self) -> str | None:
        if Metal is None:
            return "pyobjc-framework-Metal is not installed, so no Apple GPU is reachable: install krn[apple]"
        if Metal.MTLCreateSystemDefaultDevice() is None:
            return "no Metal device is visible to this process"
        return None

    def targets(self) -> frozenset[Target]:
        return frozenset(target for target in all_targets() if isinstance(target, Apple))

    def admit(self, kernel: IrKernel, target: Target, geometry: Geometry) -> None:
        if (refusal := target_refusal(boundary.lower(kernel, target, PASSES).kernel, target)) is not None:
            raise refusal.error()
        check_numerics(kernel, target)
        refuse_cluster_launch(geometry, target, self.name)
        threads = plan(kernel, geometry, target).threads
        admit_lanes(kernel, threads, target)
        _refuse_breakpoints(kernel, target)
        KernelPrinter.module(kernel, threads)  # the printer refuses what it does not print yet, before compilation

    def lower(self, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        refuse_other_arch(kernel, target)
        threads = plan(kernel, geometry, target).threads
        module = KernelPrinter.module(kernel, threads, lineinfo=True)
        if module.dynamic_shared:
            raise TargetError(
                f"{module.dynamic_shared} bytes of dynamic shared memory for {kernel.name}",
                target.arch,
                "the Metal backend binds no dynamic threadgroup memory yet",
                "declare the shared arrays statically, so the printer sizes them in the text",
            )
        return Lowered(
            kernel=kernel,
            target=target,
            text=module.text(),
            threads=threads,
            digest=launch_digest(kernel),
            decisions=module.decisions,
        )

    def decisions(self, kernel: IrKernel, target: Target, geometry: Geometry) -> tuple[tuple[str, str, str], ...]:
        lowered = self.lower(kernel, target, geometry)
        return (
            ("route", "air", "the AIR text is assembled by metal-as and linked into a metallib by metallib"),
            (
                "threads",
                str(lowered.threads),
                "threads per threadgroup the text was printed for, 0 when no block size shapes it",
            ),
            *lowered.decisions,
        )

    def compile(self, lowered: Lowered) -> Lowered:
        self._program(lowered)
        return lowered

    def inspect(self, lowered: Lowered, kinds: frozenset[debug.Artifact]) -> dict[debug.Artifact, str | bytes]:
        """The linked metallib of the build the launch uses, as bytes, when `kinds` asks for it."""
        if debug.Artifact.METALLIB not in kinds:
            return {}
        return {debug.Artifact.METALLIB: self._program(lowered).library.read_bytes()}

    def launch(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Event:
        stream.admit(lowered.kernel.name, tuple(arguments))  # refused before enqueue once the stream is quarantined
        return self._encoded(lowered, arguments, geometry, stream).submit(stream, tuple(arguments))

    def stage(
        self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream
    ) -> Encoded | None:
        """The encoded launch of a kernel that reads nothing back.

        A kernel with an error buffer or printed lines takes a fresh buffer or sink each launch."""
        program = self._program(lowered)
        if program.kernel.errors is not None or program.prints:
            return None
        return self._encoded(lowered, arguments, geometry, stream)

    def _dispatch(
        self,
        lowered: Lowered,
        arguments: Sequence[HostArgument],
        geometry: Geometry,
        device: MetalDevice,
        readback: ErrorReadback | None,
    ) -> Dispatch | None:
        """The dispatch of one launch: the pipeline, the buffers and the argument block, and the grid.

        None for an empty grid: Metal rejects one, and an empty launch has no work to queue."""
        program = self._program(lowered)
        kernel, pipeline = program.kernel, device.load(program)
        planned = plan(kernel, geometry, lowered.target)
        x, y, z = planned.grid
        threads = planned.threads
        if threads > (limit := int(pipeline.maxTotalThreadsPerThreadgroup())):
            raise TargetError(
                f"a block of {threads} threads for `{kernel.name}`",
                lowered.target.arch,
                f"its compiled pipeline runs at most {limit} threads per block",
                f"launch with a block of at most {limit} threads, and cover the rest with more blocks",
            )
        if 0 in (x, y, z):
            return None
        sink = device.print_sink(kernel.name) if program.prints else None
        read = ([] if readback is None else [readback.buffer]) + ([] if sink is None else [sink.counter])
        bound, block, reached = Bindings(kernel.abi, arguments).addressed(device, read)
        return Dispatch(
            name=kernel.name,
            pipeline=pipeline,
            buffers=bound,
            block=block,
            reached=reached,
            grid=(x, y, z),
            threads=threads,
            shared_bytes=int(pipeline.staticThreadgroupMemoryLength()),
            sink=sink,
        )

    def _encoded(
        self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream
    ) -> Encoded:
        """The launch as Metal takes it: its dispatch, what it writes and what is read back after it."""
        program = self._program(lowered)
        kernel = program.kernel
        if not isinstance(stream, MetalStream) or not isinstance(stream.device, MetalDevice):
            raise TypeError(f"the metal backend launches on an Apple GPU stream, not {type(stream).__name__}")
        if (kernel.errors is not None or program.prints) and stream.capturing:
            raise TargetError(
                f"graph capture of {kernel.name}",
                lowered.target.arch,
                "its error buffer and printed lines are read back after the launch, and a graph has no marker to "
                "settle that read",
                "launch the kernel outside the graph, which settles its errors and prints at the next sync",
            )
        readback = None if kernel.errors is None else ErrorReadback(stream.device, kernel.errors)
        written = {path[0] for path in kernel.written} | {handle.name for handle in kernel.outputs}
        return Encoded(
            name=kernel.name,
            arch=lowered.target.arch,
            dispatch=self._dispatch(lowered, arguments, geometry, stream.device, readback),
            written=tuple(index for index, (name, _) in enumerate(kernel.abi) if name in written),
            readback=readback,
        )

    def graph[**P](self, device: Device, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        """The graph `fn` records on an Apple GPU: its launches are captured as dispatches and built into an indirect
        command buffer, which each replay executes with the arguments the graph was recorded with."""
        if not isinstance(device, MetalDevice):
            raise TypeError(f"the metal backend records graphs on an Apple GPU, not {type(device).__name__}")
        return device.capture(fn, *args, **kwargs)

    @staticmethod
    def _library(lowered: Lowered) -> Path:
        """The Metal library of a lowered kernel, from the cache directory when it holds one.

        The text names its AIR version and carries every semantic of the kernel, so with its route it is the library's
        whole identity, and a hit runs neither the assembler nor the linker (20 to 30 ms a kernel on the M4 Pro,
        2026-11-14). The store bounds the directory and replaces each file under its lock, so two processes that link
        one kernel never read half a file. A hit is copied into this process's build directory, so an eviction never
        removes a library this process may load again. With `cache.disk=False` the library lives with the process."""
        builds = Path(_BUILDS.name)
        directory = current_settings().cache.kept
        if directory is None:
            return metallib(lowered.text, builds)
        store = ArtifactStore(directory / "metal", suffix=".metallib", max_bytes=current_settings().cache.disk_bytes)
        identity = ArtifactIdentity(
            route=route(lowered.target.arch),
            flags=(),
            semantic="",
            source_digest=ArtifactIdentity.digest_of(lowered.text),
        )
        if (stored := store.load(identity)) is None:
            library = metallib(lowered.text, builds)
            store.save(identity, library.read_bytes(), {})
            return library
        library = builds / f"{identity.digest}.metallib"
        library.write_bytes(stored.payload)
        return library

    def _program(self, lowered: Lowered) -> Program:
        """The program of a lowered kernel, linked on the first call for its key and kept after."""
        with self._programs_lock:
            if (program := self._programs.get(lowered.key)) is None:
                refuse_compile_level(
                    "metal",
                    current_settings().compile.metal.opt,
                    lowered.target,
                    "metal-as and metallib take no optimization level (their help lists none)",
                )
                refuse_compile_setting(
                    "metal",
                    "std",
                    current_settings().compile.metal.std,
                    lowered.target,
                    "metal-as and metallib take no language standard",
                    "leave compile.metal.std unset",
                )
                refuse_compile_setting(
                    "metal",
                    "march",
                    current_settings().compile.metal.march,
                    lowered.target,
                    "metal-as and metallib take no target CPU or GPU name",
                    "leave compile.metal.march unset",
                )
                try:
                    library = self._library(lowered)
                except AssemblyError as error:
                    raise CompileFailure(
                        f"the Metal library of kernel {lowered.kernel.name}",
                        lowered.target.arch,
                        f"{error.tool} refused the printed AIR: {first_message(error.log)}",
                        "fix the construct the log names in the printed AIR, which KRN_DEBUG_KEEP=source saves",
                        error.log,
                    ) from error
                program = self._programs[lowered.key] = Program(
                    key=lowered.key,
                    library=library,
                    name=lowered.kernel.name,
                    kernel=lowered.kernel,
                    prints=prints(lowered.kernel),
                )
            return program


def _metal_stream(stream: Stream) -> MetalStream:
    if not isinstance(stream, MetalStream):
        raise TypeError(f"the metal backend launches on an Apple GPU stream, not {type(stream).__name__}")
    return stream


def _refuse_breakpoints(kernel: IrKernel, target: Target) -> None:
    """Refuse the first `breakpoint()` of a kernel, at its line: Metal has no device debugger to stop there."""
    for statement in walk(kernel.body):
        if isinstance(statement, Breakpoint):
            raise TargetError(
                f"breakpoint() in {kernel.name}",
                target.arch,
                "the Metal backend has no device debugger, so a device breakpoint would not stop",
                "remove the breakpoint, set PYTHONBREAKPOINT=0 to skip it, or debug the kernel with Xcode's GPU "
                "debugger for Metal",
                span=statement.span,
            )


class Bindings:
    """What the arguments of one launch bind, in the order the printer declares the kernel's parameter slots: the
    buffer of each pointer slot, and the word of each other slot. A tensor passes its buffer and its packed record. A
    struct and a number are flattened slot by slot."""

    @staticmethod
    def _packed(slot: Slot, number: Number) -> bytes:
        """One number as the kernel reads it, in a word of the argument block.

        It is the element type in little-endian form at the start of the word, or an int64 for a shape, stride or
        offset. A scalar type with no launch format is refused by name."""
        if slot.role != "scalar":
            return struct.pack("<q", int(number))
        if (fmt := FORMATS.get(slot.dtype)) is None:
            raise TargetError(
                f"a {slot.dtype} scalar argument",
                "the metal backend",
                f"the launch has no byte format for {slot.dtype}",
                "pass a scalar of a type with a launch format, such as f32 or i64, and convert it inside the kernel",
            )
        return struct.pack(f"<{fmt}", number).ljust(WORD, b"\0")

    def __init__(self, abi: Sequence[tuple[str, ParamType]], arguments: Sequence[HostArgument]) -> None:
        self.buffers: list[MTLBuffer] = []
        self.numbers: list[bytes] = []
        for (name, kind), argument in zip(abi, arguments, strict=True):
            if isinstance(kind, TensorType) and isinstance(argument, MetalTensor):
                self._tensor(name, kind, argument)
            else:
                self._flattened(name, kind, value_of(argument))

    def _flattened(self, name: str, kind: ParamType, part: Value) -> None:
        held = {tensor.pointer: tensor.buffer for tensor in tensors(part)}
        for slot, number in zip(slots(name, kind), flatten(name, kind, part), strict=True):
            if slot.role == "ptr":
                self.buffers.append(held[int(number)])
            else:
                self.numbers.append(self._packed(slot, number))

    def _tensor(self, name: str, kind: TensorType, tensor: MetalTensor) -> None:
        if not stores_as(kind.dtype, tensor.element) or len(tensor.view.shape) != kind.rank:
            raise mismatched_kind(name, kind, str(tensor.element), tensor.view.shape)
        self.buffers.append(tensor.buffer)
        self.numbers.append(tensor.record)

    def addressed(
        self, device: MetalDevice, read: Sequence[MTLBuffer]
    ) -> tuple[tuple[MTLBuffer, ...], bytes, tuple[MTLBuffer, ...]]:
        """The buffers a dispatch binds, its argument block, and the buffers it reaches through the block.

        `read` are the buffers read back after the launch, bound after the arguments'. The first `BOUND` buffers are
        bound as they are. After them comes the block, as the kernel reads it (`nvvm.argument_block`): the words of the
        numbers, then the GPU address of each later buffer. A block past the bytes Metal copies inline is the last
        buffer instead. A dispatch with no number and at most `BIND_LIMIT` buffers has no block."""
        buffers = (*self.buffers, *read)
        if not self.numbers and len(buffers) <= BIND_LIMIT:
            return buffers, b"", ()
        reached = buffers[BOUND:]
        block = b"".join((*self.numbers, *(struct.pack("<Q", buffer.gpuAddress()) for buffer in reached)))
        if len(block) <= INLINE_BYTES:
            return buffers[:BOUND], block, reached
        held = device.buffer(len(block))
        contents(held, len(block))[:] = np.frombuffer(block, dtype=np.uint8)
        return (*buffers[:BOUND], held), b"", reached


def tensors(part: Value) -> Iterator[MetalTensor]:
    """The device tensors a launch value passes: itself, or those among a struct's fields."""
    match part:
        case MetalTensor():
            yield part
        case Mapping():
            yield from (tensor for field in part.values() for tensor in tensors(field))


def contents(buffer: MTLBuffer, nbytes: int) -> np.ndarray:
    """The first `nbytes` of a shared buffer, as a writable view of the memory the GPU reads and writes."""
    return np.frombuffer(buffer.contents().as_buffer(nbytes), dtype=np.uint8)


metal = MetalBackend()
