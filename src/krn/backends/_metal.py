"""The Metal backend: the AIR text that `krn._internals.nvvm` prints for an Apple target, linked into a metallib by
the Metal toolchain and run as a compute pipeline on an Apple GPU.

Each kernel parameter slot is one buffer index, in the order the printer declares the parameters: a pointer slot binds
the storage buffer of its tensor, and every other slot binds the packed bytes of its number. A kernel that can fail
takes its error buffer after its slots. The metallib is built once per lowered key, and each device loads its pipeline
on first use. The module imports on any machine: PyObjC's Metal is read only where it is installed.
"""

import itertools
import struct
import tempfile
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .. import debug
from .._devices.allocation import Allocation
from .._internals.air.toolchain import AssemblyError, metallib, route
from .._internals.artifacts import ArtifactIdentity, ArtifactStore
from .._internals.dataclass import value
from .._internals.launch import il_path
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
from ..frontend.memory import SupportsDLPack
from ..profile import launches
from ..profile.launches import marked
from ..runtime.cuda_launch import FORMATS, LaunchTensor, Number, Value, flatten
from ..runtime.launcher import current_origin
from ..runtime.permission import Permission
from ..runtime.settings import current_settings
from ..runtime.shared_pool import SharedBufferPool
from ..runtime.storage import TensorStorage
from ..runtime.validate import mismatched_kind, stores_as
from .backend import Backend, refuse_cluster_launch, refuse_compile_level, refuse_compile_setting, refuse_other_arch
from .lanes import admit_lanes, value_of
from .lowered import Lowered, launch_digest
from .prepared import Prepared
from .staged import Staged

try:
    import Metal
except ImportError:  # the apple extra is not installed: the backend reports it as unavailable
    Metal = None

if TYPE_CHECKING:
    from Metal import MTLBuffer, MTLCommandBuffer, MTLComputePipelineState, MTLLogState, MTLSize

    from .._internals.il import Kernel as IlKernel
    from .._internals.nvvm.module import Module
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

    @cached_property
    def sizes(self) -> tuple[MTLSize, MTLSize]:
        """The grid of threadgroups and the threads of each, as the encoder's dispatch takes them."""
        assert Metal is not None  # a dispatch is made only where Metal is installed
        return Metal.MTLSizeMake(*self.grid), Metal.MTLSizeMake(self.threads, 1, 1)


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

    @cached_property
    def error_buffers(self) -> SharedBufferPool[MTLBuffer]:
        """The idle error buffers of this device's launches, by size, so a launch that can fail allocates none."""
        return SharedBufferPool(self.buffer)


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


_TOKENS = itertools.count(1)  # the pointer token of each tensor, which a launch record names its storage by


class MetalStorage(TensorStorage):
    """The record that a tensor and each view of it share: the pointer token that names the buffer in a launch record,
    the stream whose queued work last wrote it, and for an imported array the producer and its array, which keep the
    memory a no-copy buffer shares alive."""

    def __init__(self, allocation: Allocation, permission: Permission | None = None) -> None:
        super().__init__(allocation, permission)
        self.token = next(_TOKENS)
        self.producer: MetalStream | None = None
        self.held: tuple[SupportsDLPack, np.ndarray] | None = None


class MetalTensor(LaunchTensor):
    """A device tensor whose storage is one shared-storage buffer, `_buffer`, which a launch binds to the tensor's
    pointer slot, and whose `_storage` record every view of it shares."""

    _buffer: MTLBuffer
    _storage: MetalStorage

    @property
    def buffer(self) -> MTLBuffer:
        return self._buffer

    @property
    def pointer(self) -> int:
        """A token that names this tensor's storage in a launch record.

        The kernel reads the buffer itself, bound to the pointer slot, so no address is needed."""
        return self._storage.token

    @property
    def producer(self) -> MetalStream | None:
        """The stream whose queued work last wrote this storage, which every view of it shares."""
        return self._storage.producer

    @producer.setter
    def producer(self, stream: MetalStream | None) -> None:
        self._storage.producer = stream


class ErrorReadback:
    """The error buffer of one launch of a kernel that can fail: zeroed before the launch, and read in place once the
    launch's marker has completed, where a failure names the launch's origin."""

    def __init__(self, device: MetalDevice, errors: ProgramErrors) -> None:
        self.errors = errors
        self.layout = errors.buffer(current_settings().errors.capacity)
        self.pool = device.error_buffers
        self.buffer = self.pool.lease(self.layout.nbytes)
        self.memory = contents(self.buffer, self.layout.nbytes)
        self.memory[:] = self.layout.zeros()

    def pending(self) -> PendingLaunch:
        """The launch that reads this buffer; it holds the buffer until it has settled."""
        return PendingLaunch(errors=self.errors, memory=self.memory, origin=current_origin(), release=self.close)

    def close(self) -> None:
        """Give the buffer back to the pool once its launch has settled."""
        self.pool.give(self.layout.nbytes, self.buffer)
        del self.buffer


@value
class Encoded(Staged):
    """One launch as Metal takes it: its dispatch, None for an empty grid that queues no work, the positions of the
    arguments the kernel writes, and the errors of a kernel that can fail, whose each start binds a fresh error buffer
    in place of the one the dispatch was encoded with."""

    name: str
    arch: str
    dispatch: Dispatch | None
    written: tuple[int, ...]
    device: MetalDevice | None = None  # the GPU whose buffers the dispatch binds, which a rebound launch binds again
    abi: tuple[tuple[str, ParamType], ...] = ()  # the parameters, which a rebound launch encodes again
    errors: ProgramErrors | None = None

    def _queue(self, stream: Stream, arguments: Sequence[HostArgument]) -> MTLCommandBuffer | None:
        """Commit the dispatch and hold the arguments.

        Returns the command buffer, None when nothing was committed."""
        command = None
        if (dispatch := self.dispatch) is not None:
            queue = _metal_stream(stream)
            readback = None if self.errors is None or self.device is None else ErrorReadback(self.device, self.errors)
            if readback is not None:
                dispatch = self._reading(dispatch, readback.buffer, arguments)
            with marked(self.name, self.arch, id(stream), lambda: 0):
                command = queue.submit(dispatch)
            if dispatch.sink is not None:
                queue.defer_print(dispatch.sink.flush)
            if readback is not None:
                stream.expect(readback.pending())
        stream.produced(arguments[index] for index in self.written)
        stream.keep_launch(self.name, tuple(arguments))
        return command

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        self._queue(stream, arguments)

    def submit(self, stream: Stream, arguments: Sequence[HostArgument]) -> Event:
        command = self._queue(stream, arguments)
        return _metal_stream(stream).launched(command)

    def prepare(self) -> Prepared:
        return PreparedDispatch(self)

    def rebound(self, arguments: Sequence[HostArgument]) -> Encoded:
        """The launch encoded for `arguments`, tensors of the views it was encoded for: their records are the same
        words, so a dispatch whose every buffer is bound directly takes the new tensors' buffers in their place."""
        if self.dispatch is None or self.device is None:  # an empty grid binds nothing
            return self
        dispatch = self.dispatch
        held = [argument.buffer for argument in arguments if isinstance(argument, MetalTensor)]
        kept = dispatch.buffers[len(held) :]  # the error buffer and the print counter, which each start replaces
        if not dispatch.reached and len(kept) == (self.errors is not None) + (dispatch.sink is not None):
            return replace(self, dispatch=replace(dispatch, buffers=(*held, *kept)))
        read = _placeholder(self.device, self.errors)
        bound, block, reached = Bindings(self.abi, arguments).addressed(self.device, read)
        return replace(self, dispatch=replace(self.dispatch, buffers=bound, block=block, reached=reached))

    def _reading(self, dispatch: Dispatch, buffer: MTLBuffer, arguments: Sequence[HostArgument]) -> Dispatch:
        """The dispatch with `buffer` as its error buffer: the last buffer it binds, or the last address of its inline
        block. A block too long to pass inline is a buffer every start of the launch shares, and a kernel that prints
        binds its counter after the error buffer, so either is addressed anew."""
        if dispatch.sink is None and not dispatch.reached:
            return replace(dispatch, buffers=(*dispatch.buffers[:-1], buffer))
        if dispatch.sink is None and dispatch.block:
            address = struct.pack("<Q", buffer.gpuAddress())
            return replace(
                dispatch, block=dispatch.block[: -len(address)] + address, reached=(*dispatch.reached[:-1], buffer)
            )
        assert self.device is not None  # a dispatch is encoded on a device
        read = [buffer] if dispatch.sink is None else [buffer, dispatch.sink.counter]
        bound, block, reached = Bindings(self.abi, arguments).addressed(self.device, read)
        return replace(dispatch, buffers=bound, block=block, reached=reached)


class PreparedDispatch(Prepared):
    """A Metal launch queued for other tensors of the same views by binding their buffers in place of the encoded ones,
    which a command buffer takes by value, so the launch it was prepared from is never written."""

    def __init__(self, encoded: Encoded) -> None:
        super().__init__(encoded.errors)
        self._encoded = encoded

    def pin(self, stream: Stream, arguments: Sequence[HostArgument]) -> PinnedDispatch | None:
        """The launch held to `arguments` on `stream`: its dispatch bound to their buffers once.

        None for a launch that takes a fresh error buffer each start, prints or queues no work."""
        encoded = self._encoded.rebound(arguments)
        if encoded.errors is not None or (dispatch := encoded.dispatch) is None or dispatch.sink is not None:
            return None
        return PinnedDispatch(dispatch, stream, encoded, self)

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        self._encoded.rebound(arguments).start(stream, arguments)


class PinnedDispatch:
    """A prepared Metal launch held to one call's tensors on one stream (`PreparedDispatch.pin`).

    Each call appends its one dispatch to the stream's work, makes the stream the producer of what the kernel writes
    and holds the tensors until the launch completes, as a start does. While a profiling session collects launches it
    starts the prepared launch instead, in its span."""

    __slots__ = ("_dispatch", "_name", "_prepared", "_stream", "_written")

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        if launches.session is not None:
            self._prepared.start(self._stream, arguments)
            return
        _metal_stream(self._stream).submit(self._dispatch)
        self._stream.produced(map(arguments.__getitem__, self._written))
        self._stream.keep_launch(self._name, arguments)

    def __init__(self, dispatch: Dispatch, stream: Stream, encoded: Encoded, prepared: Prepared) -> None:
        self._dispatch, self._stream, self._prepared = dispatch, stream, prepared
        self._name, self._written = encoded.name, encoded.written


def _placeholder(device: MetalDevice, errors: ProgramErrors | None) -> list[MTLBuffer]:
    """The error buffer a launch that can fail is encoded with, which each start replaces by its own: one of the
    pool's, given back at once."""
    if errors is None:
        return []
    nbytes = errors.buffer(current_settings().errors.capacity).nbytes
    buffer = device.error_buffers.lease(nbytes)
    device.error_buffers.give(nbytes, buffer)
    return [buffer]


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

    def lower(self, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        return self._lowered(
            kernel, target, geometry, lambda threads: KernelPrinter.module(kernel, threads, lineinfo=True)
        )

    def lower_legal(self, legal: IlKernel, kernel: IrKernel, target: Target, geometry: Geometry) -> Lowered:
        return self._lowered(
            kernel, target, geometry, lambda threads: il_path.printed(legal, target, threads, lineinfo=True)
        )

    def _lowered(
        self, kernel: IrKernel, target: Target, geometry: Geometry, printed: Callable[[int], Module]
    ) -> Lowered:
        """The lowered kernel of the module `printed` gives for the threads of this launch."""
        refuse_other_arch(kernel, target)
        threads = plan(kernel, geometry, target).threads
        module = printed(threads)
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

    def decisions(self, lowered: Lowered) -> tuple[tuple[str, str, str], ...]:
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
        """The encoded launch of a kernel that prints nothing: a kernel that prints takes a fresh sink each launch, and
        one that can fail is kept encoded, each start binding its own error buffer."""
        program = self._program(lowered)
        if program.prints:
            return None
        return self._encoded(lowered, arguments, geometry, stream)

    def _dispatch(
        self,
        lowered: Lowered,
        arguments: Sequence[HostArgument],
        geometry: Geometry,
        device: MetalDevice,
        read: Sequence[MTLBuffer],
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
        read = [*read, *([] if sink is None else [sink.counter])]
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
        written = {path[0] for path in kernel.written} | {handle.name for handle in kernel.outputs}
        return Encoded(
            name=kernel.name,
            arch=lowered.target.arch,
            dispatch=self._dispatch(
                lowered, arguments, geometry, stream.device, _placeholder(stream.device, kernel.errors)
            ),
            written=tuple(index for index, (name, _) in enumerate(kernel.abi) if name in written),
            device=stream.device,
            abi=kernel.abi,
            errors=kernel.errors,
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
