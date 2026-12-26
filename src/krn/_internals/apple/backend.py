import ctypes
import itertools
import struct
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cached_property, partial
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ... import debug
from ..._devices.allocation import Allocation
from ...backends.backend import Backend, refuse_compile_level, refuse_compile_setting
from ...backends.compiling import Compiling
from ...backends.lowered import Lowered
from ...backends.pinned import DirectBuffers, Pinned
from ...backends.prepared import Prepared
from ...backends.staged import Staged
from ...compiler.ir import ParamType, Print, Slot, TensorType, slots
from ...compiler.plan import plan
from ...compiler.validity import walk
from ...errors import CompileFailure, TargetError, first_message
from ...exceptions.program import PendingLaunch, ProgramErrors
from ...facts.targets import Apple
from ...profile import launches
from ...profile.launches import marked
from ...runtime.api import Stream
from ...runtime.launch_arguments import FORMATS, LaunchTensor, Number, Value, flatten, tensors_of, value_of
from ...runtime.launcher import current_origin
from ...runtime.permission import OWNED, Permission
from ...runtime.settings import current_settings
from ...runtime.shared_pool import SharedBufferPool
from ...runtime.storage import TensorStorage
from ...runtime.validate import mismatched_kind, stores_as
from .. import jit
from ..artifacts import ArtifactIdentity, ArtifactStore
from ..dataclass import value
from ..il.llvm.argument_block import BIND_LIMIT, BOUND, WORD
from .constants import ASSEMBLER
from .encoder import HEADER, address, record
from .toolchain import AssemblyError, metallib, route

try:
    import Metal
except ImportError:
    Metal = None

if TYPE_CHECKING:
    from Metal import MTLBuffer, MTLCommandBuffer, MTLComputePipelineState, MTLLogState

    from ...compiler.ir import Kernel as IrKernel
    from ...frontend.geometry import Geometry
    from ...runtime.api import Device, Event, Graph, HostArgument

HELD_READBACKS = 1 << 10
INLINE_BYTES = 4096
_BUILDS = tempfile.TemporaryDirectory(prefix="krn-metal-")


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
    def record(self) -> bytes:
        """The dispatch as the compiled loop encodes it, whose objects this dispatch keeps alive."""
        return record(self.pipeline, self.buffers, self.reached, self.block, self.grid, self.threads)

    def binding(self, buffers: tuple[MTLBuffer, ...]) -> Dispatch:
        """This dispatch with `buffers` bound in place of its own, at the least cost, for a held call's launches."""
        made = object.__new__(Dispatch)
        vars(made).update(vars(self), buffers=buffers)
        vars(made).pop("record", None)
        return made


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

    @cached_property
    def spare(self) -> MTLBuffer:
        """A buffer a launch kept past its arguments binds in place of theirs (`Encoded.released`)."""
        return self.buffer(16)


class MetalStream(Stream):
    """A stream of an Apple GPU: its launches encode on the device's command queue in the order they are queued."""

    @abstractmethod
    def launched(self) -> Event:
        """The event of the launch just submitted: the command buffer that holds it, or a complete event while a graph
        captures, since a captured launch queues no work."""

    @abstractmethod
    def submit(self, dispatch: Dispatch) -> None:
        """Queue `dispatch` after the work so far, or keep it for the graph while one captures."""

    @abstractmethod
    def encode(self, work: Callable[[MTLCommandBuffer], MTLCommandBuffer | None]) -> MTLCommandBuffer:
        """Commit a command buffer that `work` encodes, after the work queued so far: a vendor kernel opens encoders
        of its own, so it takes a command buffer no launch is encoding into. `work` returns the buffer to commit when
        the vendor committed the given one and went on in another (an MPSGraph does), else None."""

    @abstractmethod
    def encode_open(self, work: Callable[[MTLCommandBuffer], None]) -> MTLCommandBuffer:
        """Encode `work` into the device's open command buffer, which the launches before and after share, and return
        it; it is committed with them. For a vendor kernel that encodes on the buffer it is given and does not commit it
        (MPS's matrix multiplication); one that goes on in another buffer takes `encode`."""

    @abstractmethod
    def flush(self) -> None:
        """Commit the device's open command buffer, so the work in it starts now and not at the next wait."""

    @abstractmethod
    def holds(self, arguments: Sequence[HostArgument]) -> tuple[int, ...]:
        """The places of the arguments a launch must hold, since its command buffer does not keep them."""

    @abstractmethod
    def repeat(
        self,
        launch: PinnedDispatch,
        record: bytes | None,
        arguments: tuple[HostArgument, ...],
        pending: PendingLaunch | None = None,
    ) -> bool:
        """Queue a pinned launch from its words, with the failure a marker after it reads.

        False for a launch that must go the general way: one without words, or any while a graph captures or a profiler
        times each launch alone."""

    @abstractmethod
    def storages(self, arguments: Sequence[HostArgument], places: Sequence[int]) -> list[MetalStorage]:
        """The storage of each argument at `places`, which are tensors of the device."""

    @abstractmethod
    def defer_print(self, flush: Callable[[], None]) -> None:
        """Queue the flush of a launch's printed lines, which runs when a marker after the launch settles."""


_TOKENS = itertools.count(1)


class MetalStorage(TensorStorage):
    """One shared-storage buffer, whose `address` is a token that names it in a launch record.

    `handle` is the address of the buffer object, which names it to the encoder. `pooled` says that the device's pool
    takes the buffer back, so a launch need not hold the tensor."""

    pooled: ClassVar[bool] = False

    def __init__(self, allocation: Allocation, buffer: MTLBuffer, permission: Permission = OWNED) -> None:
        super().__init__(allocation, next(_TOKENS), permission)
        self.buffer, self.handle = buffer, address(buffer)


class MetalTensor(LaunchTensor[MetalStorage]):
    """A device tensor whose storage is one shared-storage buffer, which a launch binds to its pointer slot."""

    @property
    def buffer(self) -> MTLBuffer:
        return self._storage.buffer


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
        self.header = ctypes.c_uint64.from_address(self.memory.ctypes.data)

    def pending(self, release: Callable[[], None] | None = None) -> PendingLaunch:
        """The launch that reads this buffer.

        It holds the buffer until it has settled, then gives it to the pool unless `release` takes it."""
        return PendingLaunch(
            errors=self.errors,
            memory=self.memory,
            origin=current_origin(),
            release=self.close if release is None else release,
            header=self.header,
        )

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
    device: MetalDevice | None = None
    abi: tuple[tuple[str, ParamType], ...] = ()
    errors: ProgramErrors | None = None

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        if (dispatch := self.dispatch) is not None:
            queue = _metal_stream(stream)
            readback = None if self.errors is None or self.device is None else ErrorReadback(self.device, self.errors)
            if readback is not None:
                dispatch = self._reading(dispatch, readback.buffer, arguments)
            with marked(self.name, self.arch, id(stream), lambda: 0):
                queue.submit(dispatch)
            if dispatch.sink is not None:
                queue.defer_print(dispatch.sink.flush)
            if readback is not None:
                stream.expect(readback.pending())
        stream.produced(arguments[index] for index in self.written)
        stream.keep_launch(self.name, tuple(arguments))

    def submit(self, stream: Stream, arguments: Sequence[HostArgument]) -> Event:
        self.start(stream, arguments)
        return _metal_stream(stream).launched()

    def prepare(self) -> Prepared:
        return PreparedDispatch(self)

    def bound(self, arguments: Sequence[HostArgument]) -> Dispatch | None:
        """The dispatch for `arguments`, tensors of the views it was encoded for, or None for no dispatch.

        Their records are the same words, so a dispatch whose every buffer is bound directly takes the new tensors'
        buffers in their place.
        """
        if (dispatch := self.dispatch) is None or self.device is None:
            return None
        held = [argument.buffer for argument in arguments if isinstance(argument, MetalTensor)]
        kept = dispatch.buffers[len(held) :]
        if not dispatch.reached and len(kept) == (self.errors is not None) + (dispatch.sink is not None):
            return dispatch.binding((*held, *kept))
        read = _placeholder(self.device, self.errors)
        buffers, block, reached = Bindings(self.abi, arguments).addressed(self.device, read)
        return replace(dispatch, buffers=buffers, block=block, reached=reached)

    def rebound(self, arguments: Sequence[HostArgument]) -> Encoded:
        """The launch encoded for `arguments`, tensors of the views it was encoded for (`bound`)."""
        return self if (dispatch := self.bound(arguments)) is None else replace(self, dispatch=dispatch)

    def released(self) -> Encoded:
        """The launch with the device's spare buffer in place of each buffer of its arguments.

        The error and print buffers it binds last stay. A launch kept for its layouts held the buffers of tensors long
        dropped: a transposed 3D convolution of six batch sizes kept 11 GB on an M5 Ultra (2026-12-21)."""
        if (dispatch := self.dispatch) is None or self.device is None:
            return self
        spare = self.device.spare
        own = max(0, len(dispatch.buffers) - (self.errors is not None) - (dispatch.sink is not None))
        buffers = (*(spare for _ in range(own)), *dispatch.buffers[own:])
        reached = tuple(spare for _ in dispatch.reached)
        return replace(self, dispatch=replace(dispatch, buffers=buffers, reached=reached))

    def _reading(self, dispatch: Dispatch, buffer: MTLBuffer, arguments: Sequence[HostArgument]) -> Dispatch:
        """The dispatch with `buffer` as its error buffer: the last buffer it binds, or the last address of its inline
        block."""
        if dispatch.sink is None and not dispatch.reached:
            return dispatch.binding((*dispatch.buffers[:-1], buffer))
        if dispatch.sink is None and dispatch.block:
            address = struct.pack("<Q", buffer.gpuAddress())
            return replace(
                dispatch, block=dispatch.block[: -len(address)] + address, reached=(*dispatch.reached[:-1], buffer)
            )
        assert self.device is not None
        read = [buffer] if dispatch.sink is None else [buffer, dispatch.sink.counter]
        bound, block, reached = Bindings(self.abi, arguments).addressed(self.device, read)
        return replace(dispatch, buffers=bound, block=block, reached=reached)


class PreparedDispatch(Prepared):
    """A Metal launch queued for other tensors of the same views by binding their buffers in place of the encoded ones,
    which a command buffer takes by value, so the launch it was prepared from is never written. It keeps that launch
    released (`Encoded.released`), since a kernel's recent calls keep it past the tensors it was encoded for."""

    def __init__(self, encoded: Encoded) -> None:
        super().__init__(encoded.errors)
        self.encoded = encoded.released()

    def pin(self, stream: Stream, arguments: Sequence[HostArgument]) -> PinnedDispatch | None:
        """The launch held to `arguments` on `stream`."""
        dispatch = self.encoded.bound(arguments)
        if dispatch is None or dispatch.sink is not None:
            return None
        return (PinnedDispatch if self.encoded.errors is None else PinnedFailing)(dispatch, stream, self, arguments)

    def start(self, stream: Stream, arguments: Sequence[HostArgument]) -> None:
        self.encoded.rebound(arguments).start(stream, arguments)


class PinnedDispatch(Pinned):
    """A prepared Metal launch held to one call's tensors on one stream (`PreparedDispatch.pin`).

    It keeps the words the launch is encoded from (`record`), which name the call's buffers and own none, so a tensor
    dropped at once gives its buffer to the next call. Until the words are encoded a buffer is its tensor's, its pool's,
    or the open command buffer's once the pool drops it (`CommandBatch.retire`), and the stream holds the arguments
    outside the pool (`held`). A launch whose buffers are not all an argument's own (`DirectBuffers.plan`) keeps no
    words and is bound anew at each call."""

    __slots__ = (
        "_always",
        "_direct",
        "_fixed",
        "_handles",
        "_head",
        "_order",
        "_pack",
        "_prepared",
        "_stream",
        "_tail",
        "held",
        "name",
        "record",
        "written",
    )

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        if launches.session is not None or not self._stream.repeat(self, self.record, arguments):
            self._prepared.start(self._stream, arguments)

    def __init__(
        self, dispatch: Dispatch, stream: Stream, prepared: PreparedDispatch, arguments: Sequence[HostArgument]
    ) -> None:
        encoded = prepared.encoded
        self._prepared, self._stream = prepared, _metal_stream(stream)
        self.name, self.written, self.held = encoded.name, encoded.written, self._stream.holds(arguments)
        own = len(dispatch.buffers) - (encoded.errors is not None)
        self._direct = None if dispatch.reached else DirectBuffers.plan(encoded.abi, arguments, own)
        self.record = None
        if self._direct is not None:
            self._keep(dispatch, self._direct)

    def _keep(self, dispatch: Dispatch, direct: DirectBuffers) -> None:
        """Keep the words of `dispatch`, split at the buffers, with the order the tensors' and the others take there."""
        self.record = dispatch.record
        words, past = [address(buffer) for buffer in dispatch.buffers], HEADER + WORD * len(dispatch.buffers)
        self._head, self._tail = self.record[:HEADER], self.record[past:]
        self._pack = struct.Struct(f"<{len(words)}Q").pack
        others = [index for index in range(len(words)) if index not in direct.indexes]
        self._handles, self._fixed = [words[index] for index in direct.indexes], [words[index] for index in others]
        places = {index: at for at, index in enumerate((*direct.indexes, *others))}
        self._order = itemgetter(*[places[index] for index in range(len(words))]) if others and direct.indexes else None
        self._always = tuple(at for at in self.held if at not in direct.places)

    def hold(self, arguments: Sequence[HostArgument]) -> None:
        """Name the buffers of `arguments` in the held words, which change only where a buffer does."""
        if (direct := self._direct) is None:
            return
        storages = self._stream.storages(arguments, direct.places)
        if (handles := [storage.handle for storage in storages]) == self._handles:
            return
        self._handles = handles
        words = handles if (order := self._order) is None else order((*handles, *self._fixed))
        self.record = self._head + self._pack(*words) + self._tail
        self.held = self._always if all([storage.pooled for storage in storages]) else self._stream.holds(arguments)

    def takes(self, arguments: Sequence[HostArgument]) -> bool:
        """Direct replacement keeps each frozen struct at its pinned identity."""
        return (direct := self._direct) is None or not direct.fixed or direct.accepts(arguments)


class PinnedFailing(PinnedDispatch):
    """A pinned Metal launch of a kernel that can fail, whose dispatch binds the error buffer as its last buffer.

    Each launch binds an error buffer of its own, and the marker that settles the launch gives it back: to this launch
    while no record was written in it, so its header is still zero and the next launch binds it as it is, with the
    words that name it, else to the pool. A launch then leases no buffer, zeroes none and encodes nothing anew, as
    `HeldFailures` does on CUDA; before, such a kernel was never pinned and each launch bound and zeroed a buffer of the
    pool, which the markers refilled later than a loop of launches drained it."""

    __slots__ = ("_quiet",)

    def __call__(self, arguments: tuple[HostArgument, ...]) -> None:
        if launches.session is not None or (record := self.record) is None:
            self._prepared.start(self._stream, arguments)
            return
        try:
            readback, base, bound = self._quiet.pop()
        except IndexError:
            encoded = self._prepared.encoded
            assert encoded.device is not None and encoded.errors is not None
            readback, base, bound = ErrorReadback(encoded.device, encoded.errors), None, record
        if base is not record:
            past = len(record) - len(self._tail)
            bound = record[: past - WORD] + struct.pack("<Q", address(readback.buffer)) + self._tail
        pending = readback.pending(partial(self._back, readback, record, bound))
        if not self._stream.repeat(self, bound, arguments, pending):
            readback.close()
            self._prepared.start(self._stream, arguments)

    def __init__(
        self, dispatch: Dispatch, stream: Stream, prepared: PreparedDispatch, arguments: Sequence[HostArgument]
    ) -> None:
        super().__init__(dispatch, stream, prepared, arguments)
        self._quiet: list[tuple[ErrorReadback, bytes | None, bytes]] = []

    def _back(self, readback: ErrorReadback, base: bytes, bound: bytes) -> None:
        """Take back a settled launch's buffer.

        A quiet one is kept while this launch holds few, and any other goes to the pool."""
        if readback.header.value or len(self._quiet) >= HELD_READBACKS:
            readback.close()
        else:
            self._quiet.append((readback, base, bound))


def _placeholder(device: MetalDevice, errors: ProgramErrors | None) -> list[MTLBuffer]:
    """The error buffer a launch that can fail is encoded with, which each start replaces by its own: one of the
    pool's, given back at once."""
    if errors is None:
        return []
    nbytes = errors.buffer(current_settings().errors.capacity).nbytes
    buffer = device.error_buffers.lease(nbytes)
    device.error_buffers.give(nbytes, buffer)
    return [buffer]


class AppleBackend(Compiling[Program]):
    """Lowers each kernel to AIR text once per key, links it into a metallib, and dispatches its pipeline on the stream
    of whichever Apple GPU the stream belongs to. Its state is the program of each key, which no device owns."""

    debug_instead = "debug the kernel with Xcode's GPU debugger for Metal"
    family = Apple
    makes = Backend.makes | {debug.Artifact.METALLIB}
    name = "apple"
    route = ("air", "the AIR text is assembled by metal-as and packed into a Metal library")

    def unavailable_reason(self) -> str | None:
        if Metal is None:
            return "pyobjc-framework-Metal is not installed, so no Apple GPU is reachable: install krn[apple]"
        if Metal.MTLCreateSystemDefaultDevice() is None:
            return "no Metal device is visible to this process"
        if not jit.available():
            return "llvmlite is not installed, so krn cannot compile the loop that encodes launches: install krn[apple]"
        return None

    def inspect(self, lowered: Lowered, kinds: frozenset[debug.Artifact]) -> dict[debug.Artifact, str | bytes]:
        """The linked metallib of the build the launch uses, as bytes, when `kinds` asks for it."""
        if debug.Artifact.METALLIB not in kinds:
            return {}
        return {debug.Artifact.METALLIB: self._program(lowered).library.read_bytes()}

    def launch(self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream) -> Event:
        stream.admit(lowered.kernel.name, tuple(arguments))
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
        """The dispatch of one launch: the pipeline, the buffers and the argument block, and the grid."""
        program = self._program(lowered)
        kernel, pipeline = program.kernel, device.load(program)
        planned = plan(kernel, geometry, lowered.target)
        x, y, z = planned.grid
        threads = planned.threads
        if threads > (limit := pipeline.maxTotalThreadsPerThreadgroup()):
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
            shared_bytes=pipeline.staticThreadgroupMemoryLength(),
            sink=sink,
        )

    def _encoded(
        self, lowered: Lowered, arguments: Sequence[HostArgument], geometry: Geometry, stream: Stream
    ) -> Encoded:
        """The launch as Metal takes it: its dispatch, what it writes and what is read back after it."""
        program = self._program(lowered)
        kernel = program.kernel
        if not isinstance(stream, MetalStream) or not isinstance(stream.device, MetalDevice):
            raise TypeError(f"the apple backend launches on an Apple GPU stream, not {type(stream).__name__}")
        if (kernel.errors is not None or program.prints) and stream.capturing:
            raise TargetError(
                f"graph capture of {kernel.name}",
                lowered.target.arch,
                "its error buffer and printed lines are read back after the launch, and a graph has no marker to "
                "settle that read",
                "launch the kernel outside the graph, which settles its errors and prints at the next sync",
            )
        return Encoded(
            name=kernel.name,
            arch=lowered.target.arch,
            dispatch=self._dispatch(
                lowered, arguments, geometry, stream.device, _placeholder(stream.device, kernel.errors)
            ),
            written=kernel.writes,
            device=stream.device,
            abi=kernel.abi,
            errors=kernel.errors,
        )

    def graph[**P](self, device: Device, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        """The graph `fn` records on an Apple GPU: its launches are captured as dispatches and built into an indirect
        command buffer, which each replay executes with the arguments the graph was recorded with."""
        if not isinstance(device, MetalDevice):
            raise TypeError(f"the apple backend records graphs on an Apple GPU, not {type(device).__name__}")
        return device.capture(fn, *args, **kwargs)

    @staticmethod
    def _library(lowered: Lowered) -> Path:
        """The Metal library of a lowered kernel, from the cache directory when it holds one."""
        builds = Path(_BUILDS.name)
        directory = current_settings().cache.kept
        if directory is None:
            return metallib(lowered.text, lowered.kernel.name, builds)
        store = ArtifactStore(directory / "metal", suffix=".metallib", max_bytes=current_settings().cache.disk_bytes)
        identity = ArtifactIdentity(
            route=route(lowered.target.arch),
            flags=(),
            semantic="",
            source_digest=ArtifactIdentity.digest_of(lowered.text),
        )
        if (stored := store.load(identity)) is None:
            library = metallib(lowered.text, lowered.kernel.name, builds)
            store.save(identity, library.read_bytes(), {})
            return library
        library = builds / f"{identity.digest}.metallib"
        library.write_bytes(stored.payload)
        return library

    def _built(self, lowered: Lowered) -> Program:
        """The program of a lowered kernel, linked."""
        refuse_compile_level(
            "metal",
            current_settings().compile.metal.opt,
            lowered.target,
            "metal-as takes no optimization level (its help lists none)",
        )
        refuse_compile_setting(
            "metal",
            "std",
            current_settings().compile.metal.std,
            lowered.target,
            "metal-as takes no language standard",
            "leave compile.metal.std unset",
        )
        refuse_compile_setting(
            "metal",
            "march",
            current_settings().compile.metal.march,
            lowered.target,
            "metal-as takes no target CPU or GPU name",
            "leave compile.metal.march unset",
        )
        try:
            library = self._library(lowered)
        except AssemblyError as error:
            raise CompileFailure(
                f"the Metal library of kernel {lowered.kernel.name}",
                lowered.target.arch,
                f"{ASSEMBLER} refused the printed AIR: {first_message(error.log)}",
                "fix the construct the log names in the printed AIR, which debug.keep saves when it includes source",
                error.log,
            ) from error
        return Program(
            key=lowered.key,
            library=library,
            name=lowered.kernel.name,
            kernel=lowered.kernel,
            prints=any(isinstance(statement, Print) for statement in walk(lowered.kernel.body)),
        )


def _metal_stream(stream: Stream) -> MetalStream:
    if not isinstance(stream, MetalStream):
        raise TypeError(f"the apple backend launches on an Apple GPU stream, not {type(stream).__name__}")
    return stream


class Bindings:
    """What the arguments of one launch bind, in the order the printer declares the kernel's parameter slots: the buffer
    of each pointer slot, and the word of each other slot. A tensor passes its buffer and its packed record."""

    @staticmethod
    def _packed(slot: Slot, number: Number) -> bytes:
        """One number as the kernel reads it, in a word of the argument block."""
        if slot.role != "scalar":
            return struct.pack("<q", int(number))
        if (fmt := FORMATS.get(slot.dtype)) is None:
            raise TargetError(
                f"a {slot.dtype} scalar argument",
                "the apple backend",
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
                self._flattened(name, kind, value_of(argument, name))

    def _flattened(self, name: str, kind: ParamType, part: Value) -> None:
        held = {tensor.pointer: tensor.buffer for tensor in tensors_of(part) if isinstance(tensor, MetalTensor)}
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
        """The buffers a dispatch binds, its argument block, and the buffers it reaches through the block."""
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


def contents(buffer: MTLBuffer, nbytes: int) -> np.ndarray:
    """The first `nbytes` of a shared buffer, as a writable view of the memory the GPU reads and writes."""
    return np.frombuffer(buffer.contents().as_buffer(nbytes), dtype=np.uint8)


backend = AppleBackend()
