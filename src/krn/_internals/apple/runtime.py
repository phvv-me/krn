import ctypes
import logging
import mmap
import os
import platform
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING

import Foundation
import Metal
import numpy as np
import objc

from ... import Tensor
from ...compiler.performance import Facts, check
from ...errors import CompileFailure, DeviceLookupError, TargetError, first_message
from ...facts.targets import Apple
from ...frontend.tile import Rank
from ...hw.devices.base import Adapter
from ...runtime import held_calls
from ...runtime.completion import Held, Joined, Marker, QueuedStream, Waiter
from ...runtime.held import clear_held
from ...runtime.host import Event, Graph
from ...runtime.settings import current_settings
from ...runtime.shared_pool import SharedBufferPool
from ...types.numbers.scalar import Scalar
from ..announce import COMPILES, LAUNCHES, Interval, announced
from ..layout import ViewDescriptor
from ..runtime import COPY_OUT, SharedDevice, SharedTensor, span_of
from .backend import (
    Dispatch,
    MetalDevice,
    MetalStorage,
    MetalStream,
    MetalTensor,
    PinnedDispatch,
    PrintSink,
    Program,
    backend,
    contents,
)
from .constants import ASSEMBLER
from .encoder import encoder
from .graph import MetalGraph, MetalReplay
from .toolchain import tool

if TYPE_CHECKING:
    from Metal import (
        MTLBuffer,
        MTLCommandBuffer,
        MTLCommandQueue,
        MTLComputePipelineState,
        MTLDevice,
        MTLLogState,
        NSError,
    )

    from ...exceptions.program import PendingLaunch
    from ...runtime.api import HostArgument

COMPLETED = 4
FAULTED = 5
LOG_BYTES = 1 << 20
COUNTER_BYTES = 4
log = logging.getLogger(__name__)


BATCH = 64
NUMBERS = frozenset({bool, float, int})
IDLE_BYTES = 2 << 30
IDLE_SHARE = 8
SETTLE_QUIET = 2.0
SETTLE_BOUND = 10.0
SETTLE_STEP = 0.05


class CommandBatch:
    """The open command buffer of a queue, which takes each dispatch in launch order.

    A dispatch joins a list as the words that describe it, and one compiled loop encodes the list when the buffer is
    committed or a vendor kernel joins it (`encoder`). The buffer is committed at a wait, once it holds `BATCH`
    launches, and as soon as the last one committed has ended: the device then works while the host makes what follows,
    where a buffer kept open until the wait ran the two in turn. The launches at a power of two ask whether it has
    ended, since a commit costs as much as 30 of the launches it carries."""

    def __init__(self, queue: MTLCommandQueue) -> None:
        self._queue, self._lock = queue, threading.Lock()
        self._command: MTLCommandBuffer | None = None
        self._last: MTLCommandBuffer | None = None
        self.timed: list[MTLCommandBuffer] | None = None
        self._records: list[bytes] = []
        self._owners: list[Dispatch | MTLBuffer] = []
        self._count = 0

    def _commit_open(self) -> MTLCommandBuffer:
        """Commit the open buffer with every launch it holds and return it. The caller holds the lock."""
        command = self._open()
        self._committed(command)
        self._command, self._count = None, 0
        return command

    def _committed(self, command: MTLCommandBuffer) -> None:
        """Commit `command` as the newest of the queue. The caller holds the lock."""
        command.commit()
        self._last = command
        if self.timed is not None:
            self.timed.append(command)

    def _due(self) -> bool:
        """Whether the open buffer is committed now: it is full, or the queue runs none.

        The caller holds the lock."""
        return self._count >= BATCH or (last := self._last) is None or last.status() >= COMPLETED

    def _open(self) -> MTLCommandBuffer:
        """The open command buffer, made when there is none, with every dispatch taken so far encoded.

        The caller holds the lock."""
        if (command := self._command) is None:
            command = self._command = self._queue.commandBuffer()
        if records := self._records:
            opened = command.computeCommandEncoder()
            encoder()(opened, records)
            opened.endEncoding()
            self._records, self._owners = [], []
        return command

    def append(self, record: bytes, owner: Dispatch | None = None) -> None:
        """Take the dispatch of `record` after the launches so far, and hold its `owner` until it is encoded."""
        with self._lock:
            self._records.append(record)
            if owner is not None:
                self._owners.append(owner)
            self._count = count = self._count + 1
            if not count & count - 1 and self._due():
                self._commit_open()

    def commit(self, command: MTLCommandBuffer | None = None) -> MTLCommandBuffer | None:
        """Commit the open command buffer and return it, or None when it holds nothing or is not `command`."""
        with self._lock:
            if not self._count or (command is not None and command is not self._command):
                return None
            return self._commit_open()

    def encode(self, work: Callable[[MTLCommandBuffer], None]) -> MTLCommandBuffer:
        """Encode a vendor kernel into the open command buffer, between the dispatches before it and those after.

        It saves the command buffer a vendor kernel would take, and its commit."""
        with self._lock:
            command = self._open()
            work(command)
            self._count += 1
            if self._due():
                self._commit_open()
            return command

    def fence(self) -> MTLCommandBuffer:
        """Reuse the queue tail for a blocking wait. A timing marker still needs a fresh timestamp (`tail`)."""
        with self._lock:
            if self._count:
                return self._commit_open()
            if (last := self._last) is None:
                last = self._queue.commandBuffer()
                self._committed(last)
            return last

    def holding(self) -> MTLCommandBuffer | None:
        """The command buffer that holds the newest launch, None before any."""
        with self._lock:
            return self._open() if self._count else self._last

    def retire(self, buffers: Iterable[MTLBuffer]) -> None:
        """Hold buffers their pool drops until the launches taken so far are encoded, whose words only name them.

        It takes no lock, since a pool can drop a buffer in a finalizer that runs while this thread holds it: a launch
        that names one of `buffers` was taken before, so the list read here is the one emptied after its encoding."""
        if self._records:
            self._owners.extend(buffers)

    def submit(self, command: MTLCommandBuffer) -> MTLCommandBuffer | None:
        """Keep standalone dispatches and graph replays in queue order with batched work, and return the command buffer
        before this one."""
        with self._lock:
            before = self._last
            self._committed(command)
            return before

    def tail(self) -> MTLCommandBuffer:
        """The open command buffer, committed, or an empty one after the work queued so far when none is open."""
        if (command := self.commit()) is None:
            command = self._queue.commandBuffer()
            self.submit(command)
        return command

    @contextmanager
    def timing(self) -> Generator[list[MTLCommandBuffer]]:
        """Collect the command buffers committed in the block, whose device time a benchmark reads once they end."""
        self.timed = timed = []
        try:
            yield timed
        finally:
            self.timed = None


class CommandFault(RuntimeError):
    """A command buffer the GPU faulted on. Its stream is quarantined behind it, and nothing its work wrote is read."""


class HostCopies:
    """The copies a stream owes the host, in the order of their launches. A marker runs each copy it covers, so a copy
    runs when its launch settles, whether or not its event was awaited."""

    def __init__(self) -> None:
        self._queued: deque[tuple[int, Callable[[], None]]] = deque()
        self._count = 0
        self._lock = threading.Lock()

    def cover(self) -> int:
        with self._lock:
            return self._count

    def queue(self, copy: Callable[[], None]) -> None:
        with self._lock:
            self._count += 1
            self._queued.append((self._count, copy))

    def run(self, covered: int) -> None:
        """Run, oldest first, the copies numbered up to `covered`."""
        with self._lock:
            due: list[Callable[[], None]] = []
            while self._queued and self._queued[0][0] <= covered:
                due.append(self._queued.popleft()[1])
        for copy in due:
            copy()


class AppleLines(PrintSink):
    """The printed lines of one launch of kernel `name`: a log state of its own, which keeps the lines the device
    delivers in arrival order, and the counter the lanes bump for every line they emit."""

    @property
    def counter(self) -> MTLBuffer:
        return self._counter

    @property
    def log_state(self) -> MTLLogState:
        return self._state

    def __init__(self, device: AppleGPUDevice, name: str) -> None:
        self._name = name
        self._lines: list[str] = []
        self._lock = threading.Lock()
        self._counter = device.buffer(COUNTER_BYTES)
        contents(self._counter, COUNTER_BYTES)[:] = 0
        descriptor = Metal.MTLLogStateDescriptor.new()
        descriptor.setBufferSize_(LOG_BYTES)
        descriptor.setLevel_(Metal.MTLLogLevelDebug)
        state, error = device.mtl.newLogStateWithDescriptor_error_(descriptor, None)
        if state is None:
            raise TargetError(
                f"the log state of kernel {name}",
                device.target.arch,
                f"Metal refused a log state of {LOG_BYTES} bytes: {error}",
                "the device print needs Metal's log state, so check the macOS release that refused it",
            )
        state.addLogHandler_(self._deliver)
        self._state = state

    def _deliver(self, subsystem: str, category: str, level: int, message: str) -> None:
        """The handler of the log state: keeps the line the device delivered, in the order the handler receives it."""
        with self._lock:
            self._lines.append(message)

    def flush(self) -> None:
        with self._lock:
            lines, self._lines = self._lines, []
        emitted = int(contents(self._counter, COUNTER_BYTES).view(np.uint32)[0])
        _write_fd1("".join(f"{line}\n" for line in lines))
        if lost := emitted - len(lines):
            log.warning(
                "%d print lines of kernel %s were lost: its log buffer holds %d bytes, so %d of the %d lines it "
                "emitted were delivered",
                lost,
                self._name,
                LOG_BYTES,
                len(lines),
                emitted,
            )


def _write_fd1(text: str) -> None:
    """Write `text` to file descriptor 1 below Python's buffering, as the driver's printf writes it."""
    pending = memoryview(text.encode())
    while pending:
        pending = pending[os.write(1, pending) :]


def _ran(command: MTLCommandBuffer, before: MTLCommandBuffer | None) -> Interval:
    """When the GPU ran `command`, by the mach clock that `time.perf_counter_ns` reads too.

    A vendor's kernel may start while that `before` it in the queue still runs. The time they share counts for the first
    alone, or the kernels of a run take more than its wall time (2026-12-26)."""
    command.waitUntilCompleted()
    began, ended = command.GPUStartTime(), command.GPUEndTime()
    if before is not None and began < (shared := before.GPUEndTime()) < ended:
        began = shared
    return round(began * 1e9), round(ended * 1e9)


class AppleEvent(Marker):
    """A point in the queue, resolved by the device's waiter once its command buffer completes. It also runs the host
    copies and the prints its stream queued before it."""

    fault = CommandFault

    @property
    def covers(self) -> bool:
        """Whether a launch, a copy or a print was queued before this event."""
        return bool(self.covered or self.copied or self.printed)

    def __init__(self, stream: AppleStream, command: MTLCommandBuffer | None = None) -> None:
        """command: the buffer that completes this event. None commits a marker of its own after the queued work."""
        super().__init__(stream)
        self.device, self.copies, self.prints = stream.device, stream.copies, stream.prints
        self.copied, self.printed = self.copies.cover(), self.prints.cover()
        self.command = self.device.commands.tail() if command is None else command

    def _finish(self) -> None:
        """Settle on the waiter or a waiting thread, inside an autorelease pool.

        Neither thread drains what Metal autoreleases otherwise."""
        with objc.autorelease_pool():
            super()._finish()

    def _reach(self) -> None:
        self.device.commands.commit(self.command)
        self.command.waitUntilCompleted()
        self.prints.run(self.printed)
        if self.command.status() == FAULTED:
            raise CommandFault(str(error) if (error := self.command.error()) is not None else "the GPU faulted")
        self.copies.run(self.copied)

    def clean(self) -> bool:
        return self.command.status() == COMPLETED

    def done(self) -> bool:
        return self.command.status() in (COMPLETED, FAULTED)


class AppleStream(QueuedStream["AppleGPUDevice", AppleEvent], MetalStream):
    """An in-order queue of work on an Apple GPU: launches, markers and host copies, ordered on the device's queue."""

    @property
    def capturing(self) -> bool:
        return self._captured is not None

    def __init__(self, device: AppleGPUDevice) -> None:
        super().__init__(device, AppleEvent, device.allocated_bytes, device.waiter)
        self.copies, self.prints = HostCopies(), HostCopies()
        self._captured: list[Dispatch] | None = None

    def _alone(self, name: str, record: bytes, sink: PrintSink | None = None) -> None:
        """Encode the dispatch of `record` in a command buffer of its own, committed after the open one.

        It waits for the one before, as in a shared buffer: without the fence the GPU mixes independent launches, and
        none has a time of its own (2026-12-26)."""
        with announced(LAUNCHES, name, "kernel") as step:
            self._device.commands.commit()
            command = self._command_buffer(sink)
            opened = command.computeCommandEncoder()
            opened.waitForFence_(self._device.turn)
            encoder()(opened, [record])
            opened.updateFence_(self._device.turn)
            opened.endEncoding()
            before = self._device.commands.submit(command)
            if step is not None:
                step.device = partial(_ran, command, before)

    def _command_buffer(self, sink: PrintSink | None) -> MTLCommandBuffer:
        """A command buffer of the queue, which carries the log state of `sink` when its launch prints."""
        if sink is None:
            return self._device.queue.commandBuffer()
        descriptor = Metal.MTLCommandBufferDescriptor.new()
        descriptor.setLogState_(sink.log_state)
        return self._device.queue.commandBufferWithDescriptor_(descriptor)

    def _follow(self, event: AppleEvent) -> None:
        """Encode nothing: the queue already orders the event before what this stream sends next. Every stream appends
        to the device's one open buffer and commits in queue order."""
        if event.device is not self._device:
            raise ValueError(f"the event belongs to {event.device.token}, not to {self._device.token}")

    def _refuse_capture(self, what: str) -> None:
        """Refuse `what` while a graph captures: a capture records launches for replay, so the host cannot wait for,
        read or copy the device's work while it records."""
        if self.capturing:
            raise TargetError(
                f"{what} in a graph capture",
                self._device.target.arch,
                "a graph records launches and runs them at each replay, so nothing can wait for the device",
                "move it outside the graph, after the replay has been submitted",
            )

    def capture(self, fn: Callable[[], None]) -> tuple[Dispatch, ...]:
        """Run `fn` with this stream capturing, so each launch keeps its dispatch and queues no work. Returns the
        dispatches in launch order."""
        dispatches: list[Dispatch] = []
        self._captured = dispatches
        try:
            fn()
        finally:
            self._captured = None
        return tuple(dispatches)

    def defer_copy(self, copy: Callable[[], None]) -> None:
        """Queue a host copy that runs when a marker after it settles."""
        self._refuse_capture("a copy back to host memory")
        self.copies.queue(copy)

    def defer_print(self, flush: Callable[[], None]) -> None:
        """Queue the flush of a launch's printed lines, which runs when a marker after it settles."""
        self._refuse_capture("a print")
        self.prints.queue(flush)

    def encode(self, work: Callable[[MTLCommandBuffer], MTLCommandBuffer | None], name: str) -> MTLCommandBuffer:
        """Encode a vendor kernel into a command buffer of its own, after the open one is committed.

        A vendor's encoding autoreleases objects that hold its operands, which a thread with no pool keeps for good:
        MPSGraph's convolution kept 385 MB a call on an M5 Ultra before the pool (2026-12-21)."""
        self._refuse_capture("a vendor kernel")
        self._device.commands.commit()
        with announced(LAUNCHES, name, "kernel") as step, objc.autorelease_pool():
            command = self._device.queue.commandBuffer()
            last = work(command) or command
            before = self._device.commands.submit(last)
            if step is not None:
                step.device = partial(_ran, last, before)
        return last

    def encode_open(self, work: Callable[[MTLCommandBuffer], None], name: str) -> MTLCommandBuffer:
        """Encode a vendor kernel into the device's open command buffer, which the kernels before and after share with
        it, and return that buffer; it is committed with them. A vendor kernel that commits and continues its buffer
        (MPSGraph's) takes `encode`."""
        if LAUNCHES.handlers:
            return self.encode(work, name)
        self._refuse_capture("a vendor kernel")
        with objc.autorelease_pool():
            return self._device.commands.encode(work)

    def flush(self) -> None:
        """Commit the device's open command buffer, so the work in it starts now and not at the next wait."""
        self._device.commands.commit()

    def holds(self, arguments: Sequence[Held]) -> tuple[int, ...]:
        """The places of the arguments outside the device's pool that are no plain numbers, or all in a capture."""
        if self._captured is not None:
            return tuple(range(len(arguments)))
        found = []
        for at, each in enumerate(arguments):
            if type(each) is AppleTensor:
                if type(each._storage) is not _Pooled:
                    found.append(at)
            elif type(each) not in NUMBERS:
                found.append(at)
        return tuple(found)

    def keep_launch(self, name: str, arguments: tuple[Held, ...], nbytes: int = 0) -> None:
        """Hold the arguments outside the device's pool, and all of them for the graph a capture records.

        A command buffer retains the buffers it uses and the device has one queue, so a pooled buffer serves another
        tensor once the last view of its own dies, with the work on it still queued. Held until a marker, a loop of
        ten million values through `exp` took a new buffer nearly every call: 540 us each on an M5 Ultra, where the
        kernel into one tensor takes 37 (2026-12-22)."""
        held = tuple([arguments[at] for at in self.holds(arguments)])
        super().keep_launch(name, held, nbytes if held else 0)

    def launched(self) -> Event:
        """The event of the launch just submitted."""
        if self.capturing:
            return Joined(())
        command = self._device.commands.holding()
        return self.record() if command is None else self._marked(AppleEvent(self, command))

    def record(self) -> AppleEvent:
        self._refuse_capture("a marker")
        return super().record()

    def repeat(
        self,
        launch: PinnedDispatch,
        record: bytes | None,
        arguments: tuple[HostArgument, ...],
        pending: PendingLaunch | None = None,
    ) -> bool:
        """Queue a pinned launch from its words, and hold what its command buffer does not."""
        if record is None or self._captured is not None:
            return False
        if LAUNCHES.handlers:
            self._alone(launch.name, record)
        else:
            self._device.commands.append(record)
        if pending is not None:
            self.expect(pending)
        self.produced([arguments[at] for at in launch.written])
        if self.keeper.keep(launch.name, tuple([arguments[at] for at in held]) if (held := launch.held) else ()):
            self._mark_due()
        return True

    def storages(self, arguments: Sequence[HostArgument], places: Sequence[int]) -> list[MetalStorage]:
        """The storage of each argument at `places`, which are tensors of the device."""
        return [each._storage for at in places if type(each := arguments[at]) is AppleTensor]

    def submit(self, dispatch: Dispatch) -> None:
        """Take `dispatch` into the device's open command buffer, or a buffer of its own when it prints."""
        if (captured := self._captured) is not None:
            captured.append(dispatch)
        elif dispatch.sink is None and not LAUNCHES.handlers:
            self._device.commands.append(dispatch.record, dispatch)
        else:
            self._alone(dispatch.name, dispatch.record, dispatch.sink)

    def sync(self) -> None:
        self._refuse_capture("a sync")
        marker = self._marked(AppleEvent(self, self._device.commands.fence()))
        try:
            if marker.covers:
                marker.wait()
            else:
                marker.settle()
                if (failure := marker.error) is not None:
                    raise failure
        finally:
            self.release()

    def wait(self, event: Event) -> None:
        self._refuse_capture("a wait on an event")
        super().wait(event)


class AppleTensor[E: Scalar, R: Rank = Rank](MetalTensor, SharedTensor[E, R, MetalStorage, "AppleGPUDevice"]):
    """Memory of an Apple GPU, dense where the device allocates it, and in the strides of the host array where it was
    uploaded from a strided view."""

    @property
    def contents(self) -> np.ndarray:
        return contents(self.buffer, self._view.end)[self._view.start :]


class TensorBuffers(SharedBufferPool["MTLBuffer"]):
    """The idle buffers of a device's dropped tensors, which the open command buffer's launches may still name."""

    def __init__(self, allocate: Callable[[int], MTLBuffer], commands: CommandBatch, budget: int) -> None:
        super().__init__(allocate, budget=budget)
        self._commands = commands

    def _drop(self, buffers: Iterable[MTLBuffer]) -> None:
        self._commands.retire(buffers)


class _Pooled(MetalStorage):
    """The storage of a tensor of a pooled buffer, which gives the buffer back to its pool when the last view of it
    dies: a `__del__`, an eighth of `weakref.finalize`'s cost a tensor. A process that is exiting gives nothing back."""

    pooled = True
    _finalizing = staticmethod(sys.is_finalizing)

    def __del__(self) -> None:
        if not self._finalizing():
            self._pool.give(self._nbytes, self.buffer)

    def __init__(self, buffer: MTLBuffer, pool: SharedBufferPool[MTLBuffer], nbytes: int) -> None:
        super().__init__(buffer)
        self._pool, self._nbytes = pool, nbytes


class AppleGPUDevice(SharedDevice[AppleStream, AppleTensor], MetalDevice):
    """One Apple GPU: its Metal device, the command queue its streams share, the pipelines loaded for its programs and
    the shared buffers its tensors live in. Its adapter is its physical identity."""

    default_backend = backend
    page = mmap.PAGESIZE
    tensor = AppleTensor

    @property
    def mtl(self) -> MTLDevice:
        """The Metal device object, which builds the indirect command buffers of this device's graphs."""
        return self._mtl

    @property
    def toolchain(self) -> str:
        """The macOS release and the Metal toolchain that builds this device's programs, so an upgraded toolchain is a
        new fingerprint."""
        return f"metal on macOS {platform.mac_ver()[0]} with {tool(ASSEMBLER)}"

    def __init__(self, adapter: Adapter, alias: int) -> None:
        if not isinstance(adapter.target, Apple):
            raise TypeError(f"{adapter.name} is not an Apple GPU, so no Metal device can open it")
        super().__init__(adapter, alias)
        self._mtl = _device_of(adapter.registry_id)
        budget = max(IDLE_BYTES, (adapter.memory.total or 0) // IDLE_SHARE)
        self.queue: MTLCommandQueue = self._mtl.newCommandQueue()
        self.commands, self.turn = CommandBatch(self.queue), self._mtl.newFence()
        self.tensor_buffers = TensorBuffers(self.buffer, self.commands, budget)
        self.waiter = Waiter(f"krn-metal-waiter-{alias}")
        self._default_stream = self._open()
        self._pipelines: dict[str, MTLComputePipelineState] = {}
        self._pipelines_lock = threading.Lock()

    def _adopt(self, array: np.ndarray, *, writable: bool) -> MetalStorage | None:
        buffer = self._mtl.newBufferWithBytesNoCopy_length_options_deallocator_(
            (ctypes.c_char * array.nbytes).from_address(array.ctypes.data),
            array.nbytes,
            Metal.MTLResourceStorageModeShared,
            None,
        )
        return None if buffer is None else MetalStorage(buffer, writable=writable)

    def _hold(self, nbytes: int) -> MetalStorage:
        return MetalStorage(self.buffer(nbytes))

    def _layout(self, dtype: type[Scalar], shape: tuple[int, ...]) -> tuple[ViewDescriptor, int]:
        """Share a buffer size across nearby large outputs without padding the tensor view."""
        view, size = self._layouts(dtype, shape)
        if size <= 1 << 20:
            return view, size
        step = 1 << min(18, (size - 1).bit_length() - 4)
        return view, (size + step - 1) & -step

    def _lease(self, nbytes: int) -> _Pooled:
        return _Pooled((pool := self.tensor_buffers).lease(nbytes), pool, nbytes)

    def _open(self) -> AppleStream:
        return AppleStream(self)

    def _pipeline(self, program: Program) -> MTLComputePipelineState:
        """The compute pipeline of `program`, made from its metallib on this device with indirect command buffers
        supported, so a graph can encode it."""
        url = Foundation.NSURL.fileURLWithPath_(str(program.library))
        library, error = self._mtl.newLibraryWithURL_error_(url, None)
        if library is None:
            raise _refused(program, "library", error)
        descriptor = Metal.MTLComputePipelineDescriptor.new()
        descriptor.setComputeFunction_(library.newFunctionWithName_(program.name))
        descriptor.setSupportIndirectCommandBuffers_(True)
        pipeline, error = self._mtl.newComputePipelineStateWithDescriptor_options_reflection_error_(
            descriptor, Metal.MTLPipelineOptionNone, None, None
        )
        if pipeline is None:
            raise _refused(program, "pipeline", error)
        facts = Facts(thread_limit=pipeline.maxTotalThreadsPerThreadgroup())
        check(program.kernel, self.target.arch, current_settings().warn, facts)
        return pipeline

    def buffer(self, nbytes: int) -> MTLBuffer:
        """A buffer of `nbytes` in shared storage.

        When Metal refuses one, the one retry follows a release of the idle buffers and of what every library cache
        holds (`clear_held`)."""
        buffer = self._mtl.newBufferWithLength_options_(nbytes, Metal.MTLResourceStorageModeShared)
        if buffer is None:
            clear_held()
            self.tensor_buffers.clear()
            buffer = self._mtl.newBufferWithLength_options_(nbytes, Metal.MTLResourceStorageModeShared)
            if buffer is None:
                raise MemoryError(f"Metal refused a buffer of {nbytes} bytes of shared memory on {self.name}")
        self._allocated += nbytes
        return buffer

    def graph[**P](self, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        """Record the launches `fn` makes on a stream of their own, into an indirect command buffer that replays them
        with the arguments they were recorded with."""
        stream = self.stream()
        with stream:
            dispatches = stream.capture(lambda: fn(*args, **kwargs))
        return MetalReplay(self, MetalGraph(self, dispatches, stream.take_kept()), *args, **kwargs)

    def copy_out(self, destination: np.ndarray, source: Tensor) -> AppleEvent:
        """The copy of `source` back into the array `_upload` copied it from. It runs when the event settles, which
        is after the work queued before it, so the array holds the kernel's writes once the event is done. A write to
        `source` on another stream is waited for here, since the host makes the copy."""
        held_calls.spoil()
        origin, stream = self._own(source, COPY_OUT), self.launch_stream()
        if origin.producer is not None and origin.producer is not stream:
            origin.producer.record().wait()
        stream.defer_copy(partial(_copy_back, destination, origin))
        return stream.record()

    def load(self, program: Program) -> MTLComputePipelineState:
        """The pipeline of `program` on this card, built on the first call for its key and kept after."""
        with self._pipelines_lock:
            if (pipeline := self._pipelines.get(program.key)) is None:
                with announced(COMPILES, program.name, "Metal pipeline"):
                    pipeline = self._pipelines[program.key] = self._pipeline(program)
            return pipeline

    def print_sink(self, name: str) -> AppleLines:
        """The sink of one launch of kernel `name`: a log state and a line counter of its own."""
        return AppleLines(self, name)

    def release_idle(self) -> None:
        """Free the idle buffers, then wait until Metal's count stops falling.

        The wait lasts at most `SETTLE_BOUND` seconds. MPS and MPSGraph keep the working memory of their calls in a
        cache that a timer empties in steps: six transposed 3D convolutions on an M5 Ultra left 5.5 GB, given back 1.2,
        2.7 and 4.5 s after the last call, with no object of krn's holding it (2026-12-21)."""
        with objc.autorelease_pool():
            self.commands.commit()
            self.tensor_buffers.clear()
            self.error_buffers.clear()
        start = quiet = time.monotonic()
        last = self.resident_bytes()
        while (now := time.monotonic()) - quiet < SETTLE_QUIET and now - start < SETTLE_BOUND:
            time.sleep(SETTLE_STEP)
            if (reading := self.resident_bytes()) != last:
                last, quiet = reading, time.monotonic()

    def resident_bytes(self) -> int:
        """The bytes Metal has allocated on this GPU for the process.

        They are krn's buffers and those MPS and MPSGraph make."""
        return self._mtl.currentAllocatedSize()


def _copy_back(destination: np.ndarray, source: AppleTensor) -> None:
    """The span of a device tensor written back over the host array it was uploaded from."""
    span_of(destination, source.nbytes)[:] = source.contents


def _device_of(registry: int | None) -> MTLDevice:
    """The Metal device whose registry ID the adapter names. The system default is another GPU when several exist, so a
    registry ID the system does not list is refused by name rather than replaced."""
    if matches := [device for device in Metal.MTLCopyAllDevices() if device.registryID() == registry]:
        return matches[0]
    raise DeviceLookupError(
        f"registry id {registry} is not among the system's Metal devices",
        "look the device up again with krn.devices(), which lists the Metal devices this session found",
    )


def _refused(program: Program, what: str, error: NSError | None) -> CompileFailure:
    """Metal's refusal to build the `what` of `program`, with the message it gave as its log."""
    log = str(error) if error is not None else "Metal gave no reason"
    return CompileFailure(
        f"the Metal {what} of kernel {program.name}",
        program.kernel.arch,
        f"Metal refused it: {first_message(log)}",
        "fix the construct the log names in the printed AIR, which debug.keep saves when it includes source",
        log,
    )


DEVICE = AppleGPUDevice
