"""The Apple GPU of the runtime: its Metal device, the command queue its streams share, the pipelines loaded into it and
the shared-storage buffers its tensors live in.

Every stream of the device encodes on the one command queue, which runs command buffers in the order they were created
and committed. A stream's order is therefore the queue's order, and a wait on another stream's event needs no encoding:
the event's marker was committed before the wait was called. A marker is an empty command buffer, and it completes once
the queue has run everything committed before it.

Memory is shared storage, which the CPU and the GPU address alike. A new buffer is written from its host array at once,
since no device work reads it yet. A host copy out of a tensor runs when the event of its launch settles, after the
marker of the work before it has completed, so an awaited launch's outputs are in their arrays when it resolves.

A launch that prints gets its own log state, which the device fills while the command buffer runs. Its lines reach file
descriptor 1 when its event settles, in the order the device delivered them, and a count of the lines its lanes emitted
shows how many the log buffer dropped, which is reported as a warning rather than left out.
"""

import ctypes
import logging
import mmap
import os
import platform
import threading
import weakref
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Self, cast, overload
from typing import Literal as L

import Foundation
import Metal
import numpy as np

from .. import Tensor, debug
from .._devices.access import require_stream_owner
from .._devices.allocation import Allocation, Provider, Route
from .._internals.air.toolchain import tool
from .._internals.layout import Lowering, ViewDescriptor
from ..backends import metal
from ..backends._metal import (
    Dispatch,
    MetalDevice,
    MetalStorage,
    MetalStream,
    MetalTensor,
    PrintSink,
    Program,
    contents,
    tensors,
    value_of,
)
from ..compiler.dtypes import from_sketch, to_sketch
from ..errors import CompileFailure, DeviceLookupError, TargetError, first_message
from ..exceptions.program import ExpectedLaunches, PendingLaunch
from ..facts.targets import Apple
from ..frontend.memory import SupportsDLPack
from ..frontend.tile import Rank
from ..hw.devices.base import Adapter
from ..lib.host_tensor import HostTensor
from ..profile.providers.apple.tracer import is_observing, observe
from ..types.numbers.floating import FloatingPoint, Selector
from ..types.numbers.scalar import Scalar
from .api import HostArgument, require_byte_range
from .arguments import (
    CARD_NUMPY,
    dtype_name,
    host_element,
    host_view,
    numpy_dtype,
    packed_image,
    refuse_sub_byte,
    require_dims,
)
from .completion import Completion, Held, Joined, Keeper, Waiter
from .constants import TENSORS_BUDGET, TENSORS_IDLE
from .host import Device, Event, Graph, Stream, current_stream
from .interop import ArrayExport, HostMemory, host_export
from .metal_graph import USAGE, MetalGraph, MetalReplay
from .permission import Permission, instead_of_sharing, share_reason
from .shared_pool import SharedBufferPool

if TYPE_CHECKING:
    from Metal import (
        MTLBuffer,
        MTLCommandBuffer,
        MTLCommandQueue,
        MTLComputeCommandEncoder,
        MTLComputePipelineState,
        MTLDevice,
        MTLLogState,
        NSError,
    )

COMPLETED = 4  # MTLCommandBufferStatusCompleted
FAULTED = 5  # MTLCommandBufferStatusError
LOG_BYTES = 1 << 20  # the log buffer of a launch that prints, the size of NVIDIA's printf FIFO
COUNTER_BYTES = 4  # the launch's line counter: one uint32
log = logging.getLogger(__name__)


# The dispatches a command buffer holds before it is committed, so the GPU runs while the host encodes more: 64 had
# the lowest drained time of 8 to 256 (M4 Pro, 1024 floats, 2026-11-25).
BATCH = 64


class CommandBatch:
    """The open command buffer of a queue, whose one compute encoder takes each dispatch in launch order.

    Making and committing a command buffer costs about 14 us a launch on the M4 Pro, where a dispatch appended to an
    open encoder costs about 2 (2026-11-25). The encoder dispatches serially, so the queue runs the same work in the
    same order. The buffer is committed once something must follow it: a marker, a wait on one of its launches, a
    graph replay, a launch that takes a command buffer of its own, or `BATCH` dispatches. Several threads launch on
    one device and its waiter commits from its own thread, so the batch changes under one lock."""

    def __init__(self, queue: MTLCommandQueue) -> None:
        self._queue, self._lock = queue, threading.Lock()
        self._command: MTLCommandBuffer | None = None
        self._encoder: MTLComputeCommandEncoder | None = None
        self._count = 0
        self._pipeline: MTLComputePipelineState | None = None
        self._bound: dict[int, MTLBuffer | bytes] = {}  # what the encoder holds at each index

    def _bind(self, encoder: MTLComputeCommandEncoder, dispatch: Dispatch) -> None:
        """Bind what `dispatch` binds and the encoder does not hold yet.

        An encoder keeps its bindings across its dispatches, so a repeated launch, whose dispatch holds the very
        pipeline, buffers and block of the last one, binds nothing."""
        if dispatch.pipeline is not self._pipeline:
            encoder.setComputePipelineState_(dispatch.pipeline)
            self._pipeline = dispatch.pipeline
        if dispatch.reached:  # the buffers the argument block names are not bound, so Metal needs them made resident
            encoder.useResources_count_usage_(list(dispatch.reached), len(dispatch.reached), USAGE)
        self._bind_buffers(encoder, dispatch)

    def _bind_buffers(self, encoder: MTLComputeCommandEncoder, dispatch: Dispatch) -> None:
        """Bind each buffer of `dispatch` and its argument block after them, where the encoder holds another."""
        bound = self._bound
        for index, buffer in enumerate(dispatch.buffers):
            if bound.get(index) is not buffer:
                encoder.setBuffer_offset_atIndex_(buffer, 0, index)
                bound[index] = buffer
        if (block := dispatch.block) and bound.get(at := len(dispatch.buffers)) is not block:
            encoder.setBytes_length_atIndex_(block, len(block), at)
            bound[at] = block

    def _commit(self, command: MTLCommandBuffer, encoder: MTLComputeCommandEncoder) -> None:
        """End the encoding, commit the buffer and leave none open. The caller holds the lock."""
        encoder.endEncoding()
        command.commit()
        self._command = self._encoder = self._pipeline = None
        self._bound, self._count = {}, 0

    def _open(self) -> tuple[MTLCommandBuffer, MTLComputeCommandEncoder]:
        """The open command buffer and its encoder, made when none is open. The caller holds the lock."""
        if (command := self._command) is None or (encoder := self._encoder) is None:
            command = self._command = self._queue.commandBuffer()
            encoder = self._encoder = command.computeCommandEncoder()
        return command, encoder

    def append(self, dispatch: Dispatch) -> MTLCommandBuffer:
        """Encode `dispatch` into the open command buffer and return that buffer.

        A buffer is opened when none is, and committed once it holds `BATCH` dispatches."""
        with self._lock:
            command, encoder = self._open()
            self._bind(encoder, dispatch)
            encoder.dispatchThreadgroups_threadsPerThreadgroup_(*dispatch.sizes)
            self._count += 1
            if self._count >= BATCH:
                self._commit(command, encoder)
            return command

    def commit(self, command: MTLCommandBuffer | None = None) -> MTLCommandBuffer | None:
        """Commit the open command buffer and return it, or None when none is open.

        Given `command`, the open buffer is committed only when it is that one."""
        with self._lock:
            if (open_command := self._command) is None or (command is not None and command is not open_command):
                return None
            assert self._encoder is not None  # opened with the command buffer
            self._commit(open_command, self._encoder)
            return open_command


class CommandFault(RuntimeError):
    """A command buffer the GPU faulted on. Its stream is quarantined behind it, and nothing its work wrote is read."""


class HostCopies:
    """The copies a stream owes the host, in the order of their launches. A marker runs each copy it covers, so a copy
    runs when its launch settles, whether or not its event was awaited."""

    def __init__(self) -> None:
        self._queued: deque[tuple[int, Callable[[], None]]] = deque()
        self._count = 0
        self._lock = threading.Lock()

    def queue(self, copy: Callable[[], None]) -> None:
        with self._lock:
            self._count += 1
            self._queued.append((self._count, copy))

    def cover(self) -> int:
        with self._lock:
            return self._count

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
    delivers in arrival order, and the counter the lanes bump for every line they emit. Only the count of the emitted
    lines is exact, so a difference from the delivered lines is a loss the log buffer made, and it is reported."""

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

    @property
    def log_state(self) -> MTLLogState:
        return self._state

    @property
    def counter(self) -> MTLBuffer:
        return self._counter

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

    def _deliver(self, subsystem: str, category: str, level: int, message: str) -> None:
        """The handler of the log state: keeps the line the device delivered, in the order the handler receives it."""
        with self._lock:
            self._lines.append(str(message))


def _write_fd1(text: str) -> None:
    """Write `text` to file descriptor 1 below Python's buffering, as the driver's printf writes it."""
    pending = memoryview(text.encode())
    while pending:
        pending = pending[os.write(1, pending) :]


class AppleEvent(Completion):
    """A point in the queue, resolved by the device's waiter once its marker completes. It runs the host copies queued
    before it and settles the launches its stream expected up to it, and raises what they report. A faulted command
    buffer quarantines its stream, so a copy or an error buffer behind the fault is never read."""

    def __init__(self, stream: AppleStream, command: MTLCommandBuffer, covered: int, copied: int, printed: int) -> None:
        super().__init__()
        self.stream, self.command = stream, command
        self.covered, self.copied, self.printed = covered, copied, printed

    def done(self) -> bool:
        return self.command.status() in (COMPLETED, FAULTED)

    @property
    def error(self) -> BaseException | None:
        """The failure this event delivers. A launch's failure is taken by the first wait, await or read of the event,
        so a second observer passes; a fault stays, since its stream is quarantined behind it."""
        with self._lock:
            error = self._error
            if error is not None and not isinstance(error, CommandFault):
                self._error = None
            return error

    def subscribe(self, callback: Callable[[], None]) -> bool:
        done = super().subscribe(callback)
        if not done:
            self.stream.device.waiter.watch(self)
        return done

    def _finish(self) -> None:
        self.stream.device.commands.commit(self.command)  # a launch's event may be the buffer still open
        self.command.waitUntilCompleted()
        if self.command.status() == FAULTED:
            fault = CommandFault(str(error) if (error := self.command.error()) is not None else "the GPU faulted")
            self.stream.flush_prints(
                self.printed
            )  # the lines a faulted launch printed before it stopped are still shown
            self.stream.quarantine(fault)
            raise fault
        self.stream.settle(self.covered, self.copied, self.printed)

    def elapsed_since(self, earlier: Event) -> float:
        if not isinstance(earlier, AppleEvent):
            raise TypeError(f"events of an Apple GPU are compared with each other, not with {type(earlier).__name__}")
        if not (self.done() and earlier.done()):
            raise RuntimeError("elapsed_since needs two events that have completed")
        return (self.command.GPUEndTime() - earlier.command.GPUEndTime()) * 1000.0


class AppleStream(Stream, MetalStream):
    """An in-order queue of work on an Apple GPU: launches, markers and host copies, ordered on the device's queue."""

    def __init__(self, device: AppleGPUDevice) -> None:
        self._device = device
        self._keeper = Keeper()
        self._expected = ExpectedLaunches()  # the launches with an error buffer that no marker has settled yet
        self._copies = HostCopies()  # the host copies the launches queued so far still owe
        self._prints = HostCopies()  # the flushes of the printed lines the launches queued so far still owe
        self._captured: list[Dispatch] | None = None  # the dispatches of the graph being captured, while one is
        debug.watch(self)

    @property
    def device(self) -> AppleGPUDevice:
        return self._device

    @property
    def capturing(self) -> bool:
        return self._captured is not None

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

    def submit(self, dispatch: Dispatch) -> MTLCommandBuffer | None:
        """Append `dispatch` to the device's open command buffer and return that buffer.

        A launch that prints carries its log state and a profiled one is timed alone, so each takes a command buffer
        of its own, after the open one."""
        if (captured := self._captured) is not None:
            captured.append(dispatch)
            return None
        if dispatch.sink is None and not is_observing():
            return self._device.commands.append(dispatch)
        return self._alone(dispatch)

    def _alone(self, dispatch: Dispatch) -> MTLCommandBuffer:
        """Encode `dispatch` in a command buffer of its own, committed after the open one, and return it."""
        self._device.commands.commit()
        command = self._command_buffer(dispatch.sink)
        encoder = command.computeCommandEncoder()
        encoder.setComputePipelineState_(dispatch.pipeline)
        self._bind(encoder, dispatch)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(*dispatch.sizes)
        encoder.endEncoding()
        command.commit()
        observe(command, dispatch.name, dispatch.grid, dispatch.threads, dispatch.shared_bytes)  # stamps the commit
        return command

    @staticmethod
    def _bind(encoder: MTLComputeCommandEncoder, dispatch: Dispatch) -> None:
        """Bind each buffer of a dispatch at its index and the argument block after them."""
        if dispatch.reached:  # the buffers the argument block names are not bound, so Metal needs them made resident
            encoder.useResources_count_usage_(list(dispatch.reached), len(dispatch.reached), USAGE)
        for index, buffer in enumerate(dispatch.buffers):
            encoder.setBuffer_offset_atIndex_(buffer, 0, index)
        if block := dispatch.block:
            encoder.setBytes_length_atIndex_(block, len(block), len(dispatch.buffers))

    def _command_buffer(self, sink: PrintSink | None) -> MTLCommandBuffer:
        """A command buffer of the queue, which carries the log state of `sink` when its launch prints."""
        if sink is None:
            return self._device.queue.commandBuffer()
        descriptor = Metal.MTLCommandBufferDescriptor.new()
        descriptor.setLogState_(sink.log_state)
        return self._device.queue.commandBufferWithDescriptor_(descriptor)

    def record(self) -> AppleEvent:
        self._refuse_capture("a marker")
        covers = self._expected.cover(), self._copies.cover(), self._prints.cover()  # before the marker is committed
        # the open command buffer is the marker when one is: the queue runs every earlier command before it
        if (command := self._device.commands.commit()) is None:
            command = self._device.queue.commandBuffer()
            command.commit()
        return self._mark(command, covers)

    def launched(self, command: MTLCommandBuffer | None) -> Event:
        """The event of the launch just submitted as `command`.

        The command buffer is the event, since the queue runs every earlier command before it: one command a launch
        where a marker after each cost a second (2.6 microseconds on the M4 Pro, 2026-11-15). It covers the reads,
        copies and prints queued so far, the launch's own among them."""
        if self.capturing:
            return Joined(())
        if command is None:
            return self.record()
        return self._mark(command, (self._expected.cover(), self._copies.cover(), self._prints.cover()))

    def _mark(self, command: MTLCommandBuffer, covers: tuple[int, int, int]) -> AppleEvent:
        event = AppleEvent(self, command, *covers)
        self._keeper.mark(event)
        return event

    def wait(self, event: Event) -> None:
        """Nothing is encoded: the event's command buffer is committed before any this stream queues from here on,
        as every stream appends to the device's one open buffer and commits in queue order."""
        self._refuse_capture("a wait on an event")
        if isinstance(event, Joined):  # a join is the markers of several streams: each one is checked and waited for
            for member in event.members:
                self.wait(member)
            return
        if not isinstance(event, AppleEvent):
            raise TypeError(f"an Apple stream waits for Apple events, not {type(event).__name__}")
        if event.stream.device is not self._device:
            raise ValueError(f"the event belongs to {event.stream.device.token}, not to {self._device.token}")

    def sync(self) -> None:
        self._refuse_capture("a sync")
        try:
            self.record().wait()
        finally:
            self.release()

    def keep_launch(self, name: str, arguments: tuple[Held, ...]) -> None:
        """Hold a launch's arguments until a marker after it has completed; the device reads them until then. A captured
        launch holds nothing: its graph keeps the buffers and pipelines it reads."""
        if self.capturing:
            return
        if self._keeper.keep(name, arguments):
            self.record()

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

    def release(self) -> None:
        self._keeper.release()

    def admit(self, name: str, arguments: tuple[HostArgument, ...]) -> None:
        """Refuse a launch before it is enqueued once its stream is quarantined."""
        self._keeper.admit(name, arguments)

    def quarantine(self, fault: CommandFault) -> None:
        """Refuse every later launch on this stream: its device faulted, and the fault is the cause."""
        self._keeper.quarantine(fault)

    def pending_launches(self) -> tuple[str, ...]:
        return self._keeper.pending()

    def expect(self, launch: PendingLaunch) -> None:
        self._expected.expect(launch)

    def defer_copy(self, copy: Callable[[], None]) -> None:
        """Queue a host copy that runs when a marker after it settles."""
        self._refuse_capture("a copy back to host memory")
        self._copies.queue(copy)

    def defer_print(self, flush: Callable[[], None]) -> None:
        """Queue the flush of a launch's printed lines, which runs when a marker after it settles."""
        self._refuse_capture("a print")
        self._prints.queue(flush)

    def flush_prints(self, printed: int) -> None:
        """Run the flushes of the printed lines queued up to `printed`, in launch order."""
        self._prints.run(printed)

    def settle(self, covered: int, copied: int, printed: int) -> None:
        """Flush the printed lines up to `printed`, run the host copies up to `copied`, then raise the failures of the
        launches expected up to `covered`."""
        self.flush_prints(printed)
        self._copies.run(copied)
        if (failure := self._expected.settle(covered)) is not None:
            raise failure

    def produced[A](self, arguments: Iterable[A]) -> None:
        for argument in arguments:  # a tensor is marked directly: a launch passes mostly tensors
            if isinstance(argument, MetalTensor):
                argument.producer = self
            else:
                for tensor in tensors(value_of(argument)):
                    tensor.producer = self


class AppleTensor[T: Scalar, R: Rank = Rank](MetalTensor, HostMemory, HostTensor[T, R, MetalStorage]):
    """Device memory in one shared-storage buffer, with its element type and the view that addresses it: dense for
    memory the device allocates, and the strides of the host array for one uploaded from a strided view. A transpose
    is a view over the same storage."""

    @property
    def device(self) -> AppleGPUDevice:
        """The Apple GPU whose memory this is."""
        return self._device

    def __init__[D: Scalar](
        self,
        device: AppleGPUDevice,
        buffer: MTLBuffer,
        dtype: type[D],
        view: ViewDescriptor,
        storage: MetalStorage | None = None,
    ) -> None:
        self._device, self._buffer, self.shape, self._view = device, buffer, view.shape, view
        # the element type is the type argument the caller promised, as in the CUDA device
        self.dtype = cast(type[T], dtype)
        self._element, self._host_dtype = from_sketch(dtype), numpy_dtype(dtype, CARD_NUMPY)
        self._storage = (
            MetalStorage(Allocation(provider=Provider.POOL, pool=device.token)) if storage is None else storage
        )

    def __repr__(self) -> str:
        return f"AppleTensor({self._host_dtype}{list(self.shape)} token {self._storage.token})"

    def _host_export(self) -> ArrayExport:
        """The shared bytes this tensor views, after the work that wrote them has settled on the launch stream, as
        `numpy()` waits. Unified memory is host memory, so the host reads the same bytes the GPU does."""
        refuse_sub_byte(self._element, self.device.target.arch, "export")
        stream = self.device.launch_stream()
        if self.producer is not None and self.producer is not stream:
            self.producer.record().wait()  # the producer's failures reach this export, as a blocking sync delivers them
        stream.sync()
        base = contents(self._buffer, self._view.end).ctypes.data
        return host_export(self, self._view, base, self.dtype, read_only=not self.permission.write)

    def _reshape(self, shape: tuple[int, ...]) -> AppleTensor[T]:
        return AppleTensor(self._device, self._buffer, self.dtype, self._view.reshape(shape), self._storage)

    def numpy(self, stream: AppleStream | None = None) -> np.ndarray:
        """Copy to a new numpy array in the view's strides, after the work that produced this tensor and the work
        queued on `stream` (default: the launch stream) have run. A failure of either raises here."""
        refuse_sub_byte(self._element, self._device.target.arch, "read back")
        stream = stream or self.device.launch_stream()
        require_stream_owner(stream.device, self.device)
        if self.producer is not None and self.producer is not stream:
            self.producer.record().wait()  # the producer's failures reach this read, as a blocking sync delivers them
        stream.sync()
        view, span = self._view, contents(self._buffer, self.nbytes).copy()
        return np.ndarray(
            self.shape, self._host_dtype, buffer=span, offset=view.byte_offset - view.start, strides=self.strides
        )

    def transpose(self, *axes: int) -> Self:
        """The axes permuted, reversed by default, over the same buffer: a view, so no bytes move and a write through
        either tensor lands in both."""
        return type(self)(self._device, self._buffer, self.dtype, self._view.transpose(axes or None), self._storage)


type Empty[T: Scalar] = (
    AppleTensor[T, L[1]] | AppleTensor[T, L[2]] | AppleTensor[FloatingPoint, L[1]] | AppleTensor[FloatingPoint, L[2]]
)


class AppleGPUDevice(Device, MetalDevice):
    """One Apple GPU: its Metal device, the command queue its streams share, the pipelines loaded for its programs and
    the shared buffers its tensors live in. Its adapter is its physical identity."""

    default_backend = metal

    def __init__(self, adapter: Adapter, alias: int, generation: int) -> None:
        if not isinstance(target := adapter.target, Apple):
            raise TypeError(f"{adapter.name} is not an Apple GPU, so no Metal device can open it")
        super().__init__(adapter, alias, generation)
        self.name = adapter.name
        self._mtl = _device_of(adapter.registry_id)
        self.queue: MTLCommandQueue = self._mtl.newCommandQueue()
        self.commands = CommandBatch(self.queue)  # the command buffer the launches of every stream append to
        self.settings.validate(target)
        self.waiter = Waiter(f"krn-metal-waiter-{alias}")
        self._default_stream = AppleStream(self)
        self._streams: weakref.WeakSet[AppleStream] = weakref.WeakSet()  # every other stream, for its sync
        self._streams_lock = threading.Lock()
        self._pipelines: dict[str, MTLComputePipelineState] = {}  # by program key
        # the storage of the tensors that have gone, kept for the next tensor of their size, as a caching allocator
        self.tensor_buffers = SharedBufferPool(self.buffer, idle=TENSORS_IDLE, budget=TENSORS_BUDGET)
        self._pipelines_lock = threading.Lock()

    @property
    def toolchain(self) -> str:
        """The macOS release and the Metal toolchain that builds this device's programs, so an upgraded toolchain is a
        new fingerprint."""
        return f"metal on macOS {platform.mac_ver()[0]} with {tool('metallib')}"

    @property
    def default_stream(self) -> AppleStream:
        return self._default_stream

    def launch_stream(self) -> AppleStream:
        """The stream launches go to: the current one of this thread or task, else the default stream."""
        self.require_current()
        match current_stream.get():
            case None:
                return self._default_stream
            case AppleStream() as stream:
                require_stream_owner(stream.device, self)
                return stream
        raise TypeError("the current stream belongs to another backend")

    def stream(self) -> AppleStream:
        self.require_current()
        stream = AppleStream(self)
        with self._streams_lock:
            self._streams.add(stream)
        return stream

    @overload
    def _empty[T: Scalar](self, dtype: type[T], length: int, /) -> AppleTensor[T, L[1]]: ...
    @overload
    def _empty[T: Scalar](self, dtype: type[T], *shape: int) -> AppleTensor[T, L[2]]: ...
    @overload
    def _empty(self, dtype: Selector, length: int, /) -> AppleTensor[FloatingPoint, L[1]]: ...
    @overload
    def _empty(self, dtype: Selector, *shape: int) -> AppleTensor[FloatingPoint, L[2]]: ...
    def _empty[T: Scalar](self, dtype: type[T] | Selector, *shape: int) -> Empty[T]:
        """Uninitialized memory in shared storage. A selector resolves for the target of this device."""
        return self._allocate(dtype, require_dims(shape))

    def _numpy_dtype[T: Scalar](self, dtype: type[T]) -> np.dtype:
        return numpy_dtype(dtype, CARD_NUMPY)

    def _upload[T: Scalar, R: Rank](
        self, array: np.ndarray, *, packed: bool = False, route: Route = Route.COPY, normalized: bool = False
    ) -> AppleTensor[T, R]:
        """A device copy of the span of `array`, which keeps the array's strides. The buffer is new, so no device work
        reads it yet and the copy is made at once, on the host."""
        self.require_current()
        element = host_element(array, self.target.arch, packed)
        if element.sub_byte:
            view, image = packed_image(array, element, "metal memory", "metal")
        else:
            view = metal_view(array)
            image = _span_of(array, view.span_bytes)
        allocation = Allocation(provider=Provider.POOL, pool=self.token, route=route, normalized=normalized)
        tensor: AppleTensor[T, R] = AppleTensor(
            self, self.buffer(max(view.span_bytes, 1)), to_sketch(element), view, MetalStorage(allocation)
        )
        contents(tensor.buffer, view.span_bytes)[:] = image
        return tensor

    def _import_dlpack[T: Scalar, R: Rank](
        self, source: SupportsDLPack, dtype: type[T], *, write: bool = False, copy: bool = False
    ) -> AppleTensor[T, R]:
        """A device tensor over the memory of the host array `source` exports, with no copy. Metal shares host memory
        only as whole pages, so the array must be contiguous, page aligned and a whole number of pages, and a write
        needs it writable; the producer and its array stay alive as long as the tensor does. Where Metal cannot share
        it, `copy` permits a read-only snapshot of the bytes, which never takes a write: a copy cannot carry it back."""
        self.require_current()
        refuse_sub_byte(from_sketch(dtype), self.target.arch, "import")
        array, arch = np.from_dlpack(source), self.target.arch
        if array.dtype != numpy_dtype(dtype, CARD_NUMPY):
            raise TargetError(
                "from_dlpack",
                arch,
                f"the array holds {array.dtype}, not the dtype the import names",
                "name the dtype the array holds, or copy it with krn.tensor(x) to convert it",
            )
        reason = share_reason(array, write, mmap.PAGESIZE)
        if reason is None:
            return self._share(source, array, dtype, write)
        if not copy or write:
            raise TargetError("from_dlpack", arch, reason, instead_of_sharing(write))
        return self._snapshot(array, dtype)

    def _share[T: Scalar, R: Rank](
        self, source: SupportsDLPack, array: np.ndarray, dtype: type[T], write: bool
    ) -> AppleTensor[T, R]:
        """The buffer over the array's own pages: no copy, and the storage holds the producer and its array."""
        buffer = self._mtl.newBufferWithBytesNoCopy_length_options_deallocator_(
            (ctypes.c_char * array.nbytes).from_address(array.ctypes.data),
            array.nbytes,
            Metal.MTLResourceStorageModeShared,
            None,
        )
        if buffer is None:
            raise TargetError(
                "from_dlpack", self.target.arch, "Metal refused to share the memory", "copy it with krn.tensor(x)"
            )
        allocation = Allocation(
            provider=Provider.IMPORTED, pool="host", producer=type(source).__name__, route=Route.VIEW
        )
        storage = MetalStorage(allocation, Permission(write=write, borrowed=True))
        storage.held = (source, array)
        return AppleTensor(self, buffer, dtype, metal_view(array), storage)

    def _snapshot[T: Scalar, R: Rank](self, array: np.ndarray, dtype: type[T]) -> AppleTensor[T, R]:
        """A read-only copy of the array's bytes in new shared storage, the copy `from_dlpack` grants and krn owns."""
        view = metal_view(array)
        buffer = self.buffer(max(view.span_bytes, 1))
        contents(buffer, view.span_bytes)[:] = _span_of(array, view.span_bytes)
        storage = MetalStorage(
            Allocation(provider=Provider.POOL, pool=self.token, route=Route.DLPACK), Permission(write=False, copy=True)
        )
        return AppleTensor(self, buffer, dtype, view, storage)

    def copy_bytes(
        self, destination: Tensor, source: Tensor, nbytes: int, *, after: Event, destination_offset: int = 0
    ) -> Event:
        """The first `nbytes` bytes of `source` written into `destination` at `destination_offset`, once `after` has
        resolved and the work that wrote `source` has run. Metal shares buffer memory with the host, so the copy moves
        the bytes on the host and holds it for their length: no blit is built."""
        self.require_current()
        if not isinstance(destination, AppleTensor) or not isinstance(source, AppleTensor):
            raise TypeError("a byte copy on the Apple GPU takes two Apple GPU tensors")
        require_byte_range(destination.nbytes, source.nbytes, nbytes, destination_offset)
        after.wait()
        if source.producer is not None:
            source.producer.record().wait()
        target = contents(destination.buffer, destination.nbytes)
        target[destination_offset : destination_offset + nbytes] = contents(source.buffer, source.nbytes)[:nbytes]
        return Joined(())

    def copy_out(self, destination: np.ndarray, source: Tensor) -> AppleEvent:
        """The copy of `source` back into the array `_upload` copied it from. It runs when the event settles, which
        is after the work queued before it, so the array holds the kernel's writes once the event is done."""
        self.require_current()
        if not isinstance(source, AppleTensor) or source.device is not self:
            raise TypeError(f"a copy back to host memory takes a tensor of {self.name}, not {type(source).__name__}")
        stream = self.launch_stream()
        stream.defer_copy(partial(_copy_back, destination, source))
        return stream.record()

    def record(self) -> Event:
        """A marker after the work queued so far on every stream of the device, joined into one awaitable event."""
        return Joined([stream.record() for stream in self._every_stream()])

    def sync(self) -> None:
        """Block until the work queued so far on every stream has run, then raise the failures of all of them, and
        release the holds of the launches it finished."""
        try:
            super().sync()
        finally:
            for stream in self._every_stream():
                stream.release()

    def buffer(self, nbytes: int) -> MTLBuffer:
        """A buffer of `nbytes` in shared storage."""
        if (buffer := self._mtl.newBufferWithLength_options_(nbytes, Metal.MTLResourceStorageModeShared)) is None:
            raise MemoryError(f"Metal refused a buffer of {nbytes} bytes of shared memory on {self.name}")
        return buffer

    def load(self, program: Program) -> MTLComputePipelineState:
        """The pipeline of `program` on this card, built on the first call for its key and kept after."""
        with self._pipelines_lock:
            if (pipeline := self._pipelines.get(program.key)) is None:
                pipeline = self._pipelines[program.key] = self._pipeline(program)
            return pipeline

    def print_sink(self, name: str) -> AppleLines:
        """The sink of one launch of kernel `name`: a log state and a line counter of its own."""
        return AppleLines(self, name)

    def _pipeline(self, program: Program) -> MTLComputePipelineState:
        """The compute pipeline of `program`, made from its metallib on this device with indirect command buffers
        supported, so a graph can encode it. Metal's own message names what it refused, and a refusal raises it rather
        than running without the pipeline."""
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
        return pipeline

    @property
    def mtl(self) -> MTLDevice:
        """The Metal device object, which builds the indirect command buffers of this device's graphs."""
        return self._mtl

    def capture[**P](self, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        """Record the launches `fn` makes on a stream of their own, into an indirect command buffer that replays them
        with the arguments they were recorded with."""
        stream = self.stream()
        with stream:
            dispatches = stream.capture(lambda: fn(*args, **kwargs))
        return MetalReplay(self, MetalGraph(self, dispatches), *args, **kwargs)

    def _allocate[T: Scalar](self, dtype: type[T] | Selector, shape: tuple[int, ...]) -> AppleTensor[T, L[2]]:
        resolved = dtype.resolve(self.target) if isinstance(dtype, Selector) else dtype
        refuse_sub_byte(from_sketch(resolved), self.target.arch, "allocate")
        element = numpy_dtype(resolved, CARD_NUMPY)
        view = ViewDescriptor.contiguous(
            shape, itemsize=element.itemsize, dtype=dtype_name(element), owner="metal memory", device="metal"
        )
        storage = MetalStorage(Allocation(provider=Provider.POOL, pool=self.token))
        nbytes = max(view.span_bytes, 1)
        buffer = self.tensor_buffers.lease(nbytes)
        # the storage outlives every view and every launch that reads it, so its buffer is idle once it has gone
        weakref.finalize(storage, self.tensor_buffers.give, nbytes, buffer)
        return AppleTensor(self, buffer, resolved, view, storage)

    def _every_stream(self) -> list[AppleStream]:
        """The default stream, then every other stream of the device."""
        with self._streams_lock:
            return [self._default_stream, *self._streams]


def metal_view(array: np.ndarray) -> ViewDescriptor:
    """The view a device copy of `array` takes: its shape, byte strides and writability over a span from byte 0, since
    the upload copies the span from the array's first element."""
    return replace(host_view(array, Lowering.METAL), byte_offset=0, owner="metal memory", device="metal")


def _span_of(array: np.ndarray, nbytes: int) -> np.ndarray:
    """The `nbytes` of a host array's memory from its first element, as a view of that memory."""
    return np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(array.ctypes.data))


def _copy_back(destination: np.ndarray, source: AppleTensor) -> None:
    """The span of a device tensor written back over the host array it was uploaded from."""
    _span_of(destination, source.nbytes)[:] = contents(source.buffer, source.nbytes)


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
        "fix the construct the log names in the printed AIR, which KRN_DEBUG_KEEP=source saves",
        log,
    )


DEVICE = AppleGPUDevice  # the class `krn.runtime.api` builds the Apple GPUs with
