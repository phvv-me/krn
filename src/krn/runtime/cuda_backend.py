"""The CUDA device of the runtime: its context, streams, events and stream-ordered memory over `cuda.core`.

A launch on this device runs on its default backend, cuda-python (`krn.backends.cuda_python`), unless a backend is
configured. That backend has libNVVM compile the printed NVVM IR to a cubin, which `cuda.core` loads, and launches it on
a stream of this device. The stream keeps each launch's arguments and error buffer until a marker after the launch
settles them, so a failure reaches the caller at its next sync, event wait or host read of a written tensor.

Memory is stream ordered: a tensor is valid on the stream that allocated it and on any stream that waited for an event
recorded after the allocation, and it returns to the pool on its allocation stream when the last reference goes.
"""

import ctypes
import logging
import math
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import fields, is_dataclass
from types import CapsuleType
from typing import Literal as L
from typing import NoReturn, Self, cast, overload

import numpy as np

from .. import Tensor, debug
from .._devices.access import require_stream_owner
from .._devices.allocation import Allocation, Provider, Route
from .._devices.owner import DLDevice, negotiate_stream
from .._internals.cuda.buffer import DeviceBuffer
from .._internals.cuda.dlpack import KDL_CUDA, dense_byte_strides, is_dense, take
from .._internals.cuda.graph import CUDAGraph
from .._internals.cuda.native_buffer import NativeBuffer
from .._internals.cuda.native_device import NativeDevice
from .._internals.cuda.native_event import NativeEvent
from .._internals.cuda.native_kernel import NativeKernel
from .._internals.cuda.native_stream import NativeStream
from .._internals.cuda.toolchain import installed_toolchain
from .._internals.driver import CUDAError
from .._internals.layout import ViewDescriptor
from ..backends import cuda_python
from ..backends._cuda_python import ContextDevice, Program, core_stack
from ..compiler.dtypes import from_sketch, to_sketch
from ..errors import Span, TargetError
from ..exceptions import ExpectedLaunches, PendingLaunch
from ..exceptions.device_trap import breakpoint_fault
from ..facts.targets import NV
from ..frontend.memory import SupportsDLPack
from ..frontend.tile import Rank
from ..hw.devices.base import Adapter
from ..lib.host_tensor import HostTensor
from ..profile.enums import SpanKind
from ..profile.launches import marked
from ..types.numbers.floating import FloatingPoint, Selector
from ..types.numbers.scalar import Scalar
from .api import require_byte_range
from .arguments import (
    CARD_NUMPY,
    Argument,
    _layout,
    dtype_name,
    host_element,
    numpy_dtype,
    packed_image,
    refuse_sub_byte,
    require_dims,
)
from .completion import Completion, Held, Joined, Keeper, Passed, Waiter, outcome
from .constants import LAYOUTS_KEPT
from .cuda_context import ThreadContext
from .cuda_launch import Value, device_view
from .host import Device, Event, Graph, Stream, current_stream
from .permission import Permission
from .recorded_graph import RecordedGraph
from .storage import TensorStorage

log = logging.getLogger(__name__)


type ArrayInterface = dict[str, int | str | tuple[int, ...] | tuple[int, bool] | None]
type Empty[T: Scalar] = (
    CUDATensor[T, L[1]] | CUDATensor[T, L[2]] | CUDATensor[FloatingPoint, L[1]] | CUDATensor[FloatingPoint, L[2]]
)


class CUDAEvent(Completion):
    """A point in a stream that records the device clock, so `elapsed_since` works between any two.

    It settles the launches its stream expected up to its marker, and raises what they report. An event whose launches
    are not settled here stays unsettled in the stream until a later marker settles them, so dropping it loses nothing.
    An event with subscribers is settled by the device's waiter, which blocks in the event's blocking sync and raises
    what its launches report; `wait` is `Completion.wait`.
    """

    def __init__(
        self, device: CUDADevice, core: NativeEvent, expected: ExpectedLaunches, covered: int, keeper: Keeper
    ) -> None:
        super().__init__()
        self.device, self.core, self.expected, self.covered, self.keeper = device, core, expected, covered, keeper

    def done(self) -> bool:
        self.device.activate()
        return self.core.done()

    @property
    def error(self) -> BaseException | None:
        """The failure this event delivers. A launch's failure is taken by the first wait, await or read of the event,
        as a LaneEvent takes its failures, so a second observer passes; a device fault stays, since its stream is
        quarantined behind it."""
        with self._lock:
            error = self._error
            if error is not None and not isinstance(error, CUDAError):
                self._error = None
            return error

    def subscribe(self, callback: Callable[[], None]) -> bool:
        done = super().subscribe(callback)
        if not done:
            self.device.waiter.watch(self)
        return done

    def _finish(self) -> None:
        """Block until the work before this event is done, then raise the failure its launches report. A status error
        is a fault: the stream is quarantined and no error buffer is read, since the device may still write to them."""
        self.device.activate()
        try:
            self.core.sync()
        except CUDAError as fault:
            self.keeper.quarantine(fault)
            if (explained := breakpoint_fault(fault, self.device.trapped(self.keeper.pending()))) is not None:
                raise explained from fault
            raise
        if (failure := self.expected.settle(self.covered)) is not None:
            raise failure

    def elapsed_since(self, earlier: Event) -> float:
        if not isinstance(earlier, CUDAEvent):
            raise TypeError(f"events of a CUDA device are compared with each other, not with {type(earlier).__name__}")
        if not (self.done() and earlier.done()):
            raise RuntimeError("elapsed_since needs two events that have completed")
        return self.core.elapsed_since(earlier.core)


class CUDAStream(Stream):
    """An in-order queue of device work. `handle` is the CUstream as an integer, for libraries that take a stream."""

    def __init__(self, device: CUDADevice, core: NativeStream) -> None:
        self._device = device
        self.core, self.handle = core, core.handle
        self._keeper = Keeper()
        self._expected = ExpectedLaunches()  # the launches with an error buffer no marker has settled yet

        debug.watch(self)

    @property
    def device(self) -> CUDADevice:
        return self._device

    def __cuda_stream__(self) -> tuple[int, int]:
        """The protocol of `cuda.core` and of torch's `ExternalStream`: (version, CUstream)."""
        return 0, self.handle

    @property
    def capturing(self) -> bool:
        self.device.activate()
        return self.core.capturing

    def describe(self) -> dict[str, debug.Json]:
        return {"type": "CUDAStream", "handle": self.handle, "capturing": self.capturing}

    def copying(self, kind: SpanKind, nbytes: int) -> AbstractContextManager[None]:
        """The launch span of one copy this stream issues, recorded only by a profiling session that collects spans."""
        return marked(f"copy {kind}", self.device.target.arch, id(self), lambda: self.handle, kind=kind, nbytes=nbytes)

    def keep_launch(self, name: str, arguments: tuple[Held, ...]) -> None:
        """Hold a launch's arguments until a marker after it has completed; the device reads them until then."""
        if self._keeper.keep(name, arguments) and not self.capturing:
            self.record()

    def release(self) -> None:
        self._keeper.release()

    def admit(self, name: str, arguments: tuple[Held, ...]) -> None:
        """Refuse a launch before it is enqueued once its stream is quarantined."""
        self._keeper.admit(name, arguments)

    def quarantine(self, fault: CUDAError) -> None:
        """Refuse every later launch on this stream: its device faulted, and the fault is the cause."""
        self._keeper.quarantine(fault)

    def note_traps(self, name: str, sites: tuple[Span, ...]) -> None:
        """Record the breakpoint sites of a launched kernel, so a fault of its launches names them."""
        if sites:
            self.device.traps[name] = sites

    def pending_launches(self) -> tuple[str, ...]:
        return self._keeper.pending()

    def take_kept(self) -> tuple[Held, ...]:
        """The holds a capture kept since it began, for the graph that replays them."""
        return tuple(held for _, arguments in self._keeper.take_open() for held in arguments)

    def expect(self, launch: PendingLaunch) -> None:
        """Keep this launch's error buffer until a marker after it settles it: a sync, an event wait or a read of
        a tensor it wrote. The stream holds it until then, so a failure is never dropped with an unwaited event."""
        self._expected.expect(launch)

    def seal(self) -> tuple[Passed, int]:
        """Mark the launches queued so far for a wait on the whole device the caller makes next.

        Their holds wait on the marker, and the number is the newest launch whose error buffer the wait covers, so a
        launch another thread queues after the seal is neither released nor settled by it."""
        marker = Passed()
        self._keeper.mark(marker)
        return marker, self._expected.cover()

    def passed(self, marker: Passed, covered: int) -> Exception | None:
        """Release and settle what `seal` marked, once the wait on the device has returned."""
        marker.resolve()
        self._keeper.release()
        return self._expected.settle(covered)

    def record(self) -> CUDAEvent:
        self.device.activate()
        event = CUDAEvent(
            self.device,
            self.core.record(),
            self._expected,
            self._expected.cover(),
            self._keeper,
        )
        if not self.capturing:  # a capture's events cannot be queried, and a graph holds its own arguments
            self._keeper.mark(event)
        return event

    def wait(self, event: Event) -> None:
        if isinstance(event, Joined):  # a join is the markers of several streams: wait for each of them
            for member in event.members:
                self.wait(member)
            return
        if not isinstance(event, CUDAEvent):
            raise TypeError(f"a CUDA stream waits for CUDA events, not {type(event).__name__}")
        self.device.activate()
        self.core.wait(event.core)

    def produced[A](self, arguments: Iterable[A]) -> None:
        """Make this stream the producer of every tensor the arguments pass, since a launch may write them.

        An argument that passes no tensor is skipped, so the caller may pass every argument of a launch."""
        for argument in arguments:  # a tensor is marked directly: a launch passes mostly tensors
            if isinstance(argument, CUDATensor):
                argument.producer = self
            else:
                for tensor in _tensors_of(argument):
                    tensor.producer = self

    def sync(self) -> None:
        try:
            self.record().wait()  # the marker delivers the failures of the launches before it, as an await does
        finally:
            self.release()


class _Storage(TensorStorage):
    """The record that a tensor and each view of it share: the stream whose queued work last wrote the buffer, so a
    write through any view is seen by every read of it."""

    def __init__(self, allocation: Allocation, permission: Permission | None = None) -> None:
        super().__init__(allocation, permission)
        self.producer: CUDAStream | None = None


class CUDATensor[T: Scalar, R: Rank = Rank](HostTensor[T, R, _Storage]):
    """Device memory with its element type and the view that addresses it: dense for memory the device allocates, and
    the strides of the host array for one uploaded from a strided view. Strides are in bytes, as numpy's are. A
    transpose is a view over the same buffer."""

    @property
    def __array_interface__(self) -> NoReturn:
        raise self._host_refusal("__array_interface__")

    @property
    def __cuda_array_interface__(self) -> ArrayInterface:
        return {
            "version": 3,
            "shape": self.shape,
            "typestr": self._host_dtype.str,
            "data": (self.pointer + self._view.byte_offset, not self._view.writable),
            "strides": self.strides,
        }

    @property
    def device(self) -> CUDADevice:
        """The CUDA device whose memory this is."""
        return self._device

    @property
    def pointer(self) -> int:
        return self.buffer.handle

    @property
    def producer(self) -> CUDAStream | None:
        """The stream whose queued work last wrote this storage, which every view of it shares."""
        return self._storage.producer

    @producer.setter
    def producer(self, stream: CUDAStream | None) -> None:
        self._storage.producer = stream

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> NoReturn:
        raise self._host_refusal("numpy array")

    def __buffer__(self, flags: int) -> NoReturn:
        raise self._host_refusal("the buffer protocol")

    def __dlpack__(
        self,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> CapsuleType:
        """The tensor as a DLPack capsule, so a library that reads DLPack (CuTe DSL) takes this memory without a copy.
        The export keeps this tensor's allocation alive until the consumer releases it. It is the legacy record, which
        every DLPack consumer reads whatever version it asked for; a request for another device or a copy is refused."""
        if dl_device is not None and tuple(dl_device) != (KDL_CUDA, self.device.ordinal):
            raise BufferError(f"this tensor is on CUDA device {self.device.ordinal}, not {tuple(dl_device)}")
        if copy:
            raise BufferError("this export shares card memory and makes no copy: pass copy=None or copy=False")
        refuse_sub_byte(self._element, self.device.target.arch, "export")
        return DeviceBuffer(
            address=self.pointer + self._view.byte_offset,
            view=self._view,
            owner=self.buffer,
            device=self.device.ordinal,
        ).__dlpack__(stream=stream)

    def __dlpack_device__(self) -> tuple[int, int]:
        return KDL_CUDA, self.device.ordinal

    def __init__[D: Scalar](
        self,
        device: CUDADevice,
        buffer: NativeBuffer,
        dtype: type[D],
        view: ViewDescriptor,
        storage: _Storage | None = None,
    ) -> None:
        self._device, self.buffer, self.shape, self._view = device, buffer, view.shape, view
        # the element type is the type argument the caller promised, as in a CPUTensor
        self.dtype = cast(type[T], dtype)
        self._element, self._host_dtype = from_sketch(dtype), numpy_dtype(dtype, CARD_NUMPY)
        self._storage = _Storage(Allocation(provider=Provider.POOL, pool=device.token)) if storage is None else storage

    def __repr__(self) -> str:
        return f"CUDATensor({self._host_dtype}{list(self.shape)} at {self.pointer:#x})"

    def _host_refusal(self, protocol: str) -> TargetError:
        """The named refusal of a host protocol on card memory, which the host cannot map."""
        return TargetError(
            protocol,
            self.device.target.arch,
            f"a tensor on {self.device.name} lives in card memory, which the host cannot read",
            "copy it with numpy(), which waits for the work that produced it, or export it through __dlpack__",
        )

    def _reshape(self, shape: tuple[int, ...]) -> CUDATensor[T]:
        return CUDATensor(self._device, self.buffer, self.dtype, self._view.reshape(shape), self._storage)

    def numpy(self, stream: CUDAStream | None = None) -> np.ndarray:
        """Copy to a new numpy array in the view's strides, after the work that produced this tensor and the work queued
        on `stream` (default: the launch stream) have run. A producer on another stream is waited for, not merely the
        reading stream. A strided upload therefore reads back as the same view."""
        refuse_sub_byte(self._element, self.device.target.arch, "read back")
        stream = stream or self.device.launch_stream()
        require_stream_owner(stream.device, self.device)
        self.device.activate()
        if self.producer is not None and self.producer is not stream:
            marker = self.producer.record()
            marker.wait()  # the producer's failures reach this read, as a blocking sync delivers them; NEEDS CUDA RUN
            stream.wait(marker)
        view, span = self._view, np.empty(self.nbytes, np.uint8)
        with stream.copying(SpanKind.D2H, self.nbytes):
            stream.core.read_to_host(span.ctypes.data, self.pointer + view.start, self.nbytes)
        stream.sync()
        return np.ndarray(
            self.shape, self._host_dtype, buffer=span, offset=view.byte_offset - view.start, strides=self.strides
        )

    def transpose(self, *axes: int) -> Self:
        """The axes permuted, reversed by default, over the same buffer: a view, so no bytes move and a write through
        either tensor lands in both."""
        return type(self)(self._device, self.buffer, self.dtype, self._view.transpose(axes or None), self._storage)


def native(argument: Argument | Value) -> Value:
    """An argument as the packer wants it: numbers, tensors, and mappings for structs."""
    match argument:
        case CUDATensor() | int() | float():
            return argument
        case np.generic():
            return argument.item()
        case Scalar():
            return argument.value
        case Mapping():
            return {name: native(value) for name, value in argument.items()}
        case _ if is_dataclass(argument) and not isinstance(argument, type):
            return {name: native(getattr(argument, name)) for name, const in _layout(type(argument)) if not const}
        case _:
            raise TypeError(f"{argument!r} is not an argument a CUDA kernel takes")


def _tensors_of[A](argument: A) -> Iterator[CUDATensor]:
    """The tensors a value passes: itself, or those among a struct's fields or a mapping's values.

    Any other value passes none."""
    match argument:
        case CUDATensor():
            yield argument
        case Mapping():
            yield from (tensor for value in argument.values() for tensor in _tensors_of(value))
        case _ if is_dataclass(argument) and not isinstance(argument, type):
            yield from (tensor for field in fields(argument) for tensor in _tensors_of(getattr(argument, field.name)))


def pinned(device: CUDADevice, nbytes: int) -> np.ndarray:
    """Page-locked host memory of `nbytes`, allocated in the device's context. A device-to-host copy into it returns at
    once and lands in stream order. The memory is released when the array is collected, on any thread."""
    address = device.native.pinned(nbytes)
    memory = np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(address))
    weakref.finalize(memory, _free_pinned, device, address)
    return memory


def _free_pinned(device: CUDADevice, address: int) -> None:
    """Free on the collecting thread, which may hold another device's context, so the owner's is bound first."""
    device.native.free_pinned(address)


class CUDAReplay[**P](RecordedGraph[P]):
    """A captured CUDA graph with the arguments it was recorded with, replayed on its device's launch stream."""

    kind = "CUDA"

    def __init__(self, device: CUDADevice, graph: CUDAGraph, *args: P.args, **kwargs: P.kwargs) -> None:
        super().__init__(device.target.arch, *args, **kwargs)
        self.device, self.graph = device, graph

    def _queue(self, *args: P.args, **kwargs: P.kwargs) -> CUDAStream:
        stream = self.device.launch_stream()
        self.graph.launch(stream.core)
        stream.keep_launch("graph", (self.graph,))
        stream.produced((*args, *kwargs.values()))
        return stream


class CUDADevice(Device, ContextDevice):
    """One NVIDIA GPU: its streams, its stream-ordered memory and the programs loaded into its context. Its adapter is
    its physical identity, so two cards of one architecture are two devices with their own context and memory."""

    default_backend = cuda_python  # no backend configured: libNVVM compiles the NVVM IR, cuda.core launches the cubin

    def __init__(self, adapter: Adapter, alias: int, generation: int) -> None:
        if not isinstance(target := adapter.target, NV) or (ordinal := adapter.ordinal) is None:
            raise TypeError(f"{adapter.name} is not an NVIDIA GPU with a CUDA ordinal, so no CUDA device can open it")
        super().__init__(adapter, alias, generation)
        self.nv, self._ordinal = target, ordinal
        self._stack = core_stack()
        self._stack.initialize()
        self._native = self._stack.device(ordinal)
        self._layouts: dict[tuple[int, tuple[int, ...]], tuple[ViewDescriptor, int]] = {}
        self._context = ThreadContext(self._native.set_current, self._stack.current_context)
        self._programs: dict[str, NativeKernel] = {}  # the kernels loaded into this context, by program key
        self._opted_in: set[str] = set()  # the programs whose dynamic shared limit this card has raised
        self._programs_lock = threading.Lock()
        native = self.native
        found = native.compute_capability[0] * 10 + native.compute_capability[1]
        if target.sm != found:
            raise CUDAError(f"target {target.arch} does not run on {native.name}, which is sm_{found}")
        self.name, self.cooperative = native.name, native.cooperative_launch
        self.settings.validate(target)
        self.waiter = Waiter(f"krn-cuda-waiter-{ordinal}")
        self._default_stream = CUDAStream(self, native.create_stream())
        # every other stream of the device, for its sync; the default stream is held above
        self._streams: weakref.WeakSet[CUDAStream] = weakref.WeakSet()
        self._streams_lock = threading.Lock()
        self.traps: dict[str, tuple[Span, ...]] = {}  # the breakpoint sites of each launched kernel, by name

    @property
    def ordinal(self) -> int:
        """The CUDA ordinal the driver and cuda.core address this card by."""
        return self._ordinal

    def activate(self) -> None:
        """Bind the device's context to the calling thread unless it is already current there. Each driver call the
        device makes starts with this, except those that reach the device library through `native`, which binds
        it first."""
        self._context.activate()

    @property
    def native(self) -> NativeDevice:
        """The device library's object of this GPU, whose context is bound to the calling thread."""
        self.activate()
        return self._native

    def load(self, program: Program) -> NativeKernel:
        """The kernel of `program` in this card's context, loaded on the first call for its key and kept after."""
        with self._programs_lock:
            if (native := self._programs.get(program.key)) is None:
                self.activate()
                native = self._programs[program.key] = self._stack.kernel(program.cubin, program.kernel.name)
            return native

    def opt_in(self, program: Program, nbytes: int) -> None:
        """Raise the dynamic shared limit of `program` on this card to `nbytes`, once for its key. The occupancy reads
        that size a launch come after this, so they query the function as it will be launched."""
        native = self.load(program)
        with self._programs_lock:
            if program.key not in self._opted_in:
                self.activate()
                native.raise_dynamic_shared_limit(self.ordinal, nbytes)
                self._opted_in.add(program.key)

    @property
    def default_stream(self) -> CUDAStream:
        return self._default_stream

    @property
    def toolchain(self) -> str:
        """The NVIDIA toolchain that builds this device's programs, so an upgraded libNVVM or cuda.core is a new
        fingerprint."""
        return installed_toolchain()

    def stream(self) -> CUDAStream:
        self.require_current()
        stream = CUDAStream(self, self.native.create_stream())
        with self._streams_lock:
            self._streams.add(stream)
        return stream

    def dlpack_stream(self) -> int | None:
        return self.launch_stream().handle

    def launch_stream(self) -> CUDAStream:
        """The stream launches go to: the current one of this thread or task, else the default stream."""
        self.require_current()
        match current_stream.get():
            case None:
                return self._default_stream
            case CUDAStream() as stream:
                require_stream_owner(stream.device, self)
                return stream
        raise TypeError("the current stream belongs to another backend")

    def graph[**P](self, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        """Record the launches `fn` makes on a stream of their own, into a CUDA graph that replays them with the
        arguments they were recorded with. A configured backend records its own graphs."""
        if self._backend() is not cuda_python:
            return super().graph(fn, *args, **kwargs)
        stream = self.stream()
        with stream:
            graph = CUDAGraph.capture(stream.core, lambda: fn(*args, **kwargs), stream.take_kept)
        return CUDAReplay(self, graph, *args, **kwargs)

    @overload
    def _empty[T: Scalar](self, dtype: type[T], length: int, /) -> CUDATensor[T, L[1]]: ...
    @overload
    def _empty[T: Scalar](self, dtype: type[T], *shape: int) -> CUDATensor[T, L[2]]: ...
    @overload
    def _empty(self, dtype: Selector, length: int, /) -> CUDATensor[FloatingPoint, L[1]]: ...
    @overload
    def _empty(self, dtype: Selector, *shape: int) -> CUDATensor[FloatingPoint, L[2]]: ...
    def _empty[T: Scalar](self, dtype: type[T] | Selector, *shape: int) -> Empty[T]:
        """Uninitialized memory allocated on the launch stream. A selector resolves for the target of this device."""
        return self._allocate(dtype, require_dims(shape), self.launch_stream())

    def _numpy_dtype[T: Scalar](self, dtype: type[T]) -> np.dtype:
        return numpy_dtype(dtype, CARD_NUMPY)

    def _upload[T: Scalar, R: Rank](
        self,
        array: np.ndarray,
        stream: CUDAStream | None = None,
        *,
        packed: bool = False,
        route: Route = Route.COPY,
        normalized: bool = False,
    ) -> CUDATensor[T, R]:
        """A device copy of the span of `array`, enqueued on `stream` (default: the launch stream). The tensor keeps the
        array's strides, so a strided view is copied as it is, never densified on the host. The memory is allocated on
        that same stream, so the allocation and the copy that fills it are ordered without a cross-stream wait."""
        self.require_current()
        stream = stream or self.launch_stream()
        require_stream_owner(stream.device, self)
        self.activate()
        element = host_element(array, self.target.arch, packed)
        if element.sub_byte:
            view, source = packed_image(array, element, "cuda memory", "cuda")
        else:
            view, source = device_view(array), array
        memory = self._memory(max(view.span_bytes, 1), stream)
        allocation = Allocation(provider=Provider.POOL, pool=self.token, route=route, normalized=normalized)
        tensor: CUDATensor[T, R] = CUDATensor(self, memory, to_sketch(element), view, _Storage(allocation))
        with stream.copying(SpanKind.H2D, view.span_bytes):
            stream.core.upload(tensor.pointer, source.ctypes.data, view.span_bytes)
        stream.keep_launch("upload", (source, tensor))  # the copy reads the host source until it completes
        stream.produced((tensor,))
        return tensor

    def copy_bytes(
        self, destination: Tensor, source: Tensor, nbytes: int, *, after: Event, destination_offset: int = 0
    ) -> CUDAEvent:
        """A device-to-device copy on the current stream, ordered after `after` and after the last write to `source`
        on another stream. NEEDS CUDA RUN: written without a device, so it is unverified until silo runs it."""
        self.require_current()
        if not isinstance(destination, CUDATensor) or not isinstance(source, CUDATensor):
            raise TypeError(
                f"a CUDA byte copy takes CUDA tensors, not {type(destination).__name__} and {type(source).__name__}"
            )
        if destination.device is not self or source.device is not self:
            raise ValueError("CUDA byte copies must stay on the device that owns both tensors")
        require_byte_range(destination.nbytes, source.nbytes, nbytes, destination_offset)
        stream = self.launch_stream()
        require_stream_owner(stream.device, self)
        self.activate()
        stream.wait(after)
        if source.producer is not None and source.producer is not stream:
            stream.wait(source.producer.record())
        with stream.copying(SpanKind.D2D, nbytes):
            stream.core.copy(destination.pointer + destination_offset, source.pointer, nbytes)
        stream.keep_launch("copy_bytes", (source, destination))
        stream.produced((destination,))
        return stream.record()

    def copy_out(self, destination: np.ndarray, source: Tensor) -> CUDAEvent:
        """The copy of `source` back into the array `_upload` copied it from: the same span, read on the launch
        stream after the work queued before it, so the array holds the kernel's writes once the event is done."""
        self.require_current()
        if not isinstance(source, CUDATensor) or source.device is not self:
            raise TypeError(f"a copy back to host memory takes a tensor of {self.name}, not {type(source).__name__}")
        stream = self.launch_stream()
        self.activate()
        with stream.copying(SpanKind.D2H, source.nbytes):
            stream.core.read_to_host(destination.ctypes.data, source.pointer, source.nbytes)
        stream.keep_launch("copy_out", (destination, source))
        return stream.record()

    def _allocate[T: Scalar](
        self, dtype: type[T] | Selector, shape: tuple[int, ...], stream: CUDAStream
    ) -> CUDATensor[T, L[2]]:
        resolved = dtype.resolve(self.target) if isinstance(dtype, Selector) else dtype
        view, nbytes = self._layout(resolved, shape)
        if stream.capturing:  # a graph's memory lives as long as the graph, so it is never pooled
            storage = _Storage(Allocation(provider=Provider.GRAPH, pool=self.token))
            return CUDATensor(self, self.native.allocate_graph(nbytes, stream.core), resolved, view, storage)
        storage = _Storage(Allocation(provider=Provider.POOL, pool=self.token))
        memory = self._pooled(nbytes, stream)  # the capture check above bound the context
        # the storage outlives every view and every launch that reads it, so its memory is idle once it has gone; its
        # free is ordered on the stream it came from, back into the driver's pool, which the next allocation reuses
        weakref.finalize(storage, memory.free, stream.core)
        return CUDATensor(self, memory, resolved, view, storage)

    def _import_dlpack[E: Scalar](
        self, source: SupportsDLPack, dtype: type[E], *, write: bool = False, copy: bool = False
    ) -> CUDATensor[E]:
        """A tensor over the device memory a DLPack producer on this card exports, with no copy. The producer orders its
        writes before this device's launch stream, the lease keeps the memory alive while the tensor lives, and a dtype,
        layout, address or device the wrap cannot honor is refused by name. `write` lets kernels store to that memory.
        `copy` permits a read-only snapshot where the wrap cannot share the memory; this path has no snapshot route, so
        such an array is refused by name, and a shareable one imports with no copy either way."""
        self.require_current()
        refuse_sub_byte(from_sketch(dtype), self.target.arch, "import")
        if source.__dlpack_device__()[0] == DLDevice.CPU:
            raise TargetError(
                "from_dlpack",
                self.target.arch,
                f"host memory has no zero-copy route to {self.name}, which reaches only its own device memory",
                "copy the array with krn.tensor(x, device=...)",
            )
        stream = self.launch_stream()
        lease = take(source.__dlpack__(stream=negotiate_stream(KDL_CUDA, stream.handle)))
        arch, wanted = self.target.arch, numpy_dtype(dtype, CARD_NUMPY)
        if lease.dtype != wanted:
            raise TargetError(
                "from_dlpack",
                arch,
                f"the array holds {lease.dtype}, not the dtype the import names",
                "name the dtype the array holds, or copy it with krn.tensor(x) to convert it",
            )
        if lease.device != self.ordinal:
            raise TargetError(
                "from_dlpack",
                arch,
                f"the memory is on CUDA device {lease.device}, not {self.name} of ordinal {self.ordinal}",
                "import it on the device that owns it, or copy it with krn.tensor(x)",
            )
        shape, itemsize = lease.shape, wanted.itemsize
        if not shape or 0 in shape or not lease.address:
            raise TargetError("from_dlpack", arch, "the array is empty or has no address", "copy it with krn.tensor(x)")
        if not is_dense(shape, lease.byte_strides, itemsize):
            raise self._unshared("the array is strided, and a device tensor is dense", copy)
        if lease.address % itemsize:
            misaligned = f"the address {lease.address:#x} is not aligned to its {itemsize}-byte element"
            raise self._unshared(misaligned, copy)
        view = ViewDescriptor(
            shape=shape,
            byte_strides=dense_byte_strides(shape, itemsize),
            itemsize=itemsize,
            dtype=str(wanted),
            owner="cuda memory",
            device="cuda",
        )
        buffer = self.native.adopt(lease.address, math.prod(shape) * itemsize, lease)
        allocation = Allocation(
            provider=Provider.IMPORTED, pool=f"cuda:{lease.device}", producer=type(source).__name__, route=Route.VIEW
        )
        return CUDATensor(self, buffer, dtype, view, _Storage(allocation, Permission(write=write, borrowed=True)))

    def _unshared(self, reason: str, copy: bool) -> TargetError:
        """The refusal of an import this path cannot share. With `copy` the caller granted a snapshot, which this path
        has no route for, so the refusal says so instead of offering the copy it asked for."""
        if copy:
            return TargetError(
                "from_dlpack",
                self.target.arch,
                f"{reason}, and copy=True asks for a read-only snapshot, which the CUDA import path has not built",
                "copy the array with krn.tensor(x)",
            )
        return TargetError("from_dlpack", self.target.arch, reason, "copy it with krn.tensor(x)")

    def _layout(self, resolved: type[Scalar], shape: tuple[int, ...]) -> tuple[ViewDescriptor, int]:
        """The contiguous view of `shape` in `resolved` and its bytes, built and checked once for each pair.

        The key is the type's identity, since types are module-level singletons whose typing hash is slow."""
        key = (id(resolved), shape)
        try:
            return self._layouts[key]
        except KeyError:
            refuse_sub_byte(from_sketch(resolved), self.target.arch, "allocate")
            element = numpy_dtype(resolved, CARD_NUMPY)
            view = ViewDescriptor.contiguous(
                shape, itemsize=element.itemsize, dtype=dtype_name(element), owner="cuda memory", device="cuda"
            )
            if len(self._layouts) >= LAYOUTS_KEPT:
                self._layouts.clear()
            found = self._layouts[key] = (view, max(view.span_bytes, 1))
            return found

    def _pooled(self, nbytes: int, stream: CUDAStream) -> NativeBuffer:
        """Device memory from the driver's pool, ordered on `stream`.

        The caller has bound the context. An allocation the pool cannot serve waits for the queued launches, whose
        tensors then free their memory, and tries once more."""
        try:
            return self._native.allocate(nbytes, stream.core)
        except MemoryError:
            self.sync()
            return self.native.allocate(nbytes, stream.core)

    def _memory(self, nbytes: int, stream: CUDAStream) -> NativeBuffer:
        """Device memory ordered on `stream`. A stream that captures a graph takes it from the graph's resource, since
        the device's default pool refuses a capturing stream. An allocation the pool cannot serve waits for the queued
        launches, whose tensors then free their memory, and tries once more."""
        if stream.capturing:
            return self.native.allocate_graph(nbytes, stream.core)
        try:
            return self.native.allocate(nbytes, stream.core)
        except MemoryError:
            # the launches queued before hold their arguments until the device has run them (`keep_launch`); once it
            # has, the tensors their callers dropped free their memory into the pool
            self.sync()
            return self.native.allocate(nbytes, stream.core)

    def record(self) -> Event:
        """A marker after the work queued so far on every stream of the device, joined into one awaitable event."""
        return Joined([stream.record() for stream in self._every_stream()])

    def sync(self) -> None:
        """Block until the work queued so far on every stream of the device has run, then raise the failures of all of
        them, and release the holds of the launches it finished.

        Each stream seals its launches before the context waits, and the wait covers every stream, so the seals are
        settled on this thread with no driver event. A fault quarantines the streams in the wait, and their sealed holds
        stay held, since the device may still read them."""
        streams = self._every_stream()
        sealed = [stream.seal() for stream in streams]
        self._sync_native()
        failures = [stream.passed(*seal) for stream, seal in zip(streams, sealed, strict=True)]
        if (failure := outcome(failures)) is not None:
            raise failure

    def trapped(self, names: Iterable[str]) -> tuple[Span, ...]:
        """The breakpoint sites of the launches named, in launch order."""
        return tuple(site for name in names for site in self.traps.get(name, ()))

    def _every_stream(self) -> list[CUDAStream]:
        """The default stream, then every other stream of the device."""
        with self._streams_lock:
            return [self._default_stream, *self._streams]

    def _sync_native(self) -> None:
        self.activate()
        try:
            self.native.sync()
        except CUDAError as fault:
            streams = self._every_stream()
            for stream in streams:
                stream.quarantine(fault)
            names = (name for stream in streams for name in stream.pending_launches())
            if (explained := breakpoint_fault(fault, self.trapped(names))) is not None:
                raise explained from fault
            raise


DEVICE = CUDADevice  # the class `krn.runtime.api` builds the NVIDIA GPUs with
