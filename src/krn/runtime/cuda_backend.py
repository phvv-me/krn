import ctypes
import logging
import math
import sys
import threading
import weakref
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import fields, is_dataclass
from functools import partial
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
from ..compiler.dtypes import Dtype, from_sketch, to_sketch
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
from . import held_calls
from .api import require_byte_range
from .arguments import (
    CARD_NUMPY,
    Argument,
    card_types,
    host_element,
    numpy_dtype,
    packed_image,
    refuse_sub_byte,
    require_dims,
    struct_fields,
)
from .completion import Completion, Held, Joined, Keeper, Passed, Waiter, outcome
from .constants import SPARE_BYTES
from .cuda_context import ThreadContext
from .cuda_launch import Value, device_view
from .dense_views import DenseViews
from .host import Device, Event, Graph, Stream, current_stream
from .permission import OWNED, Permission, share_reason
from .recorded_graph import RecordedGraph
from .shared_pool import spares
from .storage import TensorStorage

log = logging.getLogger(__name__)


type ArrayInterface = dict[str, int | str | tuple[int, ...] | tuple[int, bool] | None]
type Empty[T: Scalar] = (
    CUDATensor[T, L[1]] | CUDATensor[T, L[2]] | CUDATensor[FloatingPoint, L[1]] | CUDATensor[FloatingPoint, L[2]]
)


class CUDAEvent(Completion):
    """A point in a stream that records the device clock, so `elapsed_since` works between any two."""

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
        self._keeper = Keeper(device.allocated_bytes)
        self._expected = ExpectedLaunches()
        self._due: deque[CUDAEvent] = deque()
        self._due_lock = threading.Lock()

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

    def keep_launch(self, name: str, arguments: tuple[Held, ...], nbytes: int = 0) -> None:
        """Hold a launch's arguments until a marker after it has completed; the device reads them until then.

        A marker that comes due first settles the launches of the due markers the device has passed. Nothing waits on
        those, so a loop that never syncs through krn (another library's synchronize closes it) would keep every
        launch's error buffer and lease a new page-locked one a launch. A failure they hold waits for the next sync,
        wait or read."""
        if self._keeper.keep(name, arguments, nbytes) and not self.capturing:
            with self._due_lock:
                while self._due and self._due[0].done():
                    self._expected.passed(self._due.popleft().covered)
                self._due.append(self.record())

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
        """Mark the launches queued so far for a wait on the whole device the caller makes next."""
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
        if not self.capturing:
            self._keeper.mark(event)
        return event

    def wait(self, event: Event) -> None:
        held_calls.spoil()
        if isinstance(event, Joined):
            for member in event.members:
                self.wait(member)
            return
        if not isinstance(event, CUDAEvent):
            raise TypeError(f"a CUDA stream waits for CUDA events, not {type(event).__name__}")
        self.device.activate()
        self.core.wait(event.core)

    def produced[A](self, arguments: Iterable[A]) -> None:
        """Make this stream the producer of every tensor the arguments pass, since a launch may write them. Every launch
        passes here, so a tensor's storage is written without the frame of its property."""
        for argument in arguments:
            if isinstance(argument, CUDATensor):
                argument._storage.producer = self
            else:
                for tensor in _tensors_of(argument):
                    tensor.producer = self

    def sync(self) -> None:
        try:
            self.record().wait()
        finally:
            self.release()


class _Storage(TensorStorage):
    """The record that a tensor and each view of it share: the stream whose queued work last wrote the buffer, so a
    write through any view is seen by every read of it."""

    def __init__(self, allocation: Allocation, permission: Permission = OWNED) -> None:
        super().__init__(allocation, permission)
        self.producer: CUDAStream | None = None


class _Pooled(_Storage):
    """The storage of a tensor of pool memory, which gives the memory to its device (`CUDADevice._recycle`) when the
    last view of it dies: a `__del__`, an eighth of `weakref.finalize`'s cost a tensor. A process that is exiting gives
    nothing back, since the driver frees every allocation of a context."""

    _finalizing = staticmethod(sys.is_finalizing)  # a module's globals are gone while the interpreter exits

    def __del__(self) -> None:
        if not self._finalizing():
            self._device._recycle(self._memory, self._nbytes, self._stream)

    def __init__(
        self, allocation: Allocation, device: CUDADevice, memory: NativeBuffer, nbytes: int, stream: NativeStream
    ) -> None:
        """The fields of `_Storage` are set here and not through its `__init__`: a held call allocates at every call,
        and the two frames of the chain cost more than the fields."""
        self.allocation, self.permission, self.producer = allocation, OWNED, None
        self._device, self._memory, self._nbytes, self._stream = device, memory, nbytes, stream


class CUDATensor[T: Scalar, R: Rank = Rank](HostTensor[T, R, _Storage]):
    """Device memory with its element type and the view that addresses it: dense for memory the device allocates, and
    the strides of the host array for one uploaded from a strided view. Strides are in bytes, as numpy's are."""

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
        """The buffer's address, read once when the tensor is made: a held launch reads it at every call."""
        return self._pointer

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
        The export keeps this tensor's allocation alive until the consumer releases it."""
        held_calls.spoil()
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
        types: tuple[Dtype, np.dtype] | None = None,
    ) -> None:
        """`types` are the card types of `dtype` (`card_types`) where the caller knows them: a held call makes the same
        views and allocations at every call."""
        self._device, self.buffer, self.shape, self._view = device, buffer, view.shape, view
        self._pointer, self.dtype = buffer.handle, cast(type[T], dtype)
        self._element, self._host_dtype = card_types(dtype) if types is None else types
        self._storage = _Storage(Allocation(provider=Provider.POOL, pool=device.token)) if storage is None else storage

    def __repr__(self) -> str:
        return f"CUDATensor({self._host_dtype}{list(self.shape)} at {self.pointer:#x})"

    def _alias(self, view: ViewDescriptor) -> Self:
        types = self._element, self._host_dtype
        return type(self)(self._device, self.buffer, self.dtype, view, self._storage, types)

    def _host_refusal(self, protocol: str) -> TargetError:
        """The named refusal of a host protocol on card memory, which the host cannot map."""
        return TargetError(
            protocol,
            self.device.target.arch,
            f"a tensor on {self.device.name} lives in card memory, which the host cannot read",
            "copy it with numpy(), which waits for the work that produced it, or export it through __dlpack__",
        )

    def numpy(self, stream: CUDAStream | None = None) -> np.ndarray:
        """Copy to a new numpy array in the view's strides, after the work that produced this tensor and the work queued
        on `stream` (default: the launch stream) have run. A producer on another stream is waited for, not merely the
        reading stream."""
        held_calls.spoil()
        refuse_sub_byte(self._element, self.device.target.arch, "read back")
        stream = stream or self.device.launch_stream()
        require_stream_owner(stream.device, self.device)
        self.device.activate()
        if self.producer is not None and self.producer is not stream:
            marker = self.producer.record()
            marker.wait()
            stream.wait(marker)
        view, span = self._view, np.empty(self.nbytes, np.uint8)
        with stream.copying(SpanKind.D2H, self.nbytes):
            stream.core.read_to_host(span.ctypes.data, self.pointer + view.start, self.nbytes)
        stream.sync()
        return np.ndarray(
            self.shape, self._host_dtype, buffer=span, offset=view.byte_offset - view.start, strides=self.strides
        )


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
            return {name: native(getattr(argument, name)) for name, const in struct_fields(type(argument)) if not const}
        case _:
            raise TypeError(f"{argument!r} is not an argument a CUDA kernel takes")


def _tensors_of[A](argument: A) -> Iterator[CUDATensor]:
    """The tensors a value passes: itself, or those among a struct's fields or a mapping's values."""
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

    default_backend = cuda_python

    def __init__(self, adapter: Adapter, alias: int, generation: int) -> None:
        if not isinstance(target := adapter.target, NV) or (ordinal := adapter.ordinal) is None:
            raise TypeError(f"{adapter.name} is not an NVIDIA GPU with a CUDA ordinal, so no CUDA device can open it")
        super().__init__(adapter, alias, generation)
        self._ordinal = ordinal
        self._allocated = 0
        self._stack = core_stack()
        self._stack.initialize()
        self._native = self._stack.device(ordinal)
        self._layouts = DenseViews(self.target.arch, "cuda")
        self._spares: dict[int, list[NativeBuffer]] = {}
        self._pool_record = Allocation(provider=Provider.POOL, pool=self.token)  # every pool tensor's, one value
        self._context = ThreadContext(self._native.set_current, self._stack.current_context)
        self._programs: dict[str, NativeKernel] = {}
        self._opted_in: set[str] = set()
        self._programs_lock = threading.Lock()
        native = self.native
        found = native.compute_capability[0] * 10 + native.compute_capability[1]
        if target.sm != found:
            raise CUDAError(f"target {target.arch} does not run on {native.name}, which is sm_{found}")
        self.name, self.cooperative = native.name, native.cooperative_launch
        self.multiprocessors = native.multiprocessors
        self.settings.validate(target)
        self.waiter = Waiter(f"krn-cuda-waiter-{ordinal}")
        self._default_stream = CUDAStream(self, native.create_stream())
        if self.shares_host:
            native.return_freed()
        self._streams: weakref.WeakSet[CUDAStream] = weakref.WeakSet()
        self._streams_lock = threading.Lock()
        self.traps: dict[str, tuple[Span, ...]] = {}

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
        arguments they were recorded with. A configured backend records its own graphs.

        A tensor `fn` allocates is a static buffer every replay writes again (`_ordering`). Its memory is ordered on
        the default stream, so the recording waits for that stream once: a replay on another stream then finds it
        free of the work queued before."""
        if self._backend() is not cuda_python:
            return super().graph(fn, *args, **kwargs)
        stream = self.stream()
        with stream:
            graph = CUDAGraph.capture(stream.core, lambda: fn(*args, **kwargs), stream.take_kept)
        self._default_stream.core.sync()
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
        tensor = self._allocate(dtype, dims := require_dims(shape), self.launch_stream())
        held_calls.allocated(tensor, dtype, dims)
        return tensor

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
        array's strides, so a strided view is copied as it is, never densified on the host. The array may change once
        this returns: the driver stages pageable memory before returning, and page-locked memory is copied first."""
        held_calls.spoil()
        self.require_current()
        stream = stream or self.launch_stream()
        require_stream_owner(stream.device, self)
        self.activate()
        element = host_element(array, self.target.arch, packed)
        if element.sub_byte:
            view, source = packed_image(array, element, "cuda memory", "cuda")
        else:
            source = array.copy(order="K") if self.native.page_locked(array.ctypes.data) else array
            view = device_view(source)
        memory = self._memory(max(view.span_bytes, 1), stream)
        allocation = Allocation(provider=Provider.POOL, pool=self.token, route=route, normalized=normalized)
        tensor: CUDATensor[T, R] = CUDATensor(self, memory, to_sketch(element), view, _Storage(allocation))
        with stream.copying(SpanKind.H2D, view.span_bytes):
            stream.core.upload(tensor.pointer, source.ctypes.data, view.span_bytes)
        stream.keep_launch("upload", (source, tensor))
        stream.produced((tensor,))
        return tensor

    def copy_bytes(
        self, destination: Tensor, source: Tensor, nbytes: int, *, after: Event, destination_offset: int = 0
    ) -> CUDAEvent:
        """A device-to-device copy on the current stream, ordered after `after` and after the last write to `source`
        on another stream. NEEDS CUDA RUN: written without a device, so it is unverified until silo runs it."""
        held_calls.spoil()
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
        held_calls.spoil()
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
        view, nbytes = self._layouts(resolved, shape)
        return self._made(resolved, card_types(resolved), view, nbytes, self._ordering(stream))

    def _made[T: Scalar](
        self, dtype: type[Scalar], types: tuple[Dtype, np.dtype], view: ViewDescriptor, nbytes: int, stream: CUDAStream
    ) -> CUDATensor[T, L[2]]:
        """A tensor of pool memory for `view`, whose storage gives the memory back when the last view of it dies."""
        memory = self._spare(nbytes, stream)
        self._allocated += nbytes
        storage = _Pooled(self._pool_record, self, memory, nbytes, stream.core)
        return CUDATensor(self, memory, dtype, view, storage, types)

    def _maker(self, dtype: type[Scalar] | Selector, *shape: int) -> Callable[[], Tensor]:
        """`_empty` of `dtype` and `shape` on the launch stream, resolved now: what a held call allocates at each
        replay, in a context the replay checked is this one. A stream captures for its whole life or never (`graph`
        captures on a stream of its own), so the stream's state now is its state at every replay."""
        resolved = dtype.resolve(self.target) if isinstance(dtype, Selector) else dtype
        view, nbytes = self._layouts(resolved, shape)
        return partial(self._made, resolved, card_types(resolved), view, nbytes, self._ordering(self.launch_stream()))

    def _ordering(self, stream: CUDAStream) -> CUDAStream:
        """The stream that orders the memory of a tensor for work on `stream`: the default stream for one that captures
        a graph, whose replays then read and write the tensor as a static buffer the graph holds. The graph's own
        memory resource would make it a mem-alloc node with no free after it, which the driver refuses to launch a
        second time (`CUDA_ERROR_INVALID_VALUE`, "a graph with unfreed allocation"), and reserves 32 MiB a graph for."""
        return self._default_stream if stream.capturing else stream

    def _spare(self, nbytes: int, stream: CUDAStream) -> NativeBuffer:
        """Device memory for `nbytes` on `stream`: a buffer a dead tensor of the default stream left, free for the
        next work on that stream by its order alone, else the driver's pool."""
        if stream is self._default_stream:
            try:
                return self._spares[nbytes].pop()
            except KeyError, IndexError:
                pass
        return self._pooled(nbytes, stream)

    def _recycle(self, memory: NativeBuffer, nbytes: int, stream: NativeStream) -> None:
        """Keep the memory of a dead tensor of the default stream for the next tensor of its size, and free any other
        into the pool, ordered on its stream. A size of at most `SPARE_BYTES` keeps `spares` of its buffers: four kept
        of the 256 a keep window frees at once sent the other 252 calls of a loop to the driver's pool."""
        if stream is self._default_stream.core and nbytes <= SPARE_BYTES:
            kept = self._spares.setdefault(nbytes, [])
            if len(kept) < spares(nbytes):
                kept.append(memory)
                return
        memory.free(stream)

    def _free_spares(self) -> None:
        """Give every kept buffer back to the pool, ordered on the default stream."""
        for kept in self._spares.values():
            while kept:
                kept.pop().free(self._default_stream.core)

    def _import_dlpack[E: Scalar](
        self, source: SupportsDLPack, dtype: type[E], *, write: bool = False, copy: bool = False
    ) -> CUDATensor[E]:
        """A tensor over the memory a DLPack producer exports, with no copy.

        The memory is device memory on this card, or host memory on a card that reads host pages in place."""
        held_calls.spoil()
        self.require_current()
        refuse_sub_byte(from_sketch(dtype), self.target.arch, "import")
        if source.__dlpack_device__()[0] == DLDevice.CPU:
            return self._share_host(source, dtype, Permission(write=write, borrowed=True), copy=copy)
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

    def _share_host[E: Scalar](
        self, source: SupportsDLPack, dtype: type[E], permission: Permission, *, copy: bool
    ) -> CUDATensor[E]:
        """The host array `source` exports, read in place.

        Only a card whose memory is the host's RAM reads it so. The buffer holds the array, and the array its producer;
        `permission` is what the tensor may do to it."""
        arch = self.target.arch
        if not self.shares_host:
            raise TargetError(
                "from_dlpack",
                arch,
                f"{self.name} reads host memory only across the bus, far slower than its own memory",
                "copy the array with krn.tensor(x, device=...)",
            )
        array = np.from_dlpack(source)
        if array.dtype != numpy_dtype(dtype, CARD_NUMPY):
            raise TargetError(
                "from_dlpack",
                arch,
                f"the array holds {array.dtype}, not the dtype the import names",
                "name the dtype the array holds, or copy it with krn.tensor(x) to convert it",
            )
        if (reason := share_reason(array, permission.write, None)) is not None:
            raise self._unshared(reason, copy)
        if (address := array.ctypes.data) % array.itemsize:
            raise self._unshared(f"the address {address:#x} is not aligned to its {array.itemsize}-byte element", copy)
        buffer = self.native.adopt(address, array.nbytes, array)
        allocation = Allocation(
            provider=Provider.IMPORTED, pool="host", producer=type(source).__name__, route=Route.VIEW
        )
        return CUDATensor(self, buffer, dtype, device_view(array), _Storage(allocation, permission))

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

    def allocated_bytes(self) -> int:
        """The bytes of every tensor this device has allocated so far, freed or not: what its streams bound their
        holds by."""
        return self._allocated

    def _pooled(self, nbytes: int, stream: CUDAStream) -> NativeBuffer:
        """Device memory from the driver's pool, ordered on `stream`. Out of memory, the one retry follows a
        synchronization, which returns the buffers freed in stream order, and a release of what the pool reserves for
        no live buffer, which a request of another size, another pool or another process on the card can then take."""
        try:
            return self._native.allocate(nbytes, stream.core)
        except MemoryError:
            self._free_spares()
            self.sync()
            self.native.release()
            return self.native.allocate(nbytes, stream.core)

    def _memory(self, nbytes: int, stream: CUDAStream) -> NativeBuffer:
        """Device memory for work on `stream`, ordered as `_ordering` places it."""
        self.activate()
        return self._pooled(nbytes, self._ordering(stream))

    def record(self) -> Event:
        """A marker after the work queued so far on every stream of the device, joined into one awaitable event."""
        return Joined([stream.record() for stream in self._every_stream()])

    def sync(self) -> None:
        """Block until the work queued so far on every stream of the device has run, then raise the failures of all of
        them, and release the holds of the launches it finished."""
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


DEVICE = CUDADevice
