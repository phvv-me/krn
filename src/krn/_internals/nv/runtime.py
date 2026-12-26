import ctypes
import gc
import logging
import math
import sys
import threading
import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import is_dataclass, replace
from functools import partial
from types import CapsuleType
from typing import TYPE_CHECKING, Self

import numpy as np

from ... import Tensor, debug
from ..._devices.allocation import Allocation, Provider, Route
from ..._devices.owner import DLDevice, negotiate_stream
from ...compiler.dtypes import Dtype, from_sketch
from ...compiler.performance import Facts, check
from ...errors import Span, TargetError
from ...exceptions.device_trap import breakpoint_fault
from ...facts.targets import NV
from ...frontend.memory import SupportsDLPack
from ...frontend.tile import Rank
from ...hw.devices.base import Adapter
from ...profile.enums import SpanKind
from ...profile.launches import marked
from ...runtime import held_calls
from ...runtime.arguments import (
    CARD_NUMPY,
    Argument,
    card_types,
    numpy_dtype,
    refuse_sub_byte,
    struct_fields,
)
from ...runtime.completion import Held, Marker, Passed, Waiter, outcome
from ...runtime.constants import KEEP_BYTES, SPARE_BYTES
from ...runtime.host import Graph
from ...runtime.launch_arguments import Value
from ...runtime.permission import OWNED, Permission, require_element, share_reason
from ...runtime.recorded_graph import RecordedGraph
from ...runtime.settings import Warn
from ...runtime.shared_pool import spares
from ...runtime.storage import TensorStorage
from ...types.numbers.floating import Selector
from ...types.numbers.integer import u64
from ...types.numbers.scalar import Scalar
from ..driver import CUDAError
from ..layout import Lowering, ViewDescriptor
from ..runtime import CardDevice, CardStream, CardTensor
from .backend import ContextDevice, Program, backend, core_stack
from .buffer import DeviceBuffer
from .context import ThreadContext
from .dlpack import KDL_CUDA, dense_byte_strides, is_dense, take
from .graph import CUDAGraph
from .native_buffer import NativeBuffer
from .toolchain import installed_toolchain

if TYPE_CHECKING:
    from .core.device import CoreDevice
    from .core.kernel import CoreKernel
    from .core.stream import CoreStream

log = logging.getLogger(__name__)


type ArrayInterface = dict[str, int | str | tuple[int, ...] | tuple[int, bool] | None]


class CUDAEvent(Marker):
    """A point in a stream that records the device clock, so `elapsed_since` works between any two."""

    fault = CUDAError

    def __init__(self, stream: CUDAStream) -> None:
        super().__init__(stream)
        self.device = stream.device
        self.device.activate()
        self.core = stream.core.record()

    def _finish(self) -> None:
        """Settle as any marker does, and name the breakpoint a fault stopped at."""
        try:
            super()._finish()
        except CUDAError as fault:
            if (explained := breakpoint_fault(fault, self.device.trapped(self._keeper.pending()))) is not None:
                raise explained from fault
            raise

    def _reach(self) -> None:
        self.device.activate()
        self.core.sync()

    def _since(self, earlier: Self) -> float:
        return self.core.elapsed_since(earlier.core)

    def done(self) -> bool:
        self.device.activate()
        return self.core.done()


class CUDAStream(CardStream["CUDADevice", CUDAEvent]):
    """An in-order queue of device work. `handle` is the CUstream as an integer, for libraries that take a stream."""

    device_timing = True

    @property
    def capturing(self) -> bool:
        self.device.activate()
        return self.core.capturing

    def __cuda_stream__(self) -> tuple[int, int]:
        """The protocol of `cuda.core` and of torch's `ExternalStream`: (version, CUstream)."""
        return 0, self.handle

    def __init__(self, device: CUDADevice, core: CoreStream, *, allocation_window: int = KEEP_BYTES) -> None:
        self.core, self.handle = core, core.handle
        super().__init__(device, CUDAEvent, device.acquired_bytes, device.waiter, allocation_window)

    def _follow(self, event: CUDAEvent) -> None:
        self.device.activate()
        self.core.wait(event.core)

    def bind_writer(
        self, name: str, arguments: tuple[Held, ...], submit: Callable[[], None], out: Tensor
    ) -> Callable[[], None]:
        """Bind a single-output launch to this stream and retain its buffers on every replay."""
        from .core.pinned_call import PinnedCall

        device = self.device
        explicit = isinstance(submit, PinnedCall) and submit.stream_context
        activate = None if explicit else device._context.activate
        if isinstance(submit, PinnedCall):
            submit = submit.__call__
        admit = self.keeper.admit
        keep = self.keep_launch
        storage = out._storage if isinstance(out, CUDATensor) else None
        written = (out,)

        def run() -> None:
            device.require_current()
            device.require_open()
            if activate is not None:
                activate()
            admit(name, arguments)
            submit()
            if (recording := held_calls.active.get()) is not None:
                recording.spoil()
            keep(name, arguments)
            if storage is None:
                self.produced(written)
            else:
                storage.producer = self

        return run

    def copy(self, kind: SpanKind, target: int, origin: int, nbytes: int) -> None:
        """Queue a copy, whose launch span only a profiling session that collects spans records."""
        self.device.activate()
        queue = {
            SpanKind.H2D: self.core.upload,
            SpanKind.D2H: self.core.read_to_host,
            SpanKind.D2D: self.core.copy,
        }[kind]
        arch, handle = self.device.target.arch, self.handle
        with marked(f"copy {kind}", arch, id(self), lambda: handle, kind=kind, nbytes=nbytes):
            queue(target, origin, nbytes)

    def describe(self) -> dict[str, debug.Json]:
        result: dict[str, debug.Json] = {"type": "CUDAStream", "handle": self.handle, "capturing": self.capturing}
        if self is self.device.default_stream:
            result["pool"] = self.device.pool_usage()
        return result

    def keep_launch(self, name: str, arguments: Iterable[Held], nbytes: int = 0) -> None:
        """Hold the arguments this stream did not lease, since it frees its own in the order of its launches.

        A capture leases on the default stream, so its stream holds every tensor for the graph."""
        held = [each for each in arguments if type(each) is not CUDATensor or each._storage.order is not self]
        if self.keeper.keep(name, tuple(held), nbytes if held else 0):
            self._mark_due()

    def keep_writer(self, name: str, arguments: tuple[Held, ...], index: int) -> None:
        """Publish the common single write without constructing an output sequence."""
        out = arguments[index]
        if isinstance(out, CUDATensor):
            out._storage.producer = self
        else:
            self.produced((out,))
        self.keep_launch(name, arguments)

    def note_traps(self, name: str, sites: tuple[Span, ...]) -> None:
        """Record the breakpoint sites of a launched kernel, so a fault of its launches names them."""
        if sites:
            self.device.traps[name] = sites

    def passed(self, marker: Passed, covered: int) -> Exception | None:
        """Release and settle what `seal` marked, once the wait on the device has returned."""
        marker.resolve()
        self.keeper.release()
        return self.expected.settle(covered)

    def seal(self) -> tuple[Passed, int]:
        """Mark the launches queued so far for a wait on the whole device the caller makes next."""
        marker = Passed()
        self.keeper.mark(marker)
        return marker, self.expected.cover()


class _Storage(TensorStorage):
    """Device memory, held by its native buffer, and the stream that frees it in its order, where one does."""

    order: CUDAStream | None = None

    def __init__(self, allocation: Allocation, buffer: NativeBuffer, permission: Permission = OWNED) -> None:
        super().__init__(allocation, buffer.handle, permission)
        self.buffer = buffer


class _Buffers:
    """A size and stream resolved once for all replays of an allocation."""

    __slots__ = ("idle", "limit", "nbytes", "stream")

    def __init__(self, nbytes: int, stream: CUDAStream, limit: int = 0) -> None:
        self.idle: list[NativeBuffer] = []
        self.nbytes, self.stream, self.limit = nbytes, stream, limit


class _Pooled(_Storage):
    """Return memory to the ordering stream after its last view and export die."""

    finalizing = sys.is_finalizing

    def __del__(self) -> None:
        if type(self).finalizing():
            return
        buffers = self._buffers
        if len(buffers.idle) < buffers.limit:
            buffers.idle.append(self.buffer)
        else:
            self.buffer.free(buffers.stream.core)

    def __init__(self, allocation: Allocation, buffer: NativeBuffer, buffers: _Buffers) -> None:
        super().__init__(allocation, buffer)
        self._buffers, self.order = buffers, buffers.stream


class CUDATensor[E: Scalar, R: Rank = Rank](CardTensor[E, R, _Storage, "CUDADevice"]):
    """Memory of an NVIDIA GPU, dense where the device allocates it, and in the strides of the host array where it was
    uploaded from a strided view."""

    instead = f"{CardTensor.instead}, or export it through __dlpack__"

    @property
    def __cuda_array_interface__(self) -> ArrayInterface:
        return {
            "version": 3,
            "shape": self.shape,
            "typestr": self._host_dtype.str,
            "data": (self.pointer + self._view.byte_offset, not self._view.writable),
            "strides": self.strides,
        }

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
        self._share_on(stream)
        return DeviceBuffer(
            address=self.pointer + self._view.byte_offset,
            view=self._view,
            owner=self,
            device=self.device.ordinal,
        ).__dlpack__(stream=stream)

    def __dlpack_device__(self) -> tuple[int, int]:
        return KDL_CUDA, self.device.ordinal

    def _share_on(self, stream: int | None) -> None:
        """Order the consumer after the last writer without blocking the host."""
        handle = 1 if stream is None else stream
        if handle == 0 or handle < -1:
            raise ValueError("CUDA DLPack needs stream -1, 1, 2 or an explicit stream handle")
        writer = self.producer
        if not isinstance(writer, CUDAStream) or handle == -1 or handle == writer.handle:
            return
        self.device.activate()
        core_stack().stream(handle).wait(writer.core.record())

    def words(self) -> CUDATensor[u64]:
        """Group adjacent values into naturally aligned 64-bit words without copying."""
        from ...runtime.words import word_access, word_shape

        if (reason := word_access(self)) != "aligned":
            raise ValueError(f"cannot group this tensor into 64-bit words due to {reason}")
        types = card_types(u64)
        shape = word_shape(self)
        view = replace(
            self.view, shape=shape, byte_strides=dense_byte_strides(shape, 8), itemsize=8, dtype=str(types[1])
        )
        return CUDATensor(self._device, self._storage, u64, view, types)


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


class CUDADevice(CardDevice[CUDAStream, CUDATensor], ContextDevice):
    """One NVIDIA GPU: its streams, its stream-ordered memory and the programs loaded into its context. Its adapter is
    its physical identity, so two cards of one architecture are two devices with their own context and memory."""

    default_backend = backend
    lowering = Lowering.CUDA
    memory = "cuda"
    tensor = CUDATensor

    @property
    def native(self) -> CoreDevice:
        """The device library's object of this GPU, whose context is bound to the calling thread."""
        self.activate()
        return self._native

    @property
    def ordinal(self) -> int:
        """The CUDA ordinal the driver and cuda.core address this card by."""
        return self._ordinal

    @property
    def toolchain(self) -> str:
        """The NVIDIA toolchain that builds this device's programs, so an upgraded libNVVM or cuda.core is a new
        fingerprint."""
        return installed_toolchain()

    def __init__(self, adapter: Adapter, alias: int, generation: int) -> None:
        if not isinstance(target := adapter.target, NV) or (ordinal := adapter.ordinal) is None:
            raise TypeError(f"{adapter.name} is not an NVIDIA GPU with a CUDA ordinal, so no CUDA device can open it")
        super().__init__(adapter, alias, generation)
        self._ordinal = ordinal
        self._acquired = 0
        self._stack = core_stack()
        self._stack.initialize()
        self._native = self._stack.device(ordinal)
        self._native.open()
        self._spares: dict[int, _Buffers] = {}
        self._context = ThreadContext(self._native.set_current, self._stack.current_context)
        self._programs: dict[str, CoreKernel] = {}
        self._checked: dict[str, tuple[int, Warn]] = {}
        self._programs_lock = threading.Lock()
        native = self.native
        found = native.compute_capability[0] * 10 + native.compute_capability[1]
        if target.sm != found:
            raise CUDAError(f"target {target.arch} does not run on {native.name}, which is sm_{found}")
        self.name, self.cooperative = native.name, native.cooperative_launch
        self.multiprocessors = native.multiprocessors
        self.settings.validate(target)
        self.waiter = Waiter(f"krn-cuda-waiter-{ordinal}")
        self._default_stream = CUDAStream(self, native.create_stream(), allocation_window=SPARE_BYTES)
        if self.shares_host:
            native.return_freed()
        self.traps: dict[str, tuple[Span, ...]] = {}

    def _buffers(self, nbytes: int, stream: CUDAStream) -> _Buffers:
        """Only the default stream reuses idle buffers by size without a wait."""
        stream = self._ordering(stream)
        if stream is not self._default_stream or nbytes > SPARE_BYTES:
            return _Buffers(nbytes, stream)
        if (buffers := self._spares.get(nbytes)) is not None:
            return buffers
        return self._spares.setdefault(nbytes, _Buffers(nbytes, stream, spares(nbytes)))

    def _free_spares(self) -> None:
        """Drain each size without replacing the lists held by live recordings."""
        for buffers in tuple(self._spares.values()):
            while True:
                try:
                    memory = buffers.idle.pop()
                except IndexError:
                    break
                memory.free(buffers.stream.core)

    def _hold(self, nbytes: int, allocation: Allocation) -> _Storage:
        self._allocated += nbytes
        return _Storage(allocation, self._memory(nbytes, self.launch_stream()))

    def _image(self, array: np.ndarray, *, packed: bool) -> tuple[type[Scalar], ViewDescriptor, np.ndarray]:
        """Copy page-locked memory first. The driver stages only pageable memory before a copy returns."""
        steady = array.copy(order="K") if self.native.page_locked(array.ctypes.data) else array
        return super()._image(steady, packed=packed)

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
        require_element(lease.dtype, dtype, arch)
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
            base_mod_16=lease.address % 16,
        )
        buffer = self.native.adopt(lease.address, math.prod(shape) * itemsize, lease)
        allocation = Allocation(
            provider=Provider.IMPORTED, pool=f"cuda:{lease.device}", producer=type(source).__name__, route=Route.VIEW
        )
        return CUDATensor(self, _Storage(allocation, buffer, Permission(write=write, borrowed=True)), dtype, view)

    def _leased(
        self, dtype: type[Scalar], types: tuple[Dtype, np.dtype], view: ViewDescriptor, buffers: _Buffers
    ) -> CUDATensor:
        """Lease fresh output storage from the recorded stream."""
        try:
            memory = buffers.idle.pop()
        except IndexError:
            memory = self._pooled(buffers.nbytes, buffers.stream)
            self._acquired += buffers.nbytes
        self._allocated += buffers.nbytes
        return CUDATensor(self, _Pooled(self._pool_record, memory, buffers), dtype, view, types)

    def _maker(self, dtype: type[Scalar] | Selector, *shape: int) -> Callable[[], Tensor]:
        """`_empty` of `dtype` and `shape` on the launch stream, resolved now: what a held call allocates at each
        replay, in a context the replay checked is this one. A stream captures for its whole life or never (`graph`
        captures on a stream of its own), so the stream's state now is its state at every replay."""
        resolved = dtype.resolve(self.target) if isinstance(dtype, Selector) else dtype
        view, nbytes = self._layouts(resolved, shape)
        return partial(self._leased, resolved, card_types(resolved), view, self._buffers(nbytes, self.launch_stream()))

    def _memory(self, nbytes: int, stream: CUDAStream) -> NativeBuffer:
        """Device memory for work on `stream`, ordered as `_ordering` places it."""
        self.activate()
        return self._pooled(nbytes, self._ordering(stream))

    def _open(self) -> CUDAStream:
        return CUDAStream(self, self.native.create_stream())

    def _ordering(self, stream: CUDAStream) -> CUDAStream:
        """The stream that orders the memory of a tensor for work on `stream`: the default stream for one that captures
        a graph, whose replays then read and write the tensor as a static buffer the graph holds. The graph's own
        memory resource would make it a mem-alloc node with no free after it, which the driver refuses to launch a
        second time (`CUDA_ERROR_INVALID_VALUE`, "a graph with unfreed allocation"), and reserves 32 MiB a graph for."""
        return self._default_stream if stream.capturing else stream

    def _pooled(self, nbytes: int, stream: CUDAStream) -> NativeBuffer:
        """Device memory from the driver's pool, ordered on `stream`. Out of memory, the one retry follows a collection
        of Python's cycles, whose tensors no count frees, a synchronization, which returns the buffers freed in stream
        order, and a release of what the pool reserves for no live buffer, which a request of another size, another
        pool or another process on the card can then take."""
        try:
            return self._native.allocate(nbytes, stream.core)
        except MemoryError:
            gc.collect()
            self._free_spares()
            self.sync()
            self.native.release()
            return self.native.allocate(nbytes, stream.core)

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
        require_element(array.dtype, dtype, arch)
        if (reason := share_reason(array, permission.write, None)) is not None:
            raise self._unshared(reason, copy)
        if (address := array.ctypes.data) % array.itemsize:
            raise self._unshared(f"the address {address:#x} is not aligned to its {array.itemsize}-byte element", copy)
        buffer = self.native.adopt(address, array.nbytes, array)
        allocation = Allocation(
            provider=Provider.IMPORTED, pool="host", producer=type(source).__name__, route=Route.VIEW
        )
        view = replace(self._view_of(array), base_mod_16=address % 16)
        return CUDATensor(self, _Storage(allocation, buffer, permission), dtype, view)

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

    def acquired_bytes(self) -> int:
        """Charge completion windows only for allocations that needed another buffer."""
        return self._acquired

    def activate(self) -> None:
        """Bind the device's context to the calling thread unless it is already current there. Each driver call the
        device makes starts with this, except those that reach the device library through `native`, which binds
        it first."""
        self._context.activate()

    def dlpack_stream(self) -> int | None:
        return self.launch_stream().handle

    def graph[**P](self, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs) -> Graph[P]:
        """Record the launches `fn` makes on a stream of their own, into a CUDA graph that replays them with the
        arguments they were recorded with. A configured backend records its own graphs.

        A tensor `fn` allocates is a static buffer every replay writes again (`_ordering`). Its memory is ordered on
        the default stream, so the recording waits for that stream once: a replay on another stream then finds it
        free of the work queued before."""
        if self._backend() is not backend:
            return super().graph(fn, *args, **kwargs)
        stream = self.stream()
        with stream:
            graph = CUDAGraph.capture(stream.core, lambda: fn(*args, **kwargs), stream.take_kept)
        self._default_stream.core.sync()
        return CUDAReplay(self, graph, *args, **kwargs)

    def load(self, program: Program, threads: int) -> CoreKernel:
        """Check the loaded function after setting its dynamic shared memory limit."""
        key, shared = program.key, program.dynamic_shared
        limits = self.settings.warn
        with self._programs_lock:
            if (native := self._programs.get(key)) is None:
                self.activate()
                native = self._stack.kernel(program.cubin, program.kernel.name)
                if shared:
                    native.raise_dynamic_shared_limit(self._ordinal, shared)
                self._programs[key] = native
            if self._checked.get(key) == (threads, limits):
                return native
        facts = Facts(
            registers=native.registers(self._ordinal),
            occupancy=native.occupancy(self._ordinal, threads, shared) / 100,
        )
        check(program.kernel, self.target.arch, limits, facts)
        with self._programs_lock:
            self._checked[key] = threads, limits
        return native

    def pool_usage(self) -> dict[str, debug.Json]:
        """Report cached default-stream buffers by byte size without querying the driver."""
        idle = {size: len(buffers.idle) for size, buffers in self._spares.copy().items()}
        return {
            "ordinal": self.ordinal,
            "requested_bytes": self._allocated,
            "acquired_bytes": self._acquired,
            "idle_bytes": sum(size * count for size, count in idle.items()),
            "idle_buffers": {str(size): count for size, count in idle.items()},
        }

    def release_idle(self) -> None:
        """Free the spare buffers, wait for the frees the streams order, then trim the pool.

        A trim keeps what a free still queued holds: trimmed before the frees of the dropped tensors ran, the pool kept
        160 to 192 MiB with nothing in use after a convolution and a product over six shapes (2026-12-21)."""
        self._free_spares()
        self._sync_native()
        self.native.release()

    def resident_bytes(self) -> int:
        """The card's memory in use.

        It counts other processes' too, so a retention reading compares two of them. On Thor and GB10, whose memory is
        the host's, it counts what krn's pool holds."""
        return self.native.used_bytes()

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


DEVICE = CUDADevice
