"""The host CPU as a launch device: its memory, one in-order stream and events that are complete when they are made.

A launch on this device runs in `krn.backends.cpu` on the calling thread, so the work queued before a call has run when
the call returns. The failures of a launch that can fail are settled at the first marker that reaches them, as on the
other devices. A tensor holds the bytes of the span of the array it was copied from, with the view of that array's
strides, so a launch reads it as it reads any device tensor.
"""

import ctypes
import time
import weakref
from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Self, cast, overload
from typing import Literal as L

import numpy as np

from .. import Tensor
from .._devices.access import require_stream_owner
from .._devices.allocation import Allocation, Provider, Route
from .._internals.jit import host
from .._internals.layout import Lowering, ViewDescriptor
from ..backends import cpu
from ..compiler.dtypes import from_sketch, to_sketch
from ..errors import TargetError
from ..exceptions.program import ExpectedLaunches
from ..frontend.memory import SupportsDLPack
from ..frontend.tile import Rank
from ..lib.host_tensor import HostTensor
from ..types.numbers.floating import FloatingPoint, Selector
from ..types.numbers.scalar import Scalar
from .api import Device, Event, HostArgument, Stream, current_stream, require_byte_range
from .arguments import CARD_NUMPY, host_element, host_view, numpy_dtype, packed_image, refuse_sub_byte, require_dims
from .completion import Completion, Joined
from .interop import ArrayExport, HostMemory, host_export
from .permission import Permission, instead_of_sharing, share_reason
from .storage import TensorStorage

if TYPE_CHECKING:
    from ..exceptions.program import PendingLaunch
    from ..hw.devices.base import Adapter


def _span_of(array: np.ndarray, nbytes: int) -> np.ndarray:
    """The first `nbytes` of a host array's memory from its first element, as a view of that memory."""
    return np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(array.ctypes.data))


def cpu_view(array: np.ndarray) -> ViewDescriptor:
    """The view a copy of `array` takes on the CPU device: its shape, byte strides and writability over a span from byte
    0, since the copy takes the span from the array's first element. A strided array keeps its strides."""
    return replace(host_view(array, Lowering.CPU), byte_offset=0, owner="cpu memory", device="cpu")


class CPUEvent(Completion):
    """A point in the order of the CPU stream. Its work ran on the calling thread before the event was made. The
    failures of the launches before it are settled when the event is first read, so a wait, a read or a sync reaches
    them."""

    def __init__(self, pending: Callable[[], BaseException | None] | None = None) -> None:
        super().__init__()
        self._at = time.perf_counter()
        self._pending = pending
        if pending is None:
            self.resolve()

    def done(self) -> bool:
        self._settle()
        return self._done

    @property
    def error(self) -> BaseException | None:
        self._settle()
        return self._error

    def subscribe(self, callback: Callable[[], None]) -> bool:
        self._settle()
        return super().subscribe(callback)

    def wait(self, timeout: float | None = None) -> None:
        self._settle()
        super().wait(timeout)

    def _finish(self) -> None:
        self._settle()
        if self._error is not None:
            raise self._error

    def elapsed_since(self, earlier: Event) -> float:
        if not isinstance(earlier, CPUEvent):
            raise TypeError(f"a CPU event measures time from a CPU event, not {type(earlier).__name__}")
        return (self._at - earlier._at) * 1e3

    def _settle(self) -> None:
        if not self._done and self._pending is not None:
            self.resolve(self._pending())


class CPUStream(Stream):
    """An in-order queue on the CPU device. A launch runs when it is made, so the stream holds no work, only the error
    buffers of the launches that can fail, until a marker settles them."""

    def __init__(self, device: CPUDevice) -> None:
        self._device = device
        self._expected = ExpectedLaunches()

    @property
    def device(self) -> CPUDevice:
        return self._device

    def keep_launch(self, name: str, arguments: tuple[HostArgument, ...]) -> None:
        """Nothing to hold: the launch has read its arguments when it returned."""

    def release(self) -> None:
        """Nothing to release, since no launch is held."""

    def pending_launches(self) -> tuple[str, ...]:
        return ()

    def expect(self, launch: PendingLaunch) -> None:
        self._expected.expect(launch)

    def produced(self, arguments: Iterable[HostArgument]) -> None:
        """Make this stream the producer of each CPU tensor the arguments pass, so a read of it settles this stream."""
        for argument in arguments:
            if isinstance(argument, CPUTensor):
                argument.producer = self

    def record(self) -> Event:
        return CPUEvent(partial(self._expected.settle, self._expected.cover()))

    def launched(self) -> Event:
        return self.record()

    def wait(self, event: Event) -> None:
        event.wait()


class _Storage(TensorStorage):
    """The bytes of one allocation, and the stream whose queued work last wrote them. Every view of the allocation
    shares it, so a write through any view makes the same stream its producer."""

    def __init__(self, allocation: Allocation, data: np.ndarray, permission: Permission | None = None) -> None:
        super().__init__(allocation, permission)
        self.data = data
        self.producer: CPUStream | None = None
        self.held: tuple[SupportsDLPack, np.ndarray] | None = None  # an import's producer and array, kept alive


class CPUTensor[T: Scalar, R: Rank = Rank](HostMemory, HostTensor[T, R, _Storage]):
    """Host memory on the CPU device: a byte buffer holding the span of the array it was copied from, and the view that
    addresses its elements. A transpose or a reshape is a view over the same bytes."""

    @property
    def device(self) -> CPUDevice:
        return self._device

    @property
    def pointer(self) -> int:
        return self._storage.data.ctypes.data

    @property
    def producer(self) -> CPUStream | None:
        """The stream whose queued work last wrote the allocation this tensor views."""
        return self._storage.producer

    @producer.setter
    def producer(self, stream: CPUStream | None) -> None:
        self._storage.producer = stream

    @property
    def storage(self) -> np.ndarray:
        """The bytes of the span, which the tensor's view addresses."""
        return self._storage.data

    def __init__[D: Scalar](self, device: CPUDevice, storage: _Storage, dtype: type[D], view: ViewDescriptor) -> None:
        self._device, self._storage, self.shape, self._view = device, storage, view.shape, view
        self.dtype = cast(type[T], dtype)
        self._element, self._host_dtype = from_sketch(dtype), numpy_dtype(dtype, CARD_NUMPY)

    def __repr__(self) -> str:
        return f"CPUTensor({self._host_dtype}{list(self.shape)})"

    def _alias(self, view: ViewDescriptor) -> Self:
        return type(self)(self._device, self._storage, self.dtype, view)

    def _host_export(self) -> ArrayExport:
        """The span this tensor views, after the launch that wrote it has settled, so a view reads the settled bytes."""
        refuse_sub_byte(self._element, self.device.target.arch, "export")
        if self.producer is not None:
            self.producer.record().wait()
        return host_export(self, self._view, self.pointer, self.dtype, read_only=not self.permission.write)

    def _reshape(self, shape: tuple[int, ...]) -> Self:
        return self._alias(self._view.reshape(shape))

    def numpy(self) -> np.ndarray:
        """A copy as a new numpy array in the view's strides, after the launch that wrote the tensor has settled. A
        failure of that launch raises here."""
        refuse_sub_byte(self._element, self._device.target.arch, "read back")
        if self.producer is not None:
            self.producer.record().wait()
        span = self.storage[: self.nbytes].copy()
        return np.ndarray(
            self.shape,
            self._host_dtype,
            buffer=span,
            offset=self._view.byte_offset - self._view.start,
            strides=self.strides,
        )

    def transpose(self, *axes: int) -> Self:
        """The axes permuted, reversed by default, over the same bytes: a view, so no bytes move."""
        return self._alias(self._view.transpose(axes or None))


type Empty[T: Scalar] = (
    CPUTensor[T, L[1]] | CPUTensor[T, L[2]] | CPUTensor[FloatingPoint, L[1]] | CPUTensor[FloatingPoint, L[2]]
)


class CPUDevice(Device):
    """The host CPU: its memory, and the streams a launch queues on, which all run in the calling thread."""

    default_backend = cpu

    def __init__(self, adapter: Adapter, alias: int, generation: int) -> None:
        super().__init__(adapter, alias, generation)
        self.name = adapter.name
        self._default_stream = CPUStream(self)
        self._streams: weakref.WeakSet[CPUStream] = weakref.WeakSet()  # every other stream, for the device's record

    @property
    def refusal(self) -> str | None:
        return cpu.unavailable_reason()

    @property
    def toolchain(self) -> str:
        layout = host()
        return f"llvmlite {layout.llvmlite_version} with LLVM {layout.llvm_version} for {layout.cpu} ({layout.triple})"

    @property
    def default_stream(self) -> CPUStream:
        return self._default_stream

    def launch_stream(self) -> CPUStream:
        """The stream launches go to: the current one of this thread or task, else the default stream."""
        self.require_current()
        match current_stream.get():
            case None:
                return self._default_stream
            case CPUStream() as stream:
                require_stream_owner(stream.device, self)
                return stream
        raise TypeError("the current stream belongs to another backend")

    def stream(self) -> CPUStream:
        self.require_current()
        stream = CPUStream(self)
        self._streams.add(stream)
        return stream

    @overload
    def _empty[T: Scalar](self, dtype: type[T], length: int, /) -> CPUTensor[T, L[1]]: ...
    @overload
    def _empty[T: Scalar](self, dtype: type[T], *shape: int) -> CPUTensor[T, L[2]]: ...
    @overload
    def _empty(self, dtype: Selector, length: int, /) -> CPUTensor[FloatingPoint, L[1]]: ...
    @overload
    def _empty(self, dtype: Selector, *shape: int) -> CPUTensor[FloatingPoint, L[2]]: ...
    def _empty[T: Scalar](self, dtype: type[T] | Selector, *shape: int) -> Empty[T]:
        """Uninitialized memory of `shape`, dense. A selector such as `T.fp.mmax(16)` resolves for the CPU target."""
        dims = require_dims(shape)
        self.require_current()
        resolved = dtype.resolve(self.target) if isinstance(dtype, Selector) else dtype
        refuse_sub_byte(from_sketch(resolved), self.target.arch, "allocate")
        host_dtype = numpy_dtype(resolved, CARD_NUMPY)
        view = ViewDescriptor.contiguous(
            dims, itemsize=host_dtype.itemsize, dtype=str(host_dtype), owner="cpu memory", device="cpu"
        )
        allocation = Allocation(provider=Provider.HOST, pool=self.token)
        owned = _Storage(allocation, np.empty(max(view.span_bytes, 1), np.uint8))
        return CPUTensor(self, owned, resolved, view)

    def _numpy_dtype(self, dtype: type[Scalar]) -> np.dtype:
        return numpy_dtype(dtype, CARD_NUMPY)

    def _upload[E: Scalar, R: Rank](
        self, array: np.ndarray, *, packed: bool = False, route: Route = Route.COPY, normalized: bool = False
    ) -> CPUTensor[E, R]:
        """A copy of the span of `array`, which keeps the array's strides, made at once on the host. A sub-byte integer
        or packed float array is copied packed, in its logical order."""
        self.require_current()
        element = host_element(array, self.target.arch, packed)
        if element.sub_byte:
            view, image = packed_image(array, element, "cpu memory", "cpu")
        else:
            view = cpu_view(array)
            image = _span_of(array, view.span_bytes)
        storage = np.empty(max(view.span_bytes, 1), np.uint8)
        storage[: view.span_bytes] = image
        return CPUTensor(
            self,
            _Storage(Allocation(provider=Provider.HOST, pool=self.token, route=route, normalized=normalized), storage),
            to_sketch(element),
            view,
        )

    def _import_dlpack[E: Scalar](
        self, source: SupportsDLPack, dtype: type[E], *, write: bool = False, copy: bool = False
    ) -> CPUTensor[E]:
        """A tensor over the host memory the DLPack producer `source` exports, with no copy: the CPU device shares host
        memory, and the producer and its array stay alive as long as the tensor does. Where the array cannot be shared,
        `copy` permits a read-only snapshot of its bytes, which never takes a write."""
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
        view = cpu_view(array)
        reason = share_reason(array, write, None)
        if reason is None:
            allocation = Allocation(
                provider=Provider.IMPORTED, pool="host", producer=type(source).__name__, route=Route.VIEW
            )
            storage = _Storage(allocation, _span_of(array, view.span_bytes), Permission(write=write, borrowed=True))
            storage.held = (source, array)
            return CPUTensor(self, storage, dtype, view)
        if not copy or write:
            raise TargetError("from_dlpack", arch, reason, instead_of_sharing(write))
        snapshot = np.empty(max(view.span_bytes, 1), np.uint8)
        snapshot[: view.span_bytes] = _span_of(array, view.span_bytes)
        allocation = Allocation(provider=Provider.HOST, pool=self.token, route=Route.DLPACK)
        owned = _Storage(allocation, snapshot, Permission(write=False, copy=True))
        return CPUTensor(self, owned, dtype, view)

    def copy_bytes(
        self, destination: Tensor, source: Tensor, nbytes: int, *, after: Event, destination_offset: int = 0
    ) -> Event:
        """The first `nbytes` bytes of `source` written into `destination` at `destination_offset`, after `after`."""
        if not isinstance(destination, CPUTensor) or not isinstance(source, CPUTensor):
            raise TypeError("a byte copy on the CPU device takes two CPU tensors")
        require_byte_range(destination.nbytes, source.nbytes, nbytes, destination_offset)
        after.wait()
        destination.storage[destination_offset : destination_offset + nbytes] = source.storage[:nbytes]
        return CPUEvent()

    def copy_out(self, destination: np.ndarray, source: Tensor) -> Event:
        """The span of `source` written back over the array `_upload` copied it from, after its producer settles."""
        self.require_current()
        if not isinstance(source, CPUTensor) or source.device is not self:
            raise TypeError(f"a copy back to host memory takes a CPU tensor, not {type(source).__name__}")
        if source.producer is not None:
            source.producer.record().wait()
        _span_of(destination, source.nbytes)[:] = source.storage[: source.nbytes]
        return CPUEvent()

    def record(self) -> Event:
        """A marker after the work queued so far on every stream of the device, joined into one awaitable event."""
        return Joined([stream.record() for stream in (self._default_stream, *self._streams)])


DEVICE = CPUDevice
