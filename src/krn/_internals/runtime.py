import ctypes
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import replace
from enum import Enum, auto
from functools import cached_property, partial
from types import CapsuleType
from typing import ClassVar, NoReturn, cast

import numpy as np

from .. import Tensor
from .._devices.access import require_stream_owner
from .._devices.allocation import Allocation, Provider, Route
from ..compiler.dtypes import from_sketch, to_sketch
from ..errors import TargetError
from ..frontend.memory import SupportsDLPack
from ..frontend.tile import Rank
from ..hw.devices.base import Adapter
from ..ops.host_tensor import HostTensor
from ..runtime import held_calls
from ..runtime.api import Device, Event, Stream, current_stream, require_byte_range
from ..runtime.arguments import host_element, host_view, packed_image, refuse_sub_byte
from ..runtime.completion import Joined, Marker, QueuedStream, StreamSet, sync_streams
from ..runtime.dense_views import DenseViews
from ..runtime.interop import ArrayExport, HostMemory, host_export
from ..runtime.permission import Permission, instead_of_sharing, require_element, share_reason
from ..runtime.storage import TensorStorage
from ..types.numbers.floating import Selector
from ..types.numbers.scalar import Scalar
from .layout import Lowering, ViewDescriptor

COPY_BYTES = "a byte copy takes two tensors"
COPY_OUT = "a copy back to host memory takes a tensor"


def span_of(array: np.ndarray, nbytes: int) -> np.ndarray:
    """The `nbytes` of a host array's memory from its first element, as a uint8 vector over that memory."""
    return np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(array.ctypes.data))


class CopyKind(Enum):
    """Where the bytes of a queued copy come from and go to: the host (H) or the device (D)."""

    H2D = auto()
    D2H = auto()
    D2D = auto()


class CardStream[D: Device, M: Marker](QueuedStream[D, M]):
    """A stream of a GPU with memory of its own, which every byte reaches or leaves through a copy the stream queues."""

    @abstractmethod
    def copy(self, kind: CopyKind, target: int, origin: int, nbytes: int) -> None:
        """Queue a copy between two addresses. Host memory a copy reads may change once this returns."""


class CardTensor[E: Scalar, R: Rank = Rank, S: TensorStorage = TensorStorage, D: CardDevice = CardDevice](
    HostTensor[E, R, S, D]
):
    """Memory of a GPU that the host cannot read in place."""

    instead: ClassVar[str] = "copy it with numpy(), which waits for the work that produced it"

    @property
    def __array_interface__(self) -> NoReturn:
        raise self._host_refusal("__array_interface__")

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
        raise self._export_refusal()

    def __dlpack_device__(self) -> tuple[int, int]:
        raise self._export_refusal()

    def _export_refusal(self) -> TargetError:
        reason = f"krn exports no memory of {self.device.name} yet"
        return TargetError("a DLPack export", self.device.target.arch, reason, self.instead)

    def _host_refusal(self, protocol: str) -> TargetError:
        reason = f"a tensor on {self.device.name} lives in card memory, which the host cannot read"
        return TargetError(protocol, self.device.target.arch, reason, self.instead)

    def numpy(self) -> np.ndarray:
        """Copy to a new numpy array in the view's strides, after the work that produced this tensor and the work
        queued on the launch stream have run. A failure of either raises here."""
        held_calls.spoil()
        refuse_sub_byte(self._element, self.device.target.arch, "read back")
        stream = self.device.launch_stream()
        if self.producer is not None and self.producer is not stream:
            self.producer.sync()
        span = np.empty(max(self.nbytes, 1), np.uint8)
        stream.copy(CopyKind.D2H, span.ctypes.data, self._reached, self.nbytes)
        stream.sync()
        return self._over(span)


class SharedTensor[E: Scalar, R: Rank = Rank, S: TensorStorage = TensorStorage, D: SharedDevice = SharedDevice](
    HostMemory, HostTensor[E, R, S, D]
):
    """Memory that the host and the device both read in place."""

    @property
    @abstractmethod
    def contents(self) -> np.ndarray:
        """The bytes this view reaches, as a uint8 vector over the memory the device uses."""

    def _host_export(self) -> ArrayExport:
        span = self._settled("export")
        return host_export(self, self._view, span.ctypes.data, self.dtype, read_only=not self.permission.write)

    def _settled(self, what: str) -> np.ndarray:
        """`contents`, for `what`, once the work that wrote them and the launch stream's have run. A failure of either
        raises here."""
        held_calls.spoil()
        refuse_sub_byte(self._element, self.device.target.arch, what)
        stream = self.device.launch_stream()
        if self.producer is not None and self.producer is not stream:
            self.producer.sync()
        stream.sync()
        return self.contents

    def numpy(self) -> np.ndarray:
        """Copy to a new numpy array in the view's strides, after the work that produced this tensor has run."""
        return self._over(self._settled("read back").copy())


class StreamDevice[S: Stream, H: HostTensor](Device):
    """A device with a backend: the streams opened on it, and the tensors made in its memory.

    A vendor names its tensor class and its memory, opens its native streams and allocates its native storage."""

    lowering: ClassVar[Lowering]
    memory: ClassVar[str]
    provider: ClassVar[Provider] = Provider.POOL
    tensor: type[H]

    _default_stream: S

    @abstractmethod
    def _fill(self, tensor: H, image: np.ndarray) -> None:
        """Write the bytes of `image` over the span of a new tensor."""

    @abstractmethod
    def _hold(self, nbytes: int, allocation: Allocation) -> TensorStorage:
        """New memory of `nbytes` for work on the launch stream, freed when its last view dies."""

    @abstractmethod
    def _open(self) -> S:
        """A new stream of this device."""

    @cached_property
    def refusal(self) -> str | None:
        return self.default_backend.unavailable_reason()

    @property
    def default_stream(self) -> S:
        return self._default_stream

    def __init__(self, adapter: Adapter, alias: int, generation: int) -> None:
        super().__init__(adapter, alias, generation)
        self.name = adapter.name
        self._allocated = 0
        self._layouts = DenseViews(self.target.arch, self.memory)
        self._pool_record = Allocation(provider=self.provider, pool=self.token)
        self._streams: StreamSet[S] = StreamSet()

    def _every_stream(self) -> list[S]:
        return [self._default_stream, *self._streams]

    def _image(self, array: np.ndarray, *, packed: bool) -> tuple[type[Scalar], ViewDescriptor, np.ndarray]:
        """The element type, the view and the bytes of a device copy of `array`."""
        element = host_element(array, self.target.arch, packed)
        if element.sub_byte:
            return to_sketch(element), *packed_image(array, element, f"{self.memory} memory", self.memory)
        return to_sketch(element), self._view_of(array), array

    def _layout(self, dtype: type[Scalar], shape: tuple[int, ...]) -> tuple[ViewDescriptor, int]:
        """The dense view of a new tensor and the bytes to allocate for it."""
        return self._layouts(dtype, shape)

    def _lease(self, nbytes: int) -> TensorStorage:
        """The memory of a new tensor that nothing is copied into."""
        return self._hold(nbytes, self._pool_record)

    def _made(self, dtype: type[Scalar], view: ViewDescriptor, nbytes: int) -> H:
        return self.tensor(self, self._lease(nbytes), dtype, view)

    def _maker(self, dtype: type[Scalar] | Selector, *shape: int) -> Callable[[], Tensor]:
        resolved = dtype.resolve(self.target) if isinstance(dtype, Selector) else dtype
        return partial(self._made, resolved, *self._layout(resolved, shape))

    def _over(self, storage: TensorStorage, dtype: type[Scalar], view: ViewDescriptor) -> H:
        """The tensor `view` addresses in `storage`."""
        return self.tensor(self, storage, dtype, view)

    def _own(self, tensor: Tensor, what: str) -> H:
        """`tensor`, which must lie in this device's memory, as `what` says."""
        if isinstance(tensor, self.tensor) and tensor.device is self:
            return tensor
        raise TypeError(f"{what} of {self.name}, not a {type(tensor).__name__} of {tensor.device}")

    def _upload[E: Scalar, R: Rank](
        self, array: np.ndarray, *, packed: bool = False, route: Route = Route.COPY, normalized: bool = False
    ) -> Tensor[E, R]:
        """A device copy of the span of `array`, which keeps the array's strides. The array may change once this
        returns. The caller names `E` and `R`, which only the array's own dtype and rank decide, hence the cast."""
        held_calls.spoil()
        self.require_current()
        dtype, view, image = self._image(array, packed=packed)
        allocation = Allocation(provider=self.provider, pool=self.token, route=route, normalized=normalized)
        tensor = self._over(self._hold(max(view.span_bytes, 1), allocation), dtype, view)
        self._fill(tensor, image)
        return cast("Tensor[E, R]", tensor)

    def _view_of(self, array: np.ndarray) -> ViewDescriptor:
        """The view a device copy of `array` takes, with its shape, byte strides and writability. It starts at byte 0,
        since a copy takes the span from the array's first element."""
        view = host_view(array, self.lowering)
        return replace(view, byte_offset=0, owner=f"{self.memory} memory", device=self.memory)

    def allocated_bytes(self) -> int:
        """The bytes of every tensor this device has allocated so far, freed or not: what its streams bound their holds
        by."""
        return self._allocated

    def launch_stream(self) -> S:
        self.require_current()
        if (stream := current_stream.get()) is None:
            return self._default_stream
        if not isinstance(stream, type(self._default_stream)):
            raise TypeError("the current stream belongs to another backend")
        require_stream_owner(stream.device, self)
        return stream

    def record(self) -> Event:
        return Joined([stream.record() for stream in self._every_stream()])

    def stream(self) -> S:
        self.require_current()
        stream = self._open()
        self._streams.add(stream)
        return stream

    def sync(self) -> None:
        """Block until the work queued so far on every stream has run, then raise the failures of all of them, and
        release the holds of the launches it finished."""
        streams = self._every_stream()
        if len(streams) == 1:
            streams[0].sync()
        else:
            sync_streams(streams)


class CardDevice[S: CardStream, H: CardTensor](StreamDevice[S, H]):
    """A GPU with memory of its own, filled and read by the copies its streams queue."""

    def _fill(self, tensor: H, image: np.ndarray) -> None:
        stream = self.launch_stream()
        stream.copy(CopyKind.H2D, tensor._reached, image.ctypes.data, tensor.nbytes)
        stream.keep_launch("upload", (image, tensor))
        stream.produced((tensor,))

    def copy_bytes(
        self, destination: Tensor, source: Tensor, nbytes: int, *, after: Event, destination_offset: int = 0
    ) -> Event:
        """A device-to-device copy on the launch stream, after `after` and after the last write to `source`."""
        held_calls.spoil()
        into, origin = self._own(destination, COPY_BYTES), self._own(source, COPY_BYTES)
        require_byte_range(into.nbytes, origin.nbytes, nbytes, destination_offset)
        stream = self.launch_stream()
        stream.wait(after)
        stream.follow(origin)
        stream.copy(CopyKind.D2D, into._reached + destination_offset, origin._reached, nbytes)
        stream.keep_launch("copy_bytes", (origin, into))
        stream.produced((into,))
        return stream.record()

    def copy_out(self, destination: np.ndarray, source: Tensor) -> Event:
        """The copy of `source` back into the array `_upload` copied it from, on the launch stream after the work queued
        before it and the last write to `source` on another stream."""
        held_calls.spoil()
        origin, stream = self._own(source, COPY_OUT), self.launch_stream()
        stream.follow(origin)
        stream.copy(CopyKind.D2H, destination.ctypes.data, origin._reached, origin.nbytes)
        stream.keep_launch("copy_out", (destination, origin))
        return stream.record()


class SharedDevice[S: Stream, H: SharedTensor](StreamDevice[S, H]):
    """A device whose memory the host reads in place, so the host makes every copy. An import shares the exporter's own
    bytes where they fit what the device needs, in whole pages of `page` bytes when it is set."""

    page: ClassVar[int | None] = None

    @abstractmethod
    def _share(self, array: np.ndarray, allocation: Allocation, permission: Permission) -> TensorStorage:
        """The memory of `array` itself, as a tensor's storage."""

    def _fill(self, tensor: H, image: np.ndarray) -> None:
        tensor.contents[:] = span_of(image, tensor.nbytes)

    def _import_dlpack[E: Scalar](
        self, source: SupportsDLPack, dtype: type[E], *, write: bool = False, copy: bool = False
    ) -> Tensor[E]:
        """A tensor over the host array `source` exports, or with `copy` a read-only snapshot of one it cannot share."""
        held_calls.spoil()
        self.require_current()
        arch = self.target.arch
        refuse_sub_byte(from_sketch(dtype), arch, "import")
        array = np.from_dlpack(source)
        require_element(array.dtype, dtype, arch)
        view = self._view_of(array)
        if (reason := share_reason(array, write, self.page)) is None:
            exporter = type(source).__name__
            allocation = Allocation(provider=Provider.IMPORTED, pool="host", producer=exporter, route=Route.VIEW)
            storage = self._share(array, allocation, Permission(write=write, borrowed=True))
            storage.held = source, array
            return cast("Tensor[E]", self._over(storage, dtype, view))
        if not copy or write:
            raise TargetError("from_dlpack", arch, reason, instead_of_sharing(write))
        allocation = Allocation(provider=self.provider, pool=self.token, route=Route.DLPACK)
        snapshot = self._over(self._hold(max(view.span_bytes, 1), allocation), dtype, view)
        self._fill(snapshot, array)
        snapshot._storage.permission = Permission(write=False, copy=True)
        return cast("Tensor[E]", snapshot)

    def copy_bytes(
        self, destination: Tensor, source: Tensor, nbytes: int, *, after: Event, destination_offset: int = 0
    ) -> Event:
        """A copy the host makes at once, after `after` and after the work queued so far on every stream.

        That work may still write `source`, or read or write the memory of `destination`."""
        held_calls.spoil()
        into, origin = self._own(destination, COPY_BYTES), self._own(source, COPY_BYTES)
        require_byte_range(into.nbytes, origin.nbytes, nbytes, destination_offset)
        after.wait()
        self.record().wait()
        into.contents[destination_offset : destination_offset + nbytes] = origin.contents[:nbytes]
        return Joined(())
