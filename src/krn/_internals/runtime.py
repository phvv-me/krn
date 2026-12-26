import ctypes
from abc import abstractmethod
from collections.abc import Callable, Hashable
from dataclasses import replace
from enum import Enum, auto
from functools import partial
from types import CapsuleType
from typing import ClassVar, NoReturn, cast

import numpy as np

from .. import Tensor
from .._devices.owner import DLDevice
from ..compiler.dtypes import to_sketch
from ..errors import StreamOwnerError, TargetError
from ..frontend.tile import Rank
from ..hw.devices.base import Adapter
from ..ops.host_tensor import HostTensor
from ..runtime import held_calls
from ..runtime.api import Device, Event, Stream, current_stream
from ..runtime.arguments import host_element, host_view, numpy_dtype, packed_image, refuse_sub_byte
from ..runtime.completion import Joined, Marker, QueuedStream, StreamSet, sync_streams
from ..runtime.dense_views import DenseViews
from ..runtime.storage import TensorStorage
from ..types.numbers.scalar import Scalar
from .dlpack_abi import HostBytes
from .layout import ViewDescriptor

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
    HostTensor[E, R, S, D]
):
    """Memory that the host and the device both read in place."""

    @property
    @abstractmethod
    def contents(self) -> np.ndarray:
        """The bytes this view reaches, as a uint8 vector over the memory the device uses."""

    @property
    def __array_interface__(self) -> dict[str, Hashable]:
        return self._in_place().__array_interface__

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> np.ndarray:
        return np.asarray(self._in_place(), dtype=dtype, copy=copy)

    def __buffer__(self, flags: int) -> memoryview:
        return memoryview(self._in_place())

    def __dlpack__(
        self,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> CapsuleType:
        if stream is not None:
            raise BufferError("host memory has no stream to order a consumer against: pass stream=None")
        if dl_device is not None and tuple(dl_device) != (DLDevice.CPU, 0):
            raise BufferError(f"this tensor is host memory on the CPU, so it cannot be exported to {tuple(dl_device)}")
        return self._in_place().__dlpack__(max_version=max_version, copy=copy)

    def __dlpack_device__(self) -> tuple[int, int]:
        return DLDevice.CPU, 0

    def _in_place(self) -> np.ndarray:
        """The elements in the memory they live in, which the array keeps alive, once the work that wrote them ran."""
        span = self._settled("export")
        return self._over(HostBytes(self, span.ctypes.data, span.nbytes, writable=self.writable))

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

    A vendor names its tensor class, opens its native streams and allocates its native storage."""

    page: ClassVar[int] = 1
    tensor: type[H]

    _default_stream: S

    @abstractmethod
    def _fill(self, tensor: H, image: np.ndarray) -> None:
        """Write the bytes of `image` over the span of a new tensor."""

    @abstractmethod
    def _hold(self, nbytes: int) -> TensorStorage:
        """New memory of `nbytes` for work on the launch stream, freed when its last view dies."""

    @abstractmethod
    def _open(self) -> S:
        """A new stream of this device."""

    @property
    def default_stream(self) -> S:
        return self._default_stream

    def __init__(self, adapter: Adapter, alias: int) -> None:
        super().__init__(adapter, alias)
        self.name = adapter.name
        self._allocated = 0
        self._layouts = DenseViews(self.target.arch)
        self._streams: StreamSet[S] = StreamSet()

    def _every_stream(self) -> list[S]:
        return [self._default_stream, *self._streams]

    def _image(self, array: np.ndarray, *, packed: bool) -> tuple[type[Scalar], ViewDescriptor, np.ndarray]:
        """The element type, the view and the bytes of a device copy of `array`."""
        element = host_element(array, self.target.arch, packed)
        if element.sub_byte:
            return to_sketch(element), *packed_image(array, element)
        return to_sketch(element), host_view(array), array

    def _layout(self, dtype: type[Scalar], shape: tuple[int, ...]) -> tuple[ViewDescriptor, int]:
        """The dense view of a new tensor and the bytes to allocate for it."""
        return self._layouts(dtype, shape)

    def _lease(self, nbytes: int) -> TensorStorage:
        """The memory of a new tensor that nothing is copied into."""
        return self._hold(nbytes)

    def _made(self, dtype: type[Scalar], view: ViewDescriptor, nbytes: int) -> H:
        return self.tensor(self, self._lease(nbytes), dtype, view)

    def _maker(self, dtype: type[Scalar], *shape: int) -> Callable[[], Tensor]:
        return partial(self._made, dtype, *self._layout(dtype, shape))

    def _over(self, storage: TensorStorage, dtype: type[Scalar], view: ViewDescriptor) -> H:
        """The tensor `view` addresses in `storage`."""
        return self.tensor(self, storage, dtype, view)

    def _own(self, tensor: Tensor, what: str) -> H:
        """`tensor`, which must lie in this device's memory, as `what` says."""
        if isinstance(tensor, self.tensor) and tensor.device is self:
            return tensor
        raise TypeError(f"{what} of {self.name}, not a {type(tensor).__name__} of {tensor.device}")

    def _upload[E: Scalar, R: Rank](self, array: np.ndarray, *, packed: bool = False) -> Tensor[E, R]:
        """A device copy of the span of `array`, which keeps the array's strides. The array may change once this
        returns. The caller names `E` and `R`, which only the array's own dtype and rank decide, hence the cast."""
        held_calls.spoil()
        dtype, view, image = self._image(array, packed=packed)
        tensor = self._over(self._hold(max(view.span_bytes, 1)), dtype, view)
        self._fill(tensor, image)
        return cast("Tensor[E, R]", tensor)

    def _adopt(self, array: np.ndarray, *, writable: bool) -> TensorStorage | None:
        """The memory of `array` itself as a tensor's storage, or None where this device cannot map it."""
        return None

    def share[E: Scalar](self, array: np.ndarray, element: type[E], *, write: bool) -> Tensor[E] | None:
        """The tensor of `Device.share`, for an array that is dense, aligned, not empty and in whole pages of `page`
        bytes, that the caller lets a kernel write where it would, and that holds `element`."""
        held, address = array.flags, array.ctypes.data
        lies = held.aligned and held.c_contiguous and (held.writeable or not write)
        paged = array.nbytes and not (address % self.page or array.nbytes % self.page)
        if not (self.shares_host and lies and paged and array.dtype == numpy_dtype(element)):
            return None
        if (storage := self._adopt(array, writable=write)) is None:
            return None
        storage.held = array
        view = replace(host_view(array), base_mod_16=address % 16)
        return cast("Tensor[E]", self._over(storage, element, view))

    def allocated_bytes(self) -> int:
        """The bytes of every tensor this device has allocated so far, freed or not: what its streams bound their holds
        by."""
        return self._allocated

    def launch_stream(self) -> S:
        if (stream := current_stream.get()) is None:
            return self._default_stream
        if stream.device is not self or not isinstance(stream, type(self._default_stream)):
            raise StreamOwnerError(
                f"the stream belongs to another device, {stream.device.token}, but the launch runs on {self.token}",
                "Create the stream with `device.stream()` of the executing device",
            )
        return stream

    def record(self) -> Event:
        return Joined([stream.record() for stream in self._every_stream()])

    def stream(self) -> S:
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
    """A device whose memory the host reads in place, so the host makes every copy."""

    def _fill(self, tensor: H, image: np.ndarray) -> None:
        tensor.contents[:] = span_of(image, tensor.nbytes)
