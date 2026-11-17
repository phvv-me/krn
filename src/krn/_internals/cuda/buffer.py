"""Device memory as a CUDA array, exchanged without a copy through the CUDA array interface and DLPack."""

from types import CapsuleType
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, runtime_checkable

import numpy as np

from ...runtime.retained import Retained
from ..layout import ViewDescriptor
from .dlpack import KDL_CUDA, Lease, export, take
from .native_buffer import NativeBuffer

if TYPE_CHECKING:
    from cuda.core import Buffer


class ArrayInterface(TypedDict):
    """The CUDA array interface (version 3) of a device array. `strides` in bytes, None when dense row-major."""

    version: int
    shape: tuple[int, ...]
    typestr: str
    data: tuple[int, bool]
    strides: tuple[int, ...] | None
    stream: NotRequired[int | None]


@runtime_checkable
class Interfaced(Protocol):
    """Any device array that publishes the CUDA array interface: torch, CuPy, Numba and this buffer."""

    @property
    def __cuda_array_interface__(self) -> ArrayInterface: ...


class Dlpackable(Protocol):
    """Any array that exports DLPack for a CUDA device."""

    def __dlpack__(self, *, stream: int | None = None) -> CapsuleType: ...

    def __dlpack_device__(self) -> tuple[int, int]: ...


# What keeps a buffer's bytes alive: the cuda.core allocation, the array it was imported from, or a DLPack lease.
type Owner = Buffer | Interfaced | Lease | NativeBuffer


class DeviceBuffer(Retained):
    """Device memory laid out by `view` from `address`, and the `owner` that keeps those bytes alive.

    An array of another module comes in through `imported` or `from_dlpack` without a copy, and the buffer exports
    through `__cuda_array_interface__` and `__dlpack__` the same way.
    """

    def __init__(self, *, address: int, view: ViewDescriptor, owner: Owner, device: int) -> None:
        self.address, self.view, self.owner, self.device = address, view, owner, device

    @classmethod
    def from_dlpack(cls, source: Dlpackable) -> DeviceBuffer:
        """The buffer of a DLPack tensor on a CUDA device, which the buffer keeps alive until it is collected."""
        lease = take(source.__dlpack__())
        return cls(
            address=lease.address,
            view=_view(lease.shape, lease.byte_strides, lease.dtype, lease.device),
            owner=lease,
            device=lease.device,
        )

    @classmethod
    def imported(cls, source: Interfaced, *, device: int) -> DeviceBuffer:
        """The buffer of an array that publishes the CUDA array interface. The interface names no device, so the caller
        names the one the array lives on."""
        interface = source.__cuda_array_interface__
        return cls(
            address=interface["data"][0],
            view=_view(tuple(interface["shape"]), interface["strides"], np.dtype(interface["typestr"]), device),
            owner=source,
            device=device,
        )

    @property
    def __cuda_array_interface__(self) -> ArrayInterface:
        return {
            "version": 3,
            "shape": self.view.shape,
            "typestr": self.dtype.str,
            "data": (self.address, False),
            "strides": self.view.byte_strides,
        }

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self.view.dtype)

    def __dlpack__(self, *, stream: int | None = None) -> CapsuleType:
        return export(self)

    def __dlpack_device__(self) -> tuple[int, int]:
        return KDL_CUDA, self.device

    @property
    def shape(self) -> tuple[int, ...]:
        return self.view.shape


def _view(shape: tuple[int, ...], byte_strides: tuple[int, ...] | None, dtype: np.dtype, device: int) -> ViewDescriptor:
    """The layout of a buffer: dense row-major when the source gave no strides, else the strides it gave."""
    if byte_strides is None:
        return ViewDescriptor.contiguous(
            shape, itemsize=dtype.itemsize, dtype=dtype.name, owner="cuda-python", device=f"cuda:{device}"
        )
    return ViewDescriptor(
        shape=shape,
        byte_strides=byte_strides,
        itemsize=dtype.itemsize,
        dtype=dtype.name,
        owner="cuda-python",
        device=f"cuda:{device}",
    )
