"""The interop standards krn reads arrays through, and the exports they read into.

Each standard is an adapter, a `Standard` subclass that patos registers, with `can_read(obj)` and `read(obj, request)`.
`read_export` tries the adapters in registration order, which is the order the classes below are defined in: DLPack,
the CUDA array interface (refused by name), the NumPy array protocol, then nested sequences and Python scalars. The
first adapter that claims an object reads it into an `ArrayExport`: the shape, the strides in elements, the element
type, the handles that address its memory, and the owner that keeps that memory alive. `krn.tensor` places the export
on its target (`runtime/factories.py`), and a host export becomes a NumPy view with no copy through `host_array`.
"""

import ctypes
from abc import ABC, ABCMeta, abstractmethod
from collections.abc import Buffer, Hashable, Mapping, Sequence
from enum import StrEnum, auto
from types import CapsuleType
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

import numpy as np
from patos import Registry

from .._devices.allocation import Route
from .._devices.owner import DLDevice, dlpack_owner, negotiate_stream
from .._internals.dataclass import value
from .._internals.dlpack_abi import DLDataType, DLManagedTensor, DLManagedTensorVersioned, DLTensor
from .._internals.layout import ViewDescriptor
from ..compiler.dtypes import to_sketch
from ..errors import PlacementError, TargetError, require_aligned
from ..frontend.memory import SupportsDLPack, Tensor
from ..hw.enums import DeviceKind
from ..types.numbers.scalar import Scalar
from . import api
from .arguments import CARD_NUMPY, card_dtype, numpy_dtype

try:
    import ml_dtypes
except ImportError:  # the bfloat16 and narrow float codes need ml_dtypes, an optional install
    ml_dtypes = None

if TYPE_CHECKING:
    from .api import Device

KDL_METAL = 8  # kDLMetal of the DLPack standard, the device type of an MPS tensor
_READ_ONLY, _IS_COPIED, _SUBBYTE_PADDED = 1, 2, 4  # the DLPACK_FLAG_BITMASK_ bits of the versioned record
_LEGACY, _VERSIONED = b"dltensor", b"dltensor_versioned"
_TAKEN = {_LEGACY: b"used_dltensor", _VERSIONED: b"used_dltensor_versioned"}  # the capsule names point at these

# (DLPack code, bits) of the element types krn reads, and the NumPy dtype each one is
_DL_NUMPY = {
    (0, 8): np.int8, (0, 16): np.int16, (0, 32): np.int32, (0, 64): np.int64,
    (1, 8): np.uint8, (1, 16): np.uint16, (1, 32): np.uint32, (1, 64): np.uint64,
    (2, 16): np.float16, (2, 32): np.float32, (2, 64): np.float64,
    (6, 8): np.bool_,
}  # fmt: skip
# the ml_dtypes types of the codes krn stores one element a byte, which is how a padded FP6 or FP4 array holds them
_ML_DTYPES = {
    (4, 16): "bfloat16", (10, 8): "float8_e4m3fn", (12, 8): "float8_e5m2", (11, 8): "float8_e4m3fnuz",
    (13, 8): "float8_e5m2fnuz", (14, 8): "float8_e8m0fnu", (15, 6): "float6_e2m3fn", (16, 6): "float6_e3m2fn",
    (17, 4): "float4_e2m1fn",
}  # fmt: skip
_DL_UNREAD = {
    (7, 8): "float8_e3m4",
    (8, 8): "float8_e4m3",
    (9, 8): "float8_e4m3b11fnuz",
}  # DLPack's names krn reads no type for

# taken by item, so each is krn's own function object: an attribute of `ctypes.pythonapi` is shared by the whole
# process, and warp sets other argument types on it at import
_api = ctypes.pythonapi
_capsule_is_valid = _api["PyCapsule_IsValid"]
_capsule_is_valid.restype, _capsule_is_valid.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p]
_capsule_pointer = _api["PyCapsule_GetPointer"]
_capsule_pointer.restype, _capsule_pointer.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p]
_capsule_rename = _api["PyCapsule_SetName"]
_capsule_rename.restype, _capsule_rename.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p]


@runtime_checkable
class SupportsArrayInterface(Protocol):
    """The NumPy array protocol: an object whose `__array__` gives the array it holds."""

    def __array__(self) -> np.ndarray: ...


@runtime_checkable
class SupportsNumpyInterface(Protocol):
    """The NumPy array interface: a mapping that names a host pointer, a shape, a typestr and strides."""

    @property
    def __array_interface__(self) -> Mapping[str, Hashable]: ...


@runtime_checkable
class SupportsCUDAArrayInterface(Protocol):
    """The CUDA array interface: a mapping that names a device pointer, a shape, a typestr and strides."""

    @property
    def __cuda_array_interface__(self) -> Mapping[str, Hashable]: ...


type Nested = Sequence[Nested] | int | float | bool
type Source = (
    SupportsDLPack | SupportsArrayInterface | SupportsNumpyInterface | SupportsCUDAArrayInterface | Buffer | Nested
)


class HandleKind(StrEnum):
    HOST_POINTER = auto()  # an address in host memory
    DEVICE_POINTER = auto()  # an address in device memory, valid on the device its handle names


@value
class Handle:
    """One address of an export's memory: the pointer, the kind of device it is valid on, and the kind of address."""

    pointer: int
    device: DeviceKind
    kind: HandleKind


class DLPackLease:
    """A DLPack tensor a producer exported and this process took. The memory stays valid while the lease lives, and
    collecting the lease runs the producer's deleter, which releases the export."""

    def __init__(self, address: int, *, versioned: bool) -> None:
        self._address, self._versioned = address, versioned
        self._record = (DLManagedTensorVersioned if versioned else DLManagedTensor).from_address(address)

    def __del__(self) -> None:
        self._record.deleter(self._address)

    @property
    def tensor(self) -> DLTensor:
        return self._record.dl_tensor

    @property
    def flags(self) -> int:
        return self._record.flags if isinstance(self._record, DLManagedTensorVersioned) else 0


def take(capsule: CapsuleType) -> DLPackLease:
    """The lease of an untaken DLPack capsule, which renames so no second consumer takes it. A capsule of another
    name is refused."""
    name = next((taken for taken in (_VERSIONED, _LEGACY) if _capsule_is_valid(id(capsule), taken)), None)
    if name is None:
        raise TypeError(f"{type(capsule).__name__} is not an untaken DLPack tensor")
    address = _capsule_pointer(id(capsule), name)
    _capsule_rename(id(capsule), _TAKEN[name])
    return DLPackLease(address, versioned=name == _VERSIONED)


type Owner = Buffer | SupportsDLPack | DLPackLease | Tensor  # what keeps an export's memory alive


@value
class ArrayExport:
    """What a standard reads an object into. `shape` and `strides` (in elements) describe the view: element `i` is at
    the first handle's pointer plus `byte_offset` plus the strides. `owner` keeps the memory alive, and `read_only`
    forbids writes. `copied` says the producer copied the bytes for this export. `producer` is the DLPack producer a
    device imports through its own protocol, which a device export must name."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: type[Scalar]
    handles: tuple[Handle, ...]
    owner: Owner
    route: Route
    byte_offset: int = 0
    read_only: bool = False
    copied: bool = False
    producer: SupportsDLPack | None = None

    def __post_init__(self) -> None:
        if not self.handles:
            raise ValueError("an export names at least one handle to its memory")
        if len(self.strides) != len(self.shape):
            raise ValueError(f"an export of shape {self.shape} gives {len(self.strides)} strides")
        if not self.host and self.producer is None:
            raise ValueError("a device export names the DLPack producer that its device imports")

    @property
    def host(self) -> bool:
        return self.handles[0].kind is HandleKind.HOST_POINTER


@value
class Request:
    """What the consumer asks of an export: the device the tensor is for, the element type it takes (None: the object's
    own), and whether it takes a copy (None: a view where the device can share the memory)."""

    target: Device
    dtype: type[Scalar] | None = None
    copy: bool | None = None


class Memory:
    """The bytes an export addresses, exported through the buffer protocol. A NumPy array built over a `Memory` keeps it
    alive, and through it the export's owner, for as long as the array lives."""

    def __init__(self, owner: Owner, address: int, nbytes: int, *, read_only: bool) -> None:
        self.owner, self._address, self._nbytes, self._read_only = owner, address, nbytes, read_only

    def __buffer__(self, flags: int) -> memoryview:
        view = memoryview((ctypes.c_uint8 * self._nbytes).from_address(self._address))
        return view.toreadonly() if self._read_only else view


def host_array(export: ArrayExport) -> np.ndarray:
    """A NumPy array over the host memory of `export`, with no copy. Its buffer spans the bytes the strides reach, so
    the array keeps the owner alive, and it is read-only where the export is."""
    element = numpy_dtype(export.dtype, CARD_NUMPY)
    strides = tuple(stride * element.itemsize for stride in export.strides)
    empty = 0 in export.shape
    reach = [] if empty else [(n - 1) * s for n, s in zip(export.shape, strides, strict=True)]
    low = export.byte_offset + sum(step for step in reach if step < 0)
    high = low if empty else export.byte_offset + sum(step for step in reach if step > 0) + element.itemsize
    memory = Memory(export.owner, export.handles[0].pointer + low, high - low, read_only=export.read_only)
    return np.ndarray(export.shape, element, buffer=memory, offset=export.byte_offset - low, strides=strides)


def host_export(owner: Owner, view: ViewDescriptor, base: int, dtype: type[Scalar], *, read_only: bool) -> ArrayExport:
    """The export of a tensor's host-readable bytes, which start at `base`: the view's first element sits `start` bytes
    past it, as the view's storage is laid out, and `owner` is the tensor that keeps the bytes alive."""
    return ArrayExport(
        shape=view.shape,
        strides=tuple(stride // view.itemsize for stride in view.byte_strides),
        dtype=dtype,
        handles=(Handle(pointer=base, device=DeviceKind.CPU, kind=HandleKind.HOST_POINTER),),
        owner=owner,
        byte_offset=view.byte_offset - view.start,
        read_only=read_only,
        route=Route.VIEW,
    )


class HostMemory(metaclass=ABCMeta):
    """The producer side of a tensor whose bytes the host reads without a copy: CPU memory, and the shared storage of an
    Apple GPU, which the host maps too. Every protocol reads the one export the tensor makes, so a NumPy view, a buffer
    and a DLPack capsule are the same memory, owned by the tensor, and a launch that writes it shows through them."""

    @property
    def __array_interface__(self) -> dict[str, Hashable]:
        return host_array(self._host_export()).__array_interface__

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> np.ndarray:
        array = host_array(self._host_export())
        if dtype is not None and np.dtype(dtype) != array.dtype:
            if copy is False:
                raise ValueError(f"a tensor of {array.dtype} needs a copy to read as {np.dtype(dtype)}, and copy=False")
            return array.astype(dtype)
        return array.copy() if copy else array

    def __buffer__(self, flags: int) -> memoryview:
        return memoryview(host_array(self._host_export()))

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
        return host_array(self._host_export()).__dlpack__(max_version=max_version, copy=copy)

    def __dlpack_device__(self) -> tuple[int, int]:
        return DLDevice.CPU, 0

    @abstractmethod
    def _host_export(self) -> ArrayExport:
        """The export of this tensor's bytes, after the work that wrote them has settled."""


class Standard(Registry, ABC):
    """An interop standard krn reads an object through. The subclasses register in the order the module defines them,
    which is the order `read_export` tries them in."""

    protocol: ClassVar[str]  # the name the refusal of an unsupported object lists

    @classmethod
    @abstractmethod
    def can_read(cls, obj: Source) -> bool:
        """Whether `obj` implements the standard."""

    @classmethod
    @abstractmethod
    def read(cls, obj: Source, request: Request) -> ArrayExport:
        """The export of `obj`, shared with no copy where the standard and the target allow it, else refused by name."""


def read_export(obj: Source, request: Request) -> ArrayExport:
    """The export of `obj` by the first standard that reads it."""
    for standard in Standard.implementations():
        if standard.can_read(obj):
            return standard.read(obj, request)
    protocols = ", ".join(standard.protocol for standard in Standard.implementations())
    raise TypeError(f"krn.tensor reads an object through {protocols}, and {type(obj).__name__} has none of them")


def _capsule(producer: SupportsDLPack, request: Request, stream: int | None) -> CapsuleType:
    """The DLPack capsule of `producer` on the device it lives on, asked for the newest version krn reads. A producer
    that predates `max_version` takes the call it understands, and a view is asked for by `copy=False` only."""
    device = producer.__dlpack_device__()
    copy = False if request.copy is False else None
    try:
        return producer.__dlpack__(stream=stream, max_version=(1, 4), dl_device=device, copy=copy)
    except TypeError:
        return producer.__dlpack__() if stream is None else producer.__dlpack__(stream=stream)


def _dense(shape: tuple[int, ...]) -> tuple[int, ...]:
    """The strides, in elements, of a C-order dense array of `shape`."""
    strides, stride = [], 1
    for size in reversed(shape):
        strides.append(stride)
        stride *= size
    return tuple(reversed(strides))


def _host_dtype(dtype: DLDataType) -> np.dtype | None:
    """The NumPy dtype of a DLPack data type krn reads, or None where no NumPy or ml_dtypes type is that element."""
    if (dtype.code, dtype.bits) in _DL_NUMPY:
        return np.dtype(_DL_NUMPY[dtype.code, dtype.bits])
    name = _ML_DTYPES.get((dtype.code, dtype.bits))
    if name is None or ml_dtypes is None or not hasattr(ml_dtypes, name):
        return None
    return np.dtype(getattr(ml_dtypes, name))


def _element(dtype: DLDataType, *, padded: bool, arch: str) -> type[Scalar]:
    """The krn element type of a DLPack data type, or a named refusal of `arch`. A sub-byte element is bit-packed unless
    the producer pads each one to a byte, and krn reads only the padded layout, which holds one element a byte."""
    host = _host_dtype(dtype)
    if host is None or dtype.lanes != 1:
        named = _ML_DTYPES.get((dtype.code, dtype.bits)) or _DL_UNREAD.get((dtype.code, dtype.bits), "an element")
        raise TargetError(
            "the DLPack element type",
            arch,
            f"{named} (DLPack type code {dtype.code}, {dtype.bits} bits, {dtype.lanes} lanes) has no krn element type",
            "copy the array with krn.tensor(x, dtype=...) to an element type krn stores",
        )
    if dtype.bits < 8 and not padded:
        raise TargetError(
            "the packed DLPack element type",
            arch,
            f"its {dtype.bits}-bit elements are packed together, and this export does not pad each one to a byte",
            "copy the array with krn.tensor(x), which reads its elements",
        )
    return to_sketch(card_dtype(host, arch))


def _unshared(caught: BufferError, request: Request) -> TargetError:
    """The named refusal of a producer that cannot export its memory as DLPack describes it."""
    return TargetError(
        "tensor",
        request.target.target.arch,
        f"the producer cannot share its memory as DLPack describes it: {caught}",
        "copy the array with krn.tensor(x), which copies what DLPack cannot describe",
    )


def _array_export(array: np.ndarray, *, owner: Owner, route: Route, arch: str) -> ArrayExport:
    """The export of a NumPy array the host owns, which the caller keeps as `owner`."""
    require_aligned(array)
    return ArrayExport(
        shape=array.shape,
        strides=tuple(stride // array.itemsize for stride in array.strides),
        dtype=to_sketch(card_dtype(array.dtype, arch)),
        handles=(Handle(pointer=array.ctypes.data, device=DeviceKind.CPU, kind=HandleKind.HOST_POINTER),),
        owner=owner,
        read_only=not array.flags.writeable,
        route=route,
    )


def _host_copy(obj: Source, request: Request) -> ArrayExport:
    """The export of a host object's bytes, copied through its array protocol: the copy the DLPack standard falls back
    to. It records the DLPack route and no producer, so the target copies it rather than importing it."""
    array = np.asarray(obj)
    return _array_export(array, owner=array, route=Route.DLPACK, arch=request.target.target.arch)


def _dlpack_export(
    producer: SupportsDLPack, lease: DLPackLease, request: Request, device: DeviceKind, kind: HandleKind
) -> ArrayExport:
    """The export of a DLPack tensor the lease took. A strided tensor keeps its strides; a null strides pointer means
    dense C order, as DLPack defines it."""
    tensor = lease.tensor
    shape = tuple(tensor.shape[axis] for axis in range(tensor.ndim))
    strides = tuple(tensor.strides[axis] for axis in range(tensor.ndim)) if tensor.strides else _dense(shape)
    return ArrayExport(
        shape=shape,
        strides=strides,
        dtype=_element(tensor.dtype, padded=bool(lease.flags & _SUBBYTE_PADDED), arch=request.target.target.arch),
        handles=(Handle(pointer=tensor.data or 0, device=device, kind=kind),),
        owner=lease,
        byte_offset=tensor.byte_offset,
        read_only=bool(lease.flags & _READ_ONLY),
        copied=bool(lease.flags & _IS_COPIED),
        route=Route.DLPACK,
        producer=producer,
    )


class DLPack(Standard):
    """A DLPack producer. Host memory is read in place. Device memory is read only on the device that owns it, since
    DLPack has no device-to-device route yet."""

    protocol = "__dlpack__"

    @classmethod
    def can_read(cls, obj: Source) -> bool:
        return isinstance(obj, SupportsDLPack)

    @classmethod
    def read(cls, obj: Source, request: Request) -> ArrayExport:
        if not isinstance(obj, SupportsDLPack):
            raise TypeError(f"{type(obj).__name__} exposes no DLPack producer")
        device_type, device_id = obj.__dlpack_device__()
        if device_type == KDL_METAL:
            raise TargetError(
                "from_dlpack",
                "metal",
                "an MPS array is written on torch's command queue, which DLPack does not order for krn",
                "call torch.mps.synchronize(), then copy the array with krn.tensor(x, device=...)",
            )
        if device_type == DLDevice.CPU:
            try:
                lease = take(_capsule(obj, request, None))
            except BufferError as caught:  # DLPack cannot describe the memory: ml_dtypes, misaligned strides
                if request.copy is False:
                    raise _unshared(caught, request) from None
                return _host_copy(obj, request)
            return _dlpack_export(obj, lease, request, DeviceKind.CPU, HandleKind.HOST_POINTER)
        owner = dlpack_owner(api.device_session(), device_type, device_id)
        if owner is not request.target:
            raise PlacementError(
                f"the array is on {owner.token}, not {request.target.token}",
                f"copy it to {request.target.token} on its own device, or create the tensor on {owner.token}",
            )
        stream = negotiate_stream(device_type, owner.dlpack_stream())
        try:
            lease = take(_capsule(obj, request, stream))
        except BufferError as caught:
            raise _unshared(caught, request) from None
        return _dlpack_export(obj, lease, request, DeviceKind.GPU, HandleKind.DEVICE_POINTER)


class CUDAArrayInterface(Standard):
    """The CUDA array interface. krn wraps no device pointer from it yet, so it is refused by name, with the DLPack
    route that imports the same memory."""

    protocol = "__cuda_array_interface__"

    @classmethod
    def can_read(cls, obj: Source) -> bool:
        return isinstance(obj, SupportsCUDAArrayInterface)

    @classmethod
    def read(cls, obj: Source, request: Request) -> ArrayExport:
        target = request.target
        raise TargetError(
            "tensor",
            target.target.arch,
            f"{target.token} cannot wrap the device pointer of __cuda_array_interface__ into a tensor",
            "export the array through __dlpack__, which krn imports on the device that owns it",
        )


class ArrayProtocol(Standard):
    """The NumPy array protocol, `__array_interface__` or `__array__`: the array the object holds, on the host."""

    protocol = "__array_interface__ or __array__"

    @classmethod
    def can_read(cls, obj: Source) -> bool:
        return hasattr(obj, "__array_interface__") or hasattr(obj, "__array__")

    @classmethod
    def read(cls, obj: Source, request: Request) -> ArrayExport:
        array = np.asarray(obj)
        return _array_export(array, owner=array, route=Route.ARRAY, arch=request.target.target.arch)


class BufferProtocol(Standard):
    """The buffer protocol (PEP 3118): a `memoryview`, `bytes`, `array.array` or any other exporter of a buffer."""

    protocol = "the buffer protocol"

    @classmethod
    def can_read(cls, obj: Source) -> bool:
        return isinstance(obj, Buffer)

    @classmethod
    def read(cls, obj: Source, request: Request) -> ArrayExport:
        if not isinstance(obj, Buffer):
            raise TypeError(f"{type(obj).__name__} exports no buffer")
        array = np.asarray(memoryview(obj))  # the exporter's format names the element: bytes are uint8, not text
        return _array_export(array, owner=array, route=Route.BUFFER, arch=request.target.target.arch)


class NestedSequence(Standard):
    """A nested sequence or a Python scalar, copied into a NumPy array. A Python float is float32, as torch makes it."""

    protocol = "a nested sequence or a Python scalar"

    @classmethod
    def can_read(cls, obj: Source) -> bool:
        return isinstance(obj, list | tuple | int | float | bool)

    @classmethod
    def read(cls, obj: Source, request: Request) -> ArrayExport:
        array = np.asarray(obj)
        if request.dtype is None and array.dtype == np.float64:
            array = array.astype(np.float32)
        return _array_export(array, owner=array, route=Route.SEQUENCE, arch=request.target.target.arch)
