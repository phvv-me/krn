"""DLPack exchange of device buffers: the capsule that exports one, and the lease on the tensor another library exports.

An export keeps its buffer alive in a registry until a consumer runs the managed tensor's deleter. A consumer takes the
capsule's tensor as a lease, and the lease runs the deleter when it is collected. A capsule nobody took releases its
export at a later export, once nothing holds the capsule, since a capsule's own destructor cannot run Python.
"""

import ctypes
import sys
from types import CapsuleType
from typing import TYPE_CHECKING

import numpy as np

from ..dlpack_abi import DELETER, DLDataType, DLDevice, DLManagedTensor, DLTensor

if TYPE_CHECKING:
    from .buffer import DeviceBuffer

KDL_CUDA = 2  # the DLPack device type of CUDA device memory
_NAME, _TAKEN = b"dltensor", b"used_dltensor"
_KINDS = {"i": 0, "u": 1, "f": 2, "b": 6}  # kDLInt, kDLUInt, kDLFloat, kDLBool
_CODES = {code: kind for kind, code in _KINDS.items()}
_UNHELD = 2  # references to a capsule held by its export alone: the export's attribute, and the argument of getrefcount

# taken by item, so each is a function object of krn's own (see `krn.runtime.interop`)
_api = ctypes.pythonapi
_new_capsule = _api["PyCapsule_New"]
_new_capsule.restype, _new_capsule.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_capsule_is_valid = _api["PyCapsule_IsValid"]
_capsule_is_valid.restype, _capsule_is_valid.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p]
_capsule_pointer = _api["PyCapsule_GetPointer"]
_capsule_pointer.restype, _capsule_pointer.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p]
_capsule_rename = _api["PyCapsule_SetName"]
_capsule_rename.restype, _capsule_rename.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p]
_decref = _api["Py_DecRef"]
_decref.restype, _decref.argtypes = None, [ctypes.c_void_p]

_EXPORTS: dict[int, _Export] = {}  # managed tensor address -> the export it describes, alive until its deleter runs


class Lease:
    """A DLPack tensor a producer exported and this process took. Its memory stays valid while the lease lives, and
    collecting the lease runs the producer's deleter."""

    def __init__(self, managed: int) -> None:
        self._managed = managed
        self._record = _managed_at(managed)

    def __del__(self) -> None:
        self._record.deleter(self._managed)

    @property
    def address(self) -> int:
        """The address of the first element: the data pointer moved by the tensor's byte offset."""
        tensor = self._record.dl_tensor
        return tensor.data + tensor.byte_offset

    @property
    def byte_strides(self) -> tuple[int, ...] | None:
        """The strides in bytes, or None for dense row-major memory, which DLPack says with a null strides pointer."""
        tensor = self._record.dl_tensor
        if not tensor.strides:
            return None
        itemsize = self.dtype.itemsize
        return tuple(tensor.strides[axis] * itemsize for axis in range(tensor.ndim))

    @property
    def device(self) -> int:
        """The ordinal of the CUDA device the memory lives on; any other device type is refused."""
        device = self._record.dl_tensor.device
        if device.device_type != KDL_CUDA:
            raise TypeError(f"DLPack device type {device.device_type} is not CUDA device memory")
        return device.device_id

    @property
    def dtype(self) -> np.dtype:
        return _numpy_type(self._record.dl_tensor.dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        tensor = self._record.dl_tensor
        return tuple(tensor.shape[axis] for axis in range(tensor.ndim))


class _Export:
    """The buffer an exported tensor reads, the DLPack records describing it, and the capsule offering them. The export
    is alive until its deleter runs, or until `_release_unheld` finds the capsule untaken and unheld."""

    def __init__(self, buffer: DeviceBuffer) -> None:
        self.buffer = buffer
        rank = len(buffer.shape)
        self._shape = (ctypes.c_int64 * rank)(*buffer.shape)
        self._strides = (ctypes.c_int64 * rank)(*buffer.view.element_strides)
        tensor = DLTensor(
            data=buffer.address,
            device=DLDevice(KDL_CUDA, buffer.device),
            ndim=rank,
            dtype=_dl_type(buffer.dtype),
            shape=ctypes.cast(self._shape, ctypes.POINTER(ctypes.c_int64)),
            strides=ctypes.cast(self._strides, ctypes.POINTER(ctypes.c_int64)),
            byte_offset=0,
        )
        self.managed = DLManagedTensor(dl_tensor=tensor, manager_ctx=None, deleter=_forget)
        self.capsule = _capsule(ctypes.addressof(self.managed))


@DELETER
def _forget(managed: int | None) -> None:
    """The deleter of an export: the consumer is done with the tensor at `managed`, so its export is released. A null
    pointer owns nothing, so there is nothing to release."""
    if managed is not None:
        _EXPORTS.pop(managed, None)


def _release_unheld() -> None:
    """Runs the deleter of each untaken export that nothing else holds. A consumer that refuses a capsule drops it with
    its exception pending, and a ctypes callback cannot run under a pending exception, so the export waits here, where
    none is pending. A capsule a consumer took is renamed, and that consumer runs the deleter."""
    for address, record in list(_EXPORTS.items()):
        if sys.getrefcount(record.capsule) == _UNHELD and _capsule_is_valid(id(record.capsule), _NAME):
            _managed_at(address).deleter(address)


def export(buffer: DeviceBuffer) -> CapsuleType:
    """The DLPack capsule of `buffer`. The buffer stays alive until a consumer runs the tensor's deleter, or until a
    later export releases it untaken."""
    _release_unheld()
    record = _Export(buffer)
    _EXPORTS[ctypes.addressof(record.managed)] = record
    return record.capsule


def take(capsule: CapsuleType) -> Lease:
    """The tensor of an untaken DLPack capsule, which this process now owns: the capsule is renamed, so no second
    consumer takes it."""
    if not _capsule_is_valid(id(capsule), _NAME):
        raise ValueError(f"{type(capsule).__name__} is not an untaken DLPack tensor")
    address = _capsule_pointer(id(capsule), _NAME)
    _capsule_rename(id(capsule), _TAKEN)
    return Lease(address)


def _capsule(address: int) -> CapsuleType:
    """A new capsule over `address`, with no destructor: `_release_unheld` releases its export. The reference the C call
    returns is dropped once Python holds its own."""
    pointer = _new_capsule(address, _NAME, None)
    capsule = ctypes.cast(ctypes.c_void_p(pointer), ctypes.py_object).value
    _decref(pointer)
    return capsule


def _dl_type(dtype: np.dtype) -> DLDataType:
    if dtype.kind not in _KINDS:
        raise TypeError(f"numpy dtype {dtype} has no DLPack type")
    return DLDataType(code=_KINDS[dtype.kind], bits=dtype.itemsize * 8, lanes=1)


def _managed_at(address: int) -> DLManagedTensor:
    return ctypes.cast(ctypes.c_void_p(address), ctypes.POINTER(DLManagedTensor)).contents


def _numpy_type(dtype: DLDataType) -> np.dtype:
    if dtype.code not in _CODES or dtype.lanes != 1:
        raise TypeError(f"DLPack type code {dtype.code} with {dtype.lanes} lanes has no numpy dtype")
    return np.dtype(f"{_CODES[dtype.code]}{dtype.bits // 8}")


def dense_byte_strides(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    """The byte strides of a C-order dense array of `shape`."""
    strides, stride = [], itemsize
    for size in reversed(shape):
        strides.append(stride)
        stride *= size
    return tuple(reversed(strides))


def is_dense(shape: tuple[int, ...], byte_strides: tuple[int, ...] | None, itemsize: int) -> bool:
    """Whether the strides lay the elements out in C order. The axes of size one have no stride to honor, and None,
    DLPack's dense row-major memory, is dense."""
    if byte_strides is None:
        return True
    dense = dense_byte_strides(shape, itemsize)
    return all(stride == want for size, stride, want in zip(shape, byte_strides, dense, strict=True) if size != 1)
