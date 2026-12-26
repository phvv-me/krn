import atexit
import ctypes
import sys
from types import CapsuleType
from typing import TYPE_CHECKING

import numpy as np

from ..dlpack_abi import (
    DELETER,
    KINDS,
    TAKEN,
    UNTAKEN,
    DLDataType,
    DLDevice,
    DLManagedTensor,
    DLTensor,
    capsule_is_valid,
)

if TYPE_CHECKING:
    from .runtime import CUDATensor

_UNHELD = 2

_api = ctypes.pythonapi
_new_capsule = _api["PyCapsule_New"]
_new_capsule.restype, _new_capsule.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
_incref = _api["Py_IncRef"]
_incref.restype, _incref.argtypes = None, [ctypes.py_object]
_decref = _api["Py_DecRef"]
_decref.restype, _decref.argtypes = None, [ctypes.c_void_p]

KDL_CUDA = 2
_EXPORTS: dict[int, _Export] = {}


class _Export:
    """The tensor exported, the DLPack records describing it, and the capsule offering them. The export is alive until
    its deleter runs, or until `_release_unheld` finds the capsule untaken and unheld."""

    def __init__(self, tensor: CUDATensor, device: int, dtype: np.dtype) -> None:
        self._held = tensor
        rank = len(tensor.shape)
        self._shape = (ctypes.c_int64 * rank)(*tensor.shape)
        self._strides = (ctypes.c_int64 * rank)(*tensor.view.element_strides)
        record = DLTensor(
            data=tensor.pointer + tensor.view.byte_offset,
            device=DLDevice(KDL_CUDA, device),
            ndim=rank,
            dtype=_dl_type(dtype),
            shape=ctypes.cast(self._shape, ctypes.POINTER(ctypes.c_int64)),
            strides=ctypes.cast(self._strides, ctypes.POINTER(ctypes.c_int64)),
            byte_offset=0,
        )
        self.managed = DLManagedTensor(dl_tensor=record, manager_ctx=None, deleter=_forget)
        self.capsule = _capsule(ctypes.addressof(self.managed))


@atexit.register
def _detach_consumers() -> None:
    """Keep outstanding exports valid after Python can no longer run a ctypes callback."""
    for record in tuple(_EXPORTS.values()):
        if capsule_is_valid(id(record.capsule), TAKEN):
            record.managed.deleter = DELETER()
            _incref(record)


@DELETER
def _forget(managed: int | None) -> None:
    """The deleter of an export: the consumer is done with the tensor at `managed`, so its export is released. A null
    pointer owns nothing, so there is nothing to release."""
    if managed is not None:
        _EXPORTS.pop(managed, None)


def _release_unheld() -> None:
    """Runs the deleter of each untaken export that nothing else holds."""
    for address, record in list(_EXPORTS.items()):
        if sys.getrefcount(record.capsule) == _UNHELD and capsule_is_valid(id(record.capsule), UNTAKEN):
            _forget(address)


def export(tensor: CUDATensor, device: int, dtype: np.dtype) -> CapsuleType:
    """The DLPack capsule of `tensor`, which holds `dtype` on the CUDA device of ordinal `device`.

    The tensor stays alive until a consumer runs its deleter, or until a later export releases it untaken."""
    _release_unheld()
    record = _Export(tensor, device, dtype)
    _EXPORTS[ctypes.addressof(record.managed)] = record
    return record.capsule


def _capsule(address: int) -> CapsuleType:
    """A new capsule over `address`, with no destructor: `_release_unheld` releases its export. The reference the C call
    returns is dropped once Python holds its own."""
    pointer = _new_capsule(address, UNTAKEN, None)
    capsule = ctypes.cast(ctypes.c_void_p(pointer), ctypes.py_object).value
    _decref(pointer)
    return capsule


def _dl_type(dtype: np.dtype) -> DLDataType:
    if dtype.kind not in KINDS:
        raise TypeError(f"numpy dtype {dtype} has no DLPack type")
    return DLDataType(code=KINDS[dtype.kind], bits=dtype.itemsize * 8, lanes=1)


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
