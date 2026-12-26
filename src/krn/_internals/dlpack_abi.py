import ctypes
from math import prod
from types import CapsuleType

import numpy as np

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None


class DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


DELETER = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class DLManagedTensor(ctypes.Structure):
    _fields_ = [("dl_tensor", DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", DELETER)]


class DLPackVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32)]


class DLManagedTensorVersioned(ctypes.Structure):
    _fields_ = [
        ("version", DLPackVersion),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", DELETER),
        ("flags", ctypes.c_uint64),
        ("dl_tensor", DLTensor),
    ]


UNTAKEN, TAKEN = b"dltensor", b"used_dltensor"
_TAKEN = {UNTAKEN: TAKEN, b"dltensor_versioned": b"used_dltensor_versioned"}
_READ_ONLY = 1

KINDS = {"i": 0, "u": 1, "f": 2, "c": 5, "b": 6}
_NUMPY_KINDS = {code: kind for kind, code in KINDS.items()}
_MINIFLOATS = {
    (4, 16): "bfloat16",
    (10, 8): "float8_e4m3fn",
    (11, 8): "float8_e4m3fnuz",
    (12, 8): "float8_e5m2",
    (13, 8): "float8_e5m2fnuz",
    (14, 8): "float8_e8m0fnu",
}

_api = ctypes.pythonapi
capsule_is_valid = _api["PyCapsule_IsValid"]
capsule_is_valid.restype, capsule_is_valid.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p]
_capsule_pointer = _api["PyCapsule_GetPointer"]
_capsule_pointer.restype, _capsule_pointer.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p]
_capsule_rename = _api["PyCapsule_SetName"]
_capsule_rename.restype, _capsule_rename.argtypes = ctypes.c_int, [ctypes.c_void_p, ctypes.c_char_p]


class HostBytes[Owner]:
    """Host memory exported through the buffer protocol. A NumPy array built over it keeps it alive, and through it the
    owner of the bytes, for as long as the array lives."""

    def __init__(self, owner: Owner, address: int, nbytes: int, *, writable: bool) -> None:
        self.owner, self._address, self._nbytes, self._writable = owner, address, nbytes, writable

    def __buffer__(self, flags: int) -> memoryview:
        view = memoryview((ctypes.c_uint8 * self._nbytes).from_address(self._address))
        return view if self._writable else view.toreadonly()


class Lease:
    """A DLPack tensor this process took from its producer. The memory stays valid while the lease lives, and collecting
    the lease runs the producer's deleter, which releases the export."""

    def __init__(self, capsule: CapsuleType) -> None:
        """Take an untaken capsule, which renames it, so no second consumer does."""
        name = next((name for name in _TAKEN if capsule_is_valid(id(capsule), name)), None)
        if name is None:
            raise TypeError(f"{type(capsule).__name__} is not an untaken DLPack tensor")
        self._address = _capsule_pointer(id(capsule), name)
        _capsule_rename(id(capsule), _TAKEN[name])
        self._record = (DLManagedTensor if name == UNTAKEN else DLManagedTensorVersioned).from_address(self._address)
        self._tensor: DLTensor = self._record.dl_tensor

    def __del__(self) -> None:
        if deleter := self._record.deleter:
            deleter(self._address)

    @property
    def address(self) -> int:
        """The address of the first element: the data pointer moved by the tensor's byte offset."""
        return (self._tensor.data or 0) + self._tensor.byte_offset

    @property
    def byte_strides(self) -> tuple[int, ...] | None:
        """The strides in bytes, or None for dense row-major memory, which DLPack says with a null strides pointer."""
        strides, itemsize = self._tensor.strides, self.dtype.itemsize
        return tuple(strides[axis] * itemsize for axis in range(self._tensor.ndim)) if strides else None

    @property
    def dtype(self) -> np.dtype:
        held = self._tensor.dtype
        if held.lanes == 1:
            if (kind := _NUMPY_KINDS.get(held.code)) is not None:
                return np.dtype(f"{kind}{held.bits // 8}")
            if ml_dtypes is not None and (name := _MINIFLOATS.get((held.code, held.bits))) is not None:
                return np.dtype(getattr(ml_dtypes, name))
        raise TypeError(f"DLPack type code {held.code} of {held.bits} bits and {held.lanes} lanes has no NumPy dtype")

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._tensor.shape[axis] for axis in range(self._tensor.ndim))

    def array(self) -> np.ndarray:
        """The elements of host memory in place, read-only where the export is. The array keeps the lease alive."""
        shape, strides, reach = self.shape, self.byte_strides, self.dtype.itemsize
        if strides is None or 0 in shape:
            reach *= prod(shape)
        else:
            reach += sum((n - 1) * step for n, step in zip(shape, strides, strict=True))
        read_only = isinstance(self._record, DLManagedTensorVersioned) and self._record.flags & _READ_ONLY
        memory = HostBytes(self, self.address, reach, writable=not read_only)
        return np.ndarray(shape, self.dtype, memory, strides=strides)
