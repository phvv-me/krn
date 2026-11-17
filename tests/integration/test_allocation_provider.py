"""The allocator provider of each tensor: every allocation records who allocated its bytes and which pool may take them
back, an import records its exporter, and a DLPack export from a pool krn cannot free into is refused by name.
An imported array's deleter runs exactly once, after the last launch that reads it completes, on every zero-copy device.
"""

import ctypes
import gc
import mmap
from types import CapsuleType

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T
from krn._devices.allocation import Provider
from krn.errors import OwnershipError, TargetError
from krn.facts.targets import CPU, Apple
from tests.helpers.dlpack import import_dlpack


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


ctypes.pythonapi.PyCapsule_New.restype = ctypes.py_object
ctypes.pythonapi.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

N = 4 * mmap.PAGESIZE // 4


@kernel
def scale(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        y[i] = x[i] * 2.0


class Exporter:
    """A host float32 array exported through DLPack with a deleter that counts its calls. The memory is page aligned, so
    the Apple GPU can share it without a copy."""

    def __init__(self, device_type: int = 1) -> None:
        self._map = mmap.mmap(-1, N * 4)
        self.values = np.frombuffer(self._map, dtype=np.float32)
        self.values[:] = np.arange(N, dtype=np.float32)
        self.device_type = device_type
        self.exports = 0
        self.deleted = 0
        self._shape = (ctypes.c_int64 * 1)(N)
        self._strides = (ctypes.c_int64 * 1)(1)
        self._managed = DLManagedTensor()
        self._deleter = DELETER(self._delete)

    def _delete(self, _managed: int) -> None:
        self.deleted += 1

    def __dlpack_device__(self) -> tuple[int, int]:
        return self.device_type, 0

    def __dlpack__(
        self,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> CapsuleType:
        self.exports += 1
        self._managed.dl_tensor = DLTensor(
            data=self.values.ctypes.data,
            device=DLDevice(1, 0),
            ndim=1,
            dtype=DLDataType(2, 32, 1),
            shape=self._shape,
            strides=self._strides,
            byte_offset=0,
        )
        self._managed.manager_ctx = None
        self._managed.deleter = self._deleter
        return ctypes.pythonapi.PyCapsule_New(ctypes.addressof(self._managed), b"dltensor", None)


def test_each_owned_allocation_records_its_provider_and_its_pool_on_every_device() -> None:
    for device in krn.devices():
        record = krn.empty(16, dtype=T.f32, device=device).allocation
        expected = Provider.HOST if isinstance(device.target, CPU) else Provider.POOL
        assert record.provider is expected, (device, record)
        assert record.pool == device.token, (device, record)
        record.require_pool(device.token, instead="free into the pool that allocated it")
        with pytest.raises(OwnershipError, match="allocated from pool"):
            record.require_pool("some-other-pool", instead="free into the pool that allocated it")


def test_a_pinned_or_managed_export_is_refused_by_name_as_a_pool_krn_cannot_free_into() -> None:
    for device_type in (3, 13):
        exporter = Exporter(device_type=device_type)
        with pytest.raises(OwnershipError, match="cannot free into"):
            import_dlpack(exporter, T.f32)
        assert exporter.exports == 0, device_type


def test_an_imported_array_records_its_exporter_and_refuses_a_free_into_a_foreign_pool() -> None:
    exporter = Exporter()
    for device in krn.devices():
        if isinstance(device.target, (Apple, CPU)):
            tensor = device._import_dlpack(exporter, T.f32)
            record = tensor.allocation
            assert record.provider is Provider.IMPORTED, (device, record)
            assert record.producer == "Exporter", (device, record)
            with pytest.raises(OwnershipError, match="cannot free the memory Exporter exported"):
                record.require_pool(device.token, instead="copy the array with krn.tensor(x)")
            del tensor
            gc.collect()
            device.sync()
            gc.collect()


def test_the_deleter_runs_exactly_once_after_the_last_launch_that_reads_an_import_on_every_zero_copy_device() -> None:
    for device in krn.devices():
        if not isinstance(device.target, (Apple, CPU)):
            continue
        exporter = Exporter()
        x = device._import_dlpack(exporter, T.f32)
        y = krn.empty(N, dtype=T.f32, device=device)
        scale(x, y, launch=Items(N))
        assert exporter.deleted == 0, device
        del x
        gc.collect()
        if isinstance(device.target, Apple):
            assert exporter.deleted == 0, "the pending GPU launch still holds the import"
        device.sync()
        gc.collect()
        assert exporter.deleted == 1, device
        np.testing.assert_array_equal(y.numpy(), exporter.values * 2.0)
        del y, exporter
        gc.collect()


def test_a_refused_import_on_a_device_with_no_zero_copy_route_exports_nothing() -> None:
    exporter = Exporter()
    for device in krn.devices():
        if isinstance(device.target, (Apple, CPU)):
            continue
        with pytest.raises(TargetError):
            device._import_dlpack(exporter, T.f32)
        assert exporter.exports == 0, device
        assert exporter.deleted == 0, device
