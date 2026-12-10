import mmap

import numpy as np
import pytest

import krn
from krn import Feature, Vector, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.hw import DeviceKind, MemoryModel


@kernel
def incremented(x: Vector[T.f32]) -> None:
    for i in items(x):
        x[i] = x[i] + 1.0


@kernel
def ones(out: Vector[T.f64]) -> None:
    for i in items(out):
        out[i] = 1.0


def test_the_memory_model_is_host_exactly_for_the_cpu_and_decides_whether_a_device_reads_host_memory() -> None:
    for device in krn.devices():
        found = device.capabilities
        assert found.shares_host is found.model.shares_host is device.shares_host, found.table()
        assert (found.model is MemoryModel.HOST) is (found.kind is DeviceKind.CPU), found.table()


def test_a_kernel_writes_the_callers_array_itself_exactly_where_the_table_says_the_device_reads_host_memory() -> None:
    for device in krn.devices():
        host = np.frombuffer(mmap.mmap(-1, mmap.PAGESIZE), np.float32)
        try:
            view = krn.tensor(host, device=device, copy=False)
        except TargetError:
            assert device.capabilities.shares_host is False, device.capabilities.table()
            continue
        incremented(view)
        device.sync()
        assert device.capabilities.shares_host is True, device.capabilities.table()
        np.testing.assert_array_equal(host, np.ones(host.size, np.float32), err_msg=device.capabilities.name)


def test_the_compiler_admits_a_float64_kernel_exactly_where_the_table_lists_float64() -> None:
    for device in krn.devices():
        out = krn.tensor(np.zeros(2), device=device)
        if Feature.FLOAT64 not in device.capabilities.features:
            with pytest.raises(TargetError):
                ones(out)
            continue
        ones(out)
        np.testing.assert_array_equal(out.numpy(), np.ones(2), err_msg=device.capabilities.name)
