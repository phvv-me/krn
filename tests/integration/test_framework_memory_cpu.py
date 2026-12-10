import gc

import numpy as np
import pytest

import krn

torch = pytest.importorskip("torch")

from krn import Items, Vector, items, kernel  # noqa: E402
from krn import types as T  # noqa: E402
from krn._devices.allocation import Provider  # noqa: E402
from krn.errors import TargetError  # noqa: E402
from krn.facts.targets import CPU  # noqa: E402
from krn.runtime.host import Device  # noqa: E402


@kernel
def scale(x: Vector[T.f32]) -> None:
    for i in items(x):
        x[i] = x[i] * 2.0


@kernel
def copy_into(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x):
        out[i] = x[i]


def cpu_devices() -> list[Device]:
    devices = [device for device in krn.devices() if isinstance(device.target, CPU)]
    if not devices:
        pytest.skip("this host lists no CPU device")
    return devices


def test_a_host_array_imports_with_no_copy_onto_the_cpu_device_and_outlives_its_producer() -> None:
    for device in cpu_devices():
        producer = torch.arange(8, dtype=torch.float32)
        imported = device._import_dlpack(producer, T.f32)
        assert imported.permission.borrowed and not imported.permission.write
        assert imported.allocation.provider is Provider.IMPORTED, device.target.arch
        producer[0] = 99.0
        assert imported.numpy()[0] == 99.0, device.target.arch
        del producer
        gc.collect()
        assert imported.numpy()[1] == 1.0, (device.target.arch, "the import keeps the memory alive")


def test_a_read_only_cpu_import_refuses_a_kernel_store_by_name_and_is_read_exactly() -> None:
    for device in cpu_devices():
        with device:
            producer = torch.arange(8, dtype=torch.float32) * 0.5
            imported = device._import_dlpack(producer, T.f32)
            out = krn.tensor(np.zeros(8, np.float32), device=device)
            copy_into(imported, out, launch=Items(8))
            np.testing.assert_array_equal(out.numpy(), producer.numpy())
            with pytest.raises(TargetError, match="does not permit writes") as refused:
                scale(imported, launch=Items(8))
            assert "write=True" in str(refused.value), (device.target.arch, str(refused.value))
            np.testing.assert_array_equal(producer.numpy(), np.arange(8, dtype=np.float32) * 0.5)


def test_a_write_cpu_import_stores_into_the_producer() -> None:
    for device in cpu_devices():
        with device:
            producer = torch.arange(8, dtype=torch.float32)
            imported = device._import_dlpack(producer, T.f32, write=True)
            assert imported.permission.write and imported.permission.borrowed
            scale(imported, launch=Items(8))
            device.sync()
            np.testing.assert_array_equal(producer.numpy(), 2.0 * np.arange(8, dtype=np.float32))


def test_a_strided_cpu_import_is_refused_unless_a_read_only_snapshot_is_granted() -> None:
    for device in cpu_devices():
        with device:
            full = torch.arange(16, dtype=torch.float32)
            producer = full[::2]
            with pytest.raises(TargetError, match="strided") as refused:
                device._import_dlpack(producer, T.f32)
            assert "copy=True" in str(refused.value), (device.target.arch, str(refused.value))
            snapshot = device._import_dlpack(producer, T.f32, copy=True)
            assert not snapshot.permission.borrowed and not snapshot.permission.write and snapshot.permission.copy
            assert snapshot.allocation.provider is Provider.HOST, device.target.arch
            expected = producer.numpy().copy()
            producer[:] = 0.0
            out = krn.tensor(np.zeros(8, np.float32), device=device)
            copy_into(snapshot, out, launch=Items(8))
            np.testing.assert_array_equal(out.numpy(), expected, err_msg=device.target.arch)


def test_a_snapshot_never_takes_a_write_on_the_cpu_device() -> None:
    for device in cpu_devices():
        producer = torch.arange(16, dtype=torch.float32)[::2]
        with pytest.raises(TargetError, match="strided") as refused:
            device._import_dlpack(producer, T.f32, write=True, copy=True)
        assert "write the copy" in str(refused.value), (device.target.arch, str(refused.value))
