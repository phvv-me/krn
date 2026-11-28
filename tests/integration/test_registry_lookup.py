"""Every Apple device the session found opens through its own registry id, and an id the system does not list is refused
by name rather than replaced with the system default device."""

from dataclasses import replace

import pytest

from krn._devices import DeviceLookupError
from krn.hw.enums import DeviceKind, Vendor
from krn.runtime.api import device_session

Metal = pytest.importorskip("Metal")  # an Apple-only case: a host without the Metal framework skips it with the reason
AppleGPUDevice = pytest.importorskip("krn.runtime.metal_backend").AppleGPUDevice


def _apple_gpus() -> list:
    adapters = (e for e in device_session().devices)
    return [e for e in adapters if e.adapter.vendor is Vendor.APPLE and e.adapter.kind is DeviceKind.GPU]


@pytest.mark.hardware
def test_an_apple_registry_id_the_system_lacks_is_refused_by_name() -> None:
    entry = _apple_gpus()[0]
    listed = {device.registryID() for device in Metal.MTLCopyAllDevices()}
    missing = max(listed) + 1
    adapter = replace(entry.adapter, registry_id=missing)
    with pytest.raises(DeviceLookupError, match=f"registry id {missing} is not among the system's Metal devices"):
        AppleGPUDevice(adapter, entry.alias, entry.generation)


@pytest.mark.hardware
def test_each_listed_apple_gpu_opens_on_the_metal_device_of_its_registry_id() -> None:
    for entry in _apple_gpus():
        opened = AppleGPUDevice(entry.adapter, entry.alias, entry.generation)
        assert opened.adapter.registry_id == opened._mtl.registryID()
