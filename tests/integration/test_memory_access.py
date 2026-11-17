"""The memory each device of `krn.devices()` reaches, probed one capability at a time: explicit access is probed on
every device, and the hardware coherence of the Apple GPU is the Metal runtime's own unified-memory report, which this
test reads straight from Metal. A capability no probe has read stays unprobed (None) and is never guessed, so the
host CPU reports no coherence. The module needs the Metal framework and skips where it is absent."""

import pytest

import krn
from krn.hw.enums import DeviceKind, Vendor

Metal = pytest.importorskip("Metal")


def test_explicit_access_is_probed_on_every_device() -> None:
    for device in krn.devices():
        assert device.adapter.access.explicit is True, str(device.target.arch)


def test_coherence_is_the_metal_unified_memory_report_on_the_apple_gpu_and_unprobed_elsewhere() -> None:
    for device in krn.devices():
        coherent = device.adapter.access.coherent
        if device.adapter.vendor is Vendor.APPLE and device.adapter.kind is DeviceKind.GPU:
            assert coherent == Metal.MTLCreateSystemDefaultDevice().hasUnifiedMemory(), str(device.target.arch)
        else:
            assert coherent is None, str(device.target.arch)
