from collections.abc import Iterator
from functools import cached_property

import Metal

from ...facts.targets import Target
from ..enums import Vendor
from .base import Adapter, DeviceLimits, DeviceMemory
from .ioregistry import gpu_cores


class AppleAdapter(Adapter):
    """An Apple GPU, whose memory total is the working set Metal recommends, a budget within the Mac's memory."""

    @cached_property
    def row(self) -> Target | None:
        """The row of the chip's generation, which its name says."""
        generation = next(iter(self.name.partition("Apple M")[2].split()), "")
        try:
            return Target.of(f"apple_m{generation}")
        except KeyError:
            return None


def gpus() -> Iterator[AppleAdapter]:
    """The Apple GPUs Metal lists."""
    for device in Metal.MTLCopyAllDevices():
        name = device.name()
        if not name.startswith("Apple"):
            continue
        yield AppleAdapter(
            vendor=Vendor.APPLE,
            name=name,
            source="metal",
            architecture=f"apple_m{name.partition('Apple M')[2].partition(' ')[0]}",
            registry_id=device.registryID(),
            integrated=device.hasUnifiedMemory(),
            memory=DeviceMemory(
                total=device.recommendedMaxWorkingSetSize(),
                max_buffer_length=device.maxBufferLength(),
                coherent=device.hasUnifiedMemory(),
            ),
            limits=DeviceLimits(
                compute_units=gpu_cores(),
                max_threads_per_block=device.maxThreadsPerThreadgroup().width,
                shared_memory_per_block=device.maxThreadgroupMemoryLength(),
            ),
        )
