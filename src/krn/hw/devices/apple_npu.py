import os
import platform

from ..apple.registry import registry_int, registry_text
from ..enums import DeviceKind, Vendor
from .base import Availability, DeviceLimits, DeviceMemory, Probe, ReadingAdapter

_ENGINE = ("H11ANEIn", "DeviceProperties")
"""The IORegistry service and the dictionary in it where the Neural Engine's driver lists what it is."""
_CORES = (*_ENGINE, "ANEDevicePropertyNumANECores")
_GENERATION = (*_ENGINE, "ANEDevicePropertyTypeANEArchitectureTypeStr")
_ENGINES = ("H1xANELoadBalancer", "DeviceProperties", "ANEDevicePropertyNumANEs")


class AppleNPUProbe(Probe[ReadingAdapter]):
    """The Apple Neural Engine, which every Apple silicon Mac has beside its GPU and which reads the same memory.

    It is a device of its own kind, not a target krn compiles kernels for: `krn.lang.apple.npu` runs MIL programs on
    it, and whether this process can load its framework is a fact of that module, not of the engine's presence. Its
    driver lists the generation (`h16g` on an M4) and the cores of each engine in the IORegistry, and an Ultra chip has
    two engines."""

    def available(self) -> Availability:
        if platform.machine() != "arm64":
            return Availability(available=False, reason="the Neural Engine is part of Apple silicon, and this is not")
        return Availability(available=True)

    def discover(self) -> tuple[ReadingAdapter, ...]:
        if not self.available():
            return ()
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        cores, engines = registry_int(*_CORES), registry_int(*_ENGINES)
        return (
            ReadingAdapter(
                vendor=Vendor.APPLE,
                kind=DeviceKind.NPU,
                index=0,
                name="Apple Neural Engine",
                architecture=registry_text(*_GENERATION),
                source="neural engine",
                integrated=True,
                coherence_facts=True,
                memory_facts=DeviceMemory(total=memory),
                limit_facts=DeviceLimits(compute_units=cores * (engines or 1) if cores else None),
            ),
        )
