from collections.abc import Iterator

from ..._internals.intel import level_zero as ze
from ...facts.targets import Intel
from ..enums import Vendor
from .base import Adapter, DeviceLimits, DeviceMemory

INTEGRATED = 1


def gpus() -> Iterator[Adapter]:
    """The Intel GPUs of the Level Zero drivers, the architecture of each from its IP version.

    A compute unit is one of its cores, since a block runs on one."""
    for gpu in ze.loader().gpus:
        properties, compute, lanes = gpu.properties, gpu.compute, min(gpu.subgroup_sizes)
        if properties.vendorId != Vendor.INTEL:
            continue
        yield Adapter(
            vendor=Vendor.INTEL,
            name=properties.name.decode(),
            source="level_zero",
            architecture=Intel.IP_VERSIONS.get(gpu.ip[:2]),
            driver=gpu.driver_version,
            ordinal=gpu.ordinal,
            pci_bus_id=gpu.pci_bus_id,
            integrated=bool(properties.flags & INTEGRATED),
            memory=DeviceMemory(total=gpu.memory_bytes, max_buffer_length=properties.maxMemAllocSize),
            limits=DeviceLimits(
                compute_units=properties.numSlices * properties.numSubslicesPerSlice,
                subgroup_size=lanes,
                subgroup_sizes=gpu.subgroup_sizes,
                max_threads_per_block=compute.maxTotalGroupSize,
                max_grid=(compute.maxGroupCountX, compute.maxGroupCountY, compute.maxGroupCountZ),
                shared_memory_per_block=compute.maxSharedLocalMemory,
                max_threads_per_multiprocessor=lanes * properties.numEUsPerSubslice * properties.numThreadsPerEU,
                max_clock_mhz=properties.coreClockRate,
            ),
        )
