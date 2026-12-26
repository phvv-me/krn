from collections.abc import Callable

try:
    import openvino
except ImportError:
    openvino = None

from ..._internals.intel import level_zero as ze
from ...errors import HardwareError
from ...facts.targets import Intel
from ..enums import DeviceKind, Vendor
from .base import (
    Availability,
    DeviceLimits,
    DeviceMemory,
    PCILink,
    Probe,
    ReadingAdapter,
    availability,
    brand_vendor,
)

INTEGRATED = 1


class IntelAdapter(ReadingAdapter):
    """An Intel GPU as Level Zero reports it, or an Intel CPU, GPU or NPU as OpenVINO does."""


class IntelProbe(Probe[IntelAdapter]):
    """Intel's GPUs through Level Zero, the driver krn launches on, and the devices OpenVINO lists beside them."""

    def available(self) -> Availability:
        return availability("Intel", self.discover)

    def discover(self) -> tuple[IntelAdapter, ...]:
        return self._level_zero() + self._openvino()

    @staticmethod
    def _level_zero() -> tuple[IntelAdapter, ...]:
        """Each GPU of the Level Zero drivers, with the facts krn compiles and launches by: its architecture from its
        IP version, its PCI identity, and the sizes of its groups, sub-groups and shared local memory. A machine without
        an Intel GPU or without the loader lists none."""
        try:
            gpus = ze.loader().gpus
        except HardwareError:
            return ()
        return tuple(_adapter(gpu) for gpu in gpus if gpu.properties.vendorId == 0x8086)

    @staticmethod
    def _openvino() -> tuple[IntelAdapter, ...]:
        if openvino is None:
            return ()
        try:
            core = openvino.Core()
            names = core.available_devices
        except RuntimeError:
            return ()
        devices = []
        for name in names:
            if not name.startswith(("CPU", "GPU", "NPU")):
                continue
            kind = {"CPU": DeviceKind.CPU, "GPU": DeviceKind.GPU, "NPU": DeviceKind.NPU}[name.partition(".")[0]]
            suffix = name.partition(".")[2].partition(".")[0]
            pci = _property(lambda key=name: core.get_property(key, "DEVICE_PCI_INFO"))
            device_type = _property(lambda key=name: core.get_property(key, "DEVICE_TYPE"))
            total = (
                _property(lambda key=name: core.get_property(key, "GPU_DEVICE_TOTAL_MEM_SIZE"))
                if kind == DeviceKind.GPU
                else _property(lambda key=name: core.get_property(key, "NPU_DEVICE_TOTAL_MEM_SIZE"))
                if kind == DeviceKind.NPU
                else None
            )
            capabilities = _property(lambda key=name: core.get_property(key, "OPTIMIZATION_CAPABILITIES")) or []
            full_name = _property(lambda key=name: core.get_property(key, "FULL_DEVICE_NAME")) or name
            vendor = Vendor.INTEL if kind == DeviceKind.NPU else brand_vendor(full_name)
            if kind == DeviceKind.GPU and vendor != Vendor.INTEL:
                continue
            devices.append(
                IntelAdapter(
                    vendor=vendor,
                    kind=kind,
                    index=int(suffix) if suffix.isdigit() else 0,
                    name=full_name,
                    source="openvino",
                    architecture=_property(lambda key=name: core.get_property(key, "DEVICE_ARCHITECTURE")),
                    pci_bus_id=f"{pci.domain:04x}:{pci.bus:02x}:{pci.device:02x}.{pci.function}"
                    if pci is not None
                    else None,
                    integrated=device_type.name == "INTEGRATED" if device_type is not None else None,
                    memory_facts=DeviceMemory(total=total),
                    capabilities=frozenset(value.lower().replace("_", "-") for value in capabilities),
                )
            )
        return tuple(devices)


def _adapter(gpu: ze.GPU) -> IntelAdapter:
    """One Level Zero GPU as an adapter. A compute unit is one of its cores, since a block runs on one."""
    properties, compute, lanes = gpu.properties, gpu.compute, min(gpu.subgroup_sizes)
    return IntelAdapter(
        vendor=Vendor.INTEL,
        index=gpu.ordinal,
        ordinal=gpu.ordinal,
        name=properties.name.decode(),
        source="level_zero",
        architecture=Intel.IP_VERSIONS.get(gpu.ip[:2]),
        pci_bus_id=gpu.pci_bus_id,
        product_id=properties.deviceId,
        integrated=bool(properties.flags & INTEGRATED),
        driver=gpu.driver_version,
        memory_facts=DeviceMemory(total=gpu.memory_bytes, max_buffer_length=properties.maxMemAllocSize),
        limit_facts=DeviceLimits(
            compute_units=properties.numSlices * properties.numSubslicesPerSlice,
            max_threads_per_multiprocessor=lanes * properties.numEUsPerSubslice * properties.numThreadsPerEU,
            subgroup_size=lanes,
            subgroup_sizes=gpu.subgroup_sizes,
            max_threads_per_block=compute.maxTotalGroupSize,
            max_grid=(compute.maxGroupCountX, compute.maxGroupCountY, compute.maxGroupCountZ),
            shared_memory_per_block=compute.maxSharedLocalMemory,
            l2_bytes=gpu.cache_bytes,
            max_clock_mhz=properties.coreClockRate,
        ),
        pci=PCILink(generation=gpu.pci.maxSpeed.genVersion, width=gpu.pci.maxSpeed.width),
    )


def _property[T](read: Callable[[], T]) -> T | None:
    try:
        return read()
    except RuntimeError:
        return None
