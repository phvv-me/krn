from collections.abc import Iterator

from cuda.bindings import driver
from cuda.core import Device, system
from cuda.core.system import NvmlError

from ...facts.targets import Feature
from ..enums import Vendor
from ..peaks import bandwidth
from .base import Adapter, DeviceLimits, DeviceMemory, canonical_pci

_KILO = 1000
_TRANSFERS_PER_CLOCK = {"sm_121a": 1}


class NVAdapter(Adapter):
    """An NVIDIA GPU, or an instance of one, as CUDA lists it."""

    def clock_mhz(self) -> float | None:
        try:
            return Device(self.ordinal).to_system_device().get_clock("sm").get_current_mhz()
        except NvmlError, RuntimeError:
            return None


def gpus() -> Iterator[NVAdapter]:
    """The devices CUDA shows this process, by ordinal."""
    if driver.cuInit(0)[0] != driver.CUresult.CUDA_SUCCESS:
        return
    for ordinal in range(driver.cuDeviceGetCount()[1]):
        yield _adapter(ordinal)


def _adapter(ordinal: int) -> NVAdapter:
    device = Device(ordinal)
    facts, capability = device.properties, device.compute_capability
    architecture = f"sm_{capability.major}{capability.minor}{'a' if capability.major >= 9 else ''}"
    tables = facts.pageable_memory_access_uses_host_page_tables
    return NVAdapter(
        vendor=Vendor.NV,
        name=device.name,
        source="cuda",
        architecture=architecture,
        driver=_driver_version(),
        ordinal=ordinal,
        uuid=f"{'MIG' if ' MIG ' in device.name else 'GPU'}-{device.uuid}",
        pci_bus_id=canonical_pci(device.pci_bus_id),
        integrated=facts.integrated,
        memory=DeviceMemory(
            total=driver.cuDeviceTotalMem(device.device_id)[1],
            reads_host=facts.pageable_memory_access,
            host_page_tables=tables,
            coherent=tables and facts.direct_managed_mem_access_from_host,
        ),
        limits=DeviceLimits(
            compute_units=facts.multiprocessor_count,
            subgroup_size=facts.warp_size,
            max_threads_per_block=facts.max_threads_per_block,
            max_grid=(facts.max_grid_dim_x, facts.max_grid_dim_y, facts.max_grid_dim_z),
            shared_memory_per_block=facts.max_shared_memory_per_block,
            shared_memory_per_block_optin=facts.max_shared_memory_per_block_optin,
            max_threads_per_multiprocessor=facts.max_threads_per_multiprocessor,
            registers_per_block=facts.max_registers_per_block,
            registers_per_multiprocessor=facts.max_registers_per_multiprocessor,
            max_clock_mhz=facts.clock_rate / _KILO,
        ),
        peak_facts=bandwidth(
            facts.memory_clock_rate, facts.global_memory_bus_width, _TRANSFERS_PER_CLOCK.get(architecture, 2)
        ),
        feature_facts={
            Feature.GRID_SYNC: bool(facts.cooperative_launch),
        },
    )


def _driver_version() -> str | None:
    try:
        return ".".join(map(str, system.get_kernel_mode_driver_version()))
    except NvmlError, RuntimeError:
        return None
