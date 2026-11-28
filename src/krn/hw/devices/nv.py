"""CUDA properties and NVML readings joined by PCI identity."""

import threading
from collections.abc import Callable
from dataclasses import replace
from functools import cached_property, partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cuda.core import Device as CoreDevice
    from cuda.core.system import Device as ManagementDevice

try:
    from cuda import core
    from cuda.core import system
except ImportError:
    core = None
    system = None

try:
    from cuda.bindings import driver
except ImportError:
    driver = None

try:
    from cuda.bindings import nvml
    from cuda.bindings.nvml import NvmlError
except ImportError:
    nvml = None
    NvmlError = RuntimeError

from ...errors import ProbeError
from ..enums import Vendor
from ..libraries import Libraries
from ..peaks import PeakRates, bandwidth, positive
from .base import (
    Availability,
    DeviceLimits,
    DeviceMemory,
    NVLink,
    PCILink,
    Probe,
    Process,
    ReadingAdapter,
    Sensors,
    availability,
    canonical_pci,
)


def _optional[T](read: Callable[[], T]) -> T | None:
    try:
        return read()
    except RuntimeError, ValueError, AttributeError, NvmlError:
        return None


def _power(index: int, limit: bool) -> float | None:
    if nvml is None:
        return None
    handle = nvml.device_get_handle_by_index_v2(index)
    value = nvml.device_get_power_management_limit(handle) if limit else nvml.device_get_power_usage(handle)
    return value / 1000


def _cuda_count() -> int:
    """Devices the CUDA runtime exposes after CUDA_VISIBLE_DEVICES; NVML lists every physical device.

    CUDA_ERROR_NO_DEVICE is the driver's own answer for zero devices. Any other failure is a probe error, because a
    count of zero would report every NVML device as hidden from this process.
    """
    if driver is None:
        raise ProbeError("cuda.bindings driver is unavailable", "Install the NVIDIA extra of krn")
    initialized = driver.cuInit(0)[0]
    if initialized == driver.CUresult.CUDA_ERROR_NO_DEVICE:
        return 0
    if initialized != driver.CUresult.CUDA_SUCCESS:
        raise ProbeError(
            f"CUDA driver initialization failed with status {int(initialized)}",
            "Check that the NVIDIA driver and the CUDA libraries are installed for the same version",
        )
    status, count = driver.cuDeviceGetCount()
    if status != driver.CUresult.CUDA_SUCCESS:
        raise ProbeError(
            f"cuDeviceGetCount failed with status {int(status)}",
            "Check that the NVIDIA driver matches the CUDA libraries",
        )
    return count


def _visible(device_type: type[CoreDevice], count: int) -> dict[str, tuple[int, CoreDevice]]:
    """CUDA devices by PCI bus id with their ordinal; an ordinal the runtime cannot open counts as hidden."""
    devices = {}
    for ordinal in range(count):
        try:
            device = device_type(ordinal)
        except RuntimeError, ValueError:
            continue
        devices[canonical_pci(device.pci_bus_id)] = (ordinal, device)
    return devices


def _sensor[T](causes: dict[str, str], name: str, read: Callable[[], T]) -> T | None:
    """The sensor's value, or None with the management library's refusal recorded under `name` in `causes`."""
    try:
        return read()
    except (RuntimeError, ValueError, AttributeError, NvmlError) as error:
        causes[name] = f"the management library gave no value: {str(error) or type(error).__name__}"
        return None


def _fan_rpm(index: int) -> int:
    """The first fan's speed in RPM, which cuda.core.system does not expose and NVML does."""
    if nvml is None:
        raise RuntimeError("the NVML bindings are not installed")
    return nvml.device_get_fan_speed_rpm(nvml.device_get_handle_by_index_v2(index), 0)


_SLOWDOWN: dict[int, int] = {}
_SLOWDOWN_LOCK = threading.Lock()  # guards _SLOWDOWN, which free-threaded Python may write from several threads


def _slowdown(device: ManagementDevice) -> int:
    """The slowdown temperature of `device`, a fixed property of the card, so it is read once per index. NVML no longer
    recommends this read on Ada and later and warns on each call, so a reading that repeats it would warn once per
    sample. A read that raises is not stored, so the next reading asks again."""
    with _SLOWDOWN_LOCK:
        if device.index not in _SLOWDOWN:
            _SLOWDOWN[device.index] = device.temperature.get_threshold("slowdown")
        return _SLOWDOWN[device.index]


def _reading(device: ManagementDevice) -> Sensors:
    causes: dict[str, str] = {}
    clock = _sensor(causes, "clock_mhz", lambda: device.get_clock("sm"))
    reasons = _sensor(causes, "throttle_reasons", lambda: device.current_clock_event_reasons)
    fans = _sensor(causes, "fan_percent", lambda: device.num_fans)
    reading = Sensors(
        temperature_c=_sensor(causes, "temperature_c", lambda: device.temperature.get_sensor()),
        slowdown_temperature_c=_sensor(causes, "slowdown_temperature_c", lambda: _slowdown(device)),
        fan_percent=_sensor(causes, "fan_percent", lambda: device.get_fan(0).speed) if fans else None,
        fan_rpm=_sensor(causes, "fan_rpm", lambda: _fan_rpm(device.index)) if fans else None,
        clock_mhz=_sensor(causes, "clock_mhz", clock.get_current_mhz) if clock is not None else None,
        max_clock_mhz=_sensor(causes, "max_clock_mhz", clock.get_max_mhz) if clock is not None else None,
        utilization_percent=_sensor(causes, "utilization_percent", lambda: device.utilization.gpu),
        memory_used_bytes=_sensor(causes, "memory_used_bytes", lambda: device.memory_info.used),
        memory_total_bytes=_sensor(causes, "memory_total_bytes", lambda: device.memory_info.total),
        memory_free_bytes=_sensor(causes, "memory_free_bytes", lambda: getattr(device.memory_info, "free", None)),
        memory_utilization_percent=_sensor(
            causes, "memory_utilization_percent", lambda: getattr(device.utilization, "memory", None)
        ),
        throttle_reasons=tuple(reason.name for reason in reasons if reason.name != "GPU_IDLE")
        if reasons is not None
        else None,
        performance_state=_sensor(causes, "performance_state", lambda: device.performance_state),
        power_w=_sensor(causes, "power_w", lambda: _power(device.index, False)),
        power_limit_w=_sensor(causes, "power_limit_w", lambda: _power(device.index, True)),
        unavailable=causes,
    ).attributed("cuda.core.system")
    return replace(
        reading,
        sources={
            name: "cuda.bindings.nvml" if name in {"power_w", "power_limit_w", "fan_rpm"} else source
            for name, source in reading.sources.items()
        },
    )


def _processes(device: ManagementDevice) -> tuple[Process, ...] | None:
    return _optional(
        lambda: tuple(
            Process(pid=process.pid, memory_bytes=process.used_gpu_memory)
            for process in device.compute_running_processes
        )
    )


def _nvlinks(device: ManagementDevice) -> tuple[NVLink, ...] | None:
    return _optional(
        lambda: tuple(
            NVLink(index=index, active=link.state, version=link.version)
            for index, link in enumerate(device.get_nvlinks())
        )
    )


def _device(index: int, management: ManagementDevice, cuda: tuple[int, CoreDevice] | None) -> NVAdapter:
    """A physical device; CUDA facts exist only while the CUDA runtime exposes the device to this process."""
    ordinal, compute = (None, None) if cuda is None else cuda
    coherent = None
    architecture, limits, peak, integrated = None, DeviceLimits(), PeakRates(), None
    managed, concurrent_managed, system_access, host_atomics = None, None, None, None
    if compute is not None:
        props = compute.properties
        integrated = props.integrated
        # CUDA attributes behind the access probes; a runtime that lacks one leaves it unprobed.
        managed = getattr(props, "managed_memory", None)
        concurrent_managed = getattr(props, "concurrent_managed_access", None)
        system_access = getattr(props, "pageable_memory_access", None)
        host_atomics = getattr(props, "host_native_atomic_supported", None)
        major, minor = compute.compute_capability
        capability = major * 10 + minor
        architecture = f"sm_{capability}{'a' if capability >= 90 else ''}"
        limits = DeviceLimits(
            compute_units=props.multiprocessor_count,
            subgroup_size=props.warp_size,
            max_threads_per_block=props.max_threads_per_block,
            max_grid=(props.max_grid_dim_x, props.max_grid_dim_y, props.max_grid_dim_z),
            shared_memory_per_block=props.max_shared_memory_per_block,
            registers_per_block=props.max_registers_per_block,
            max_clock_mhz=props.clock_rate / 1000,
        )
        peak = bandwidth(
            positive(lambda props=props: getattr(props, "memory_clock_rate", None)),
            positive(lambda props=props: getattr(props, "global_memory_bus_width", None)),
        )
        # ATS plus direct host access is the probed mark of a coherent CUDA system, Grace Hopper among them; the product
        # name is never read, and a runtime that reports neither attribute leaves coherence unknown, not discrete.
        # https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#um-system-allocator
        host_tables = getattr(props, "pageable_memory_access_uses_host_page_tables", None)
        direct_access = getattr(props, "direct_managed_mem_access_from_host", None)
        if host_tables is not None and direct_access is not None:
            if host_tables and direct_access:
                coherent = True
            elif not integrated:
                coherent = False
    return NVAdapter(
        vendor=Vendor.NV,
        index=index,
        name=management.name,
        uuid=management.uuid,
        pci_bus_id=management.pci_bus_id,
        visible=compute is not None,
        ordinal=ordinal,
        architecture=architecture,
        source="cuda",
        limit_facts=limits,
        peak_facts=peak,
        coherence_facts=coherent,
        integrated=None if integrated is None else bool(integrated),
        memory_facts=DeviceMemory(
            # a card with no memory of its own, as the GB10, reports none: its budget is the host's
            total=_optional(lambda device=management: device.memory_info.total),
            managed=managed,
            concurrent_managed=concurrent_managed,
            system_access=system_access,
            host_atomics=host_atomics,
        ),
        pci=PCILink(
            generation=management.pci_info.max_link_generation,
            width=management.pci_info.max_link_width,
            numa_node=_optional(lambda device=management: device.numa_node_id),
            cpu_affinity=_optional(lambda device=management: tuple(device.get_cpu_affinity())),
        ),
        telemetry_reader=partial(_reading, management),
        process_reader=partial(_processes, management),
        nvlink_reader=partial(_nvlinks, management),
    )


class NVAdapter(ReadingAdapter):
    """One physical NVIDIA device, independent of CUDA visibility order."""

    @cached_property
    def coherent(self) -> bool | None:
        """The probed ATS pair alone decides; the base rule would read a GH200 whose pair is unreported as discrete."""
        return self.coherence_facts


class NVProbe(Probe[NVAdapter]):
    def available(self) -> Availability:
        if core is None or system is None:
            return Availability(available=False, reason="cuda.core: import unavailable")
        if not Libraries.available("nvml"):
            return availability("nvml", lambda: Libraries.load("nvml"))
        return availability("cuda.core.system", system.get_num_devices)

    def discover(self) -> tuple[NVAdapter, ...]:
        if core is None or system is None:
            return ()
        try:
            count = system.get_num_devices()
        except NvmlError as error:
            raise ProbeError("NVIDIA management driver unavailable", "Check the NVIDIA driver installation") from error
        # CUDA ordinals follow CUDA_VISIBLE_DEVICES, so NVML indices never address CUDA devices directly.
        visible = _visible(core.Device, _cuda_count())
        managed = [system.Device(index=index) for index in range(count)]
        return tuple(
            _device(index, management, visible.get(canonical_pci(management.pci_bus_id)))
            for index, management in enumerate(managed)
        )
