from collections.abc import Mapping
from functools import partial
from pathlib import Path

from ..._internals.amd.hip import HIP, Attribute, hip
from ...errors import TargetError
from ..enums import Vendor
from .base import Availability, DeviceLimits, DeviceMemory, Probe, ReadingAdapter, Sensors, availability

KFD = Path("/sys/class/kfd/kfd/topology/nodes")
PCI = Path("/sys/bus/pci/devices")


class AMDAdapter(ReadingAdapter):
    """An AMD GPU as HIP's runtime counts it, with the facts of its node in the kernel driver's (KFD) topology."""


class AMDProbe(Probe[AMDAdapter]):
    def available(self) -> Availability:
        try:
            hip()
        except TargetError as error:
            return Availability(available=False, reason=f"hip: {error.reason}")
        return availability("hip", self.discover)

    def discover(self) -> tuple[AMDAdapter, ...]:
        try:
            runtime = hip()
        except TargetError:
            return ()
        nodes = {_bus(properties): properties for properties in _kfd_nodes()}
        return tuple(_adapter(runtime, ordinal, nodes) for ordinal in range(runtime.count()))


def _adapter(runtime: HIP, ordinal: int, nodes: Mapping[str, Mapping[str, int]]) -> AMDAdapter:
    """Device `ordinal`: its name, memory and sizes as HIP reports them, and its ISA and engine clock from its KFD node,
    which `hipDeviceGetPCIBusId` finds."""
    bus = runtime.bus(ordinal).lower()
    node = nodes.get(bus, {})
    read = partial(runtime.attribute, ordinal=ordinal)
    return AMDAdapter(
        vendor=Vendor.AMD,
        index=ordinal,
        ordinal=ordinal,
        name=runtime.name(ordinal),
        architecture=_isa(node.get("gfx_target_version", 0)),
        source="hip",
        pci_bus_id=bus,
        telemetry_reader=partial(_sensors, PCI / bus),
        memory_facts=DeviceMemory(total=runtime.memory(ordinal)),
        limit_facts=DeviceLimits(
            compute_units=read(Attribute.MULTIPROCESSORS),
            subgroup_size=read(Attribute.WARP_SIZE),
            max_threads_per_block=read(Attribute.MAX_THREADS_PER_BLOCK),
            max_grid=(read(Attribute.MAX_GRID_X), read(Attribute.MAX_GRID_Y), read(Attribute.MAX_GRID_Z)),
            shared_memory_per_block=read(Attribute.SHARED_PER_BLOCK),
            max_clock_mhz=node.get("max_engine_clk_fcompute"),
        ),
    )


def _kfd_nodes() -> list[dict[str, int]]:
    """The properties of each GPU node of the KFD topology, as `name value` lines of integers. A host without KFD
    (no amdgpu driver) has none."""
    try:
        found = sorted(KFD.iterdir())
    except OSError:
        return []
    nodes = [
        {
            name: int(number)
            for name, number in (line.split() for line in (node / "properties").read_text().splitlines())
        }
        for node in found
    ]
    return [node for node in nodes if node.get("gfx_target_version")]


def _bus(node: Mapping[str, int]) -> str:
    """The PCI address of a KFD node, as `hipDeviceGetPCIBusId` spells it: its `location_id` is bus, device and
    function packed as `bus << 8 | device << 3 | function`."""
    location = node.get("location_id", 0)
    return f"{node.get('domain', 0):04x}:{location >> 8:02x}:{location >> 3 & 31:02x}.{location & 7:x}"


def _isa(version: int) -> str | None:
    """The ISA name of a KFD `gfx_target_version`, major * 10000 + minor * 100 + stepping, which LLVM spells with the
    stepping in hex: 120001 is gfx1201 and 90010 is gfx90a."""
    if not version:
        return None
    major, rest = divmod(version, 10000)
    return f"gfx{major}{rest // 100}{rest % 100:x}"


def _sensors(device: Path) -> Sensors:
    """What the amdgpu driver's sysfs files of `device` say now: the engine and memory activity, the engine clock of
    the current DPM level, the edge temperature and the average power."""
    hwmon = next(device.glob("hwmon/hwmon*"), device)
    temperature, power = _number(hwmon / "temp1_input"), _number(hwmon / "power1_average")
    return Sensors(
        utilization_percent=_number(device / "gpu_busy_percent"),
        memory_utilization_percent=_number(device / "mem_busy_percent"),
        clock_mhz=_clock(device / "pp_dpm_sclk"),
        temperature_c=None if temperature is None else temperature / 1000,
        power_w=None if power is None else power / 1e6,
        memory_used_bytes=_number(device / "mem_info_vram_used"),
        memory_total_bytes=_number(device / "mem_info_vram_total"),
    ).attributed("sysfs")


def _number(path: Path) -> int | None:
    try:
        return int(path.read_text())
    except OSError, ValueError:
        return None


def _clock(path: Path) -> float | None:
    """The clock of the DPM level marked current (`1: 2350Mhz *`)."""
    try:
        levels = path.read_text().splitlines()
    except OSError:
        return None
    current = next((line for line in levels if line.endswith("*")), None)
    return None if current is None else float(current.split()[1].removesuffix("Mhz"))
