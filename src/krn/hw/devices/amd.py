from collections.abc import Iterator, Mapping
from contextlib import suppress
from functools import partial
from pathlib import Path

from ..._internals.amd.hip import Attribute, hip
from ..enums import Vendor
from .base import Adapter, DeviceLimits, DeviceMemory

KFD = Path("/sys/class/kfd/kfd/topology/nodes")
PCI = Path("/sys/bus/pci/devices")


class AMDAdapter(Adapter):
    """An AMD GPU as HIP counts it."""

    def clock_mhz(self) -> float | None:
        """The clock of the DPM level the amdgpu driver marks current (`1: 2350Mhz *`)."""
        with suppress(OSError):
            levels = (PCI / (self.pci_bus_id or "") / "pp_dpm_sclk").read_text().splitlines()
            return next((float(line.split()[1].removesuffix("Mhz")) for line in levels if line.endswith("*")), None)
        return None


def gpus() -> Iterator[AMDAdapter]:
    """The GPUs HIP lists, each with the ISA and the engine clock of its node in the kernel driver's (KFD) topology."""
    runtime = hip()
    nodes = {_bus(node): node for node in _kfd_nodes()}
    for ordinal in range(runtime.count()):
        bus = runtime.bus(ordinal).lower()
        node = nodes.get(bus, {})
        read = partial(runtime.attribute, ordinal=ordinal)
        yield AMDAdapter(
            vendor=Vendor.AMD,
            name=runtime.name(ordinal),
            source="hip",
            architecture=_isa(node.get("gfx_target_version", 0)),
            ordinal=ordinal,
            pci_bus_id=bus,
            memory=DeviceMemory(total=runtime.memory(ordinal)),
            limits=DeviceLimits(
                compute_units=read(Attribute.MULTIPROCESSORS),
                subgroup_size=read(Attribute.WARP_SIZE),
                max_threads_per_block=read(Attribute.MAX_THREADS_PER_BLOCK),
                max_grid=(read(Attribute.MAX_GRID_X), read(Attribute.MAX_GRID_Y), read(Attribute.MAX_GRID_Z)),
                shared_memory_per_block=read(Attribute.SHARED_PER_BLOCK),
                max_clock_mhz=node.get("max_engine_clk_fcompute"),
            ),
        )


def _kfd_nodes() -> list[dict[str, int]]:
    """The properties of each node of the KFD topology, as `name value` lines of integers."""
    texts = [(node / "properties").read_text() for node in sorted(KFD.iterdir())]
    return [{name: int(number) for name, number in map(str.split, text.splitlines())} for text in texts]


def _bus(node: Mapping[str, int]) -> str:
    """The PCI address of a KFD node, as `hipDeviceGetPCIBusId` spells it: its `location_id` is bus, device and
    function packed as `bus << 8 | device << 3 | function`."""
    location = node.get("location_id", 0)
    return f"{node.get('domain', 0):04x}:{location >> 8:02x}:{location >> 3 & 31:02x}.{location & 7:x}"


def _isa(version: int) -> str | None:
    """The ISA name of a KFD `gfx_target_version`, major * 10000 + minor * 100 + stepping, which LLVM spells with the
    stepping in hex: 120001 is gfx1201 and 90010 is gfx90a."""
    major, rest = divmod(version, 10000)
    return f"gfx{major}{rest // 100}{rest % 100:x}" if version else None
