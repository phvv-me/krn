from collections.abc import Callable
from contextlib import suppress
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

from krn.hw.devices.base import Adapter
from krn.hw.enums import Vendor

from .reading import Reading

if TYPE_CHECKING:
    from .ioreport import GPUCounters

PCI = Path("/sys/bus/pci/devices")


def during(adapter: Adapter, work: Callable[[], None]) -> Reading:
    """Run `work` and read the device's sensors over it: an Apple GPU's energy and time at each clock, and the clock
    at the end of another's."""
    if adapter.vendor is Vendor.APPLE and (counters := _counters()) is not None:
        return counters.during(work)
    work()
    match adapter.vendor:
        case Vendor.NV:
            return Reading(clock_mhz=_nvidia_mhz(adapter))
        case Vendor.AMD:
            return Reading(clock_mhz=_amd_mhz(adapter))
    return Reading()


def _amd_mhz(adapter: Adapter) -> float | None:
    """The clock of the DPM level the amdgpu driver marks current (`1: 2350Mhz *`)."""
    with suppress(OSError):
        levels = (PCI / (adapter.pci_bus_id or "") / "pp_dpm_sclk").read_text().splitlines()
        return next((float(line.split()[1].removesuffix("Mhz")) for line in levels if line.endswith("*")), None)
    return None


@cache
def _counters() -> GPUCounters | None:
    """The process's subscription to the GPU's counters, or None on a Mac that gives none."""
    from .ioreport import GPUCounters

    try:
        return GPUCounters()
    except KeyError, TypeError, ValueError:
        return None


def _nvidia_mhz(adapter: Adapter) -> float | None:
    from cuda.core import Device
    from cuda.core.system import NvmlError

    try:
        return Device(adapter.ordinal).to_system_device().get_clock("sm").get_current_mhz()
    except NvmlError, RuntimeError:
        return None
