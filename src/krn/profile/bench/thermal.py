"""Keeps a device under its thermal limit between samples, and records the clock and power state the samples ran in.
Nothing here asks the owner for root or a locked clock: a cluster's clocks are a variable the protocol does not control,
so the clock is recorded, and repeated runs of one source test the drift. NVIDIA cards
pause while their slowdown temperature is near, Apple GPUs while the SMC temperature is high, and a CPU, whose
temperature the guard does not read, runs without pauses."""

import math
import subprocess
import time
import warnings
from abc import abstractmethod
from collections.abc import Callable
from contextlib import suppress
from dataclasses import replace
from statistics import median
from typing import TYPE_CHECKING, ClassVar

from kbench.callee import Guard, Metered
from kbench.protocol import Conditions
from patos import Registry

from ...errors import TargetError
from ...hw.devices.base import canonical_pci
from ...hw.enums import DeviceKind, Vendor
from .timers import CoreDevice, ordinal

try:
    import Foundation
except ImportError:  # no Foundation on this host, so Low Power Mode is not read
    Foundation = None

if TYPE_CHECKING:
    from krn._devices.facts import Telemetry
    from krn.runtime.api import Device

_POLL_S = 0.5
_TIMEOUT_S = 180.0
_APPLE_PAUSE_C = 100.0
_APPLE_RESUME_C = 90.0


class ThermalGuard(Registry, Guard):
    """The cooling rule of one device, selected per device as the profiler selects its tracer. Headroom is how far below
    its limit the device is, in C: a sample waits while the headroom is at or below PAUSE, and resumes at RESUME.
    A guard belongs to one callee, so its pauses and clock readings describe that callee's measurement alone."""

    PAUSE: ClassVar[float]
    RESUME: ClassVar[float]

    @classmethod
    @abstractmethod
    def accepts(cls, device: Device) -> bool:
        """Whether this guard reads the thermal state of `device`."""

    @classmethod
    def for_device(cls, device: Device) -> ThermalGuard:
        """A guard for `device`, the first registered one that accepts it."""
        return cls.first_available(lambda impl: impl.accepts(device))(device)

    def __init__(self, device: Device) -> None:
        self._device = device
        self._paused_s = 0.0
        self._thermal_ok = True
        self._clocks: list[float] = []
        self._temperatures: list[float] = []
        self._power_limits: list[float] = []
        self._throttle: set[str] = set()

    @abstractmethod
    def _headroom(self, reading: Telemetry) -> float:
        """How far below its limit the device was at this reading, in C."""

    def cool(self) -> None:
        """Return once the headroom is at least RESUME, pausing first if it was at or below PAUSE. A pause that outlasts
        180 s marks the run hot and ends further pauses, so a device that stays hot is reported, not waited on."""
        reading = self._device.readings()
        if not self._thermal_ok or self._headroom(reading) > self.PAUSE:
            return
        began = time.monotonic()
        while self._headroom(reading) < self.RESUME:
            if time.monotonic() - began >= _TIMEOUT_S:
                self._thermal_ok = False
                warnings.warn(
                    f"{self._device.adapter.name} did not cool to its resume point within {_TIMEOUT_S:g} s; "
                    "its samples ran hot and are marked thermal_ok=False",
                    stacklevel=2,
                )
                break
            time.sleep(_POLL_S)
            reading = self._device.readings()
        self._paused_s += time.monotonic() - began

    def meter[T](self, work: Callable[[], T]) -> tuple[T, Metered | None]:
        """The answer of `work` with the energy and the clock the device's counters read over it."""
        answers: list[T] = []
        reading = self._device.readings(during=lambda: answers.append(work()))
        try:
            shares, joules = dict(reading.clock_residency), reading.energy_j
        except TargetError:
            return answers[0], None
        running = sum(share for clock, share in shares.items() if clock)
        mean = sum(clock * share for clock, share in shares.items()) / running if running else None
        return answers[0], Metered(joules=joules, clock_mhz=mean, off_share=shares.get(0.0, 0.0))

    def observe(self) -> None:
        """Record what the device shows just after a timed call; a guard with no clock to read keeps this no-op."""

    def conditions(self) -> Conditions:
        return Conditions(
            thermal_ok=self._thermal_ok,
            paused_s=self._paused_s,
            sm_mhz_median=median(self._clocks) if self._clocks else None,
            temperature_c_median=median(self._temperatures) if self._temperatures else None,
            power_limit_w_median=median(self._power_limits) if self._power_limits else None,
        )


class NVGuard(ThermalGuard):
    """Pauses while the slowdown temperature is 10 C or less away, and resumes at 20 C. It reads the SM clock and
    the NVML throttle reasons after each timed call, and the persistence mode with the conditions."""

    PAUSE = 10.0
    RESUME = 20.0

    @classmethod
    def accepts(cls, device: Device) -> bool:
        return device.adapter.vendor is Vendor.NV

    def _headroom(self, reading: Telemetry) -> float:
        return reading.slowdown_temperature_c - reading.temperature_c

    def conditions(self) -> Conditions:
        mode = None
        with suppress(TargetError):  # the listing names no card at this bus, so the mode stays None
            mode = self._persistence_mode()
        return replace(super().conditions(), throttle_reasons=tuple(sorted(self._throttle)), persistence_mode=mode)

    def observe(self) -> None:
        reading = self._device.readings()
        self._clocks.append(reading.clock_mhz)
        self._throttle.update(reading.throttle_reasons)
        self._temperatures.append(reading.temperature_c)
        with suppress(TargetError):  # the card names no limit, so its median stays None
            self._power_limits.append(reading.power_limit_w)

    def _persistence_mode(self) -> bool:
        """Whether persistence mode is on for this card.

        nvidia-smi lists every card and the PCI bus id picks the row, because `-i` takes a physical index where
        CUDA_VISIBLE_DEVICES renumbers the ordinals. A listing without this bus raises TargetError."""
        name = self._device.adapter.name
        if CoreDevice is None:
            raise TargetError("NVIDIA thermal guard", name, "cuda-core is not installed", 'install "krn[nvidia]"')
        bus = canonical_pci(CoreDevice(ordinal(self._device)).pci_bus_id)
        reply = subprocess.run(
            ["nvidia-smi", "--query-gpu=pci.bus_id,persistence_mode", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        for line in reply.stdout.splitlines():
            listed, mode = (part.strip() for part in line.split(","))
            if canonical_pci(listed) == bus:
                return mode == "Enabled"
        raise TargetError(
            "NVIDIA thermal guard", name, f"nvidia-smi lists no card at PCI bus {bus}", "use a driver that lists it"
        )


class AppleGuard(ThermalGuard):
    """Pauses while the SMC GPU temperature is 100 C or more and resumes below 90 C. Apple reports no slowdown
    temperature, so the headroom is 100 C less the temperature. Apple exposes no GPU clock, so none is recorded,
    and Low Power Mode is read."""

    PAUSE = 0.0
    RESUME = _APPLE_PAUSE_C - _APPLE_RESUME_C

    @classmethod
    def accepts(cls, device: Device) -> bool:
        return device.adapter.vendor is Vendor.APPLE and device.kind is DeviceKind.GPU

    def _headroom(self, reading: Telemetry) -> float:
        return _APPLE_PAUSE_C - reading.temperature_c

    def conditions(self) -> Conditions:
        return replace(super().conditions(), low_power_mode=_low_power_mode())

    def observe(self) -> None:
        self._temperatures.append(self._device.readings().temperature_c)


class Unguarded(ThermalGuard):
    """A CPU, whose temperature the guard does not read: its samples never wait."""

    PAUSE = -math.inf
    RESUME = -math.inf

    @classmethod
    def accepts(cls, device: Device) -> bool:
        return device.kind is DeviceKind.CPU

    def _headroom(self, reading: Telemetry) -> float:
        return math.inf

    def cool(self) -> None:
        """Nothing to wait for."""


def _low_power_mode() -> bool | None:
    return None if Foundation is None else bool(Foundation.NSProcessInfo.processInfo().isLowPowerModeEnabled())
