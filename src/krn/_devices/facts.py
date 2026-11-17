"""The sensor readings of a device, timestamped. A reading is never a compile input: the compile facts a fingerprint
covers are the adapter's own (`Device.fingerprint`), so a changed free-memory figure changes no fingerprint."""

from dataclasses import field, replace
from datetime import datetime, timedelta
from itertools import accumulate

from krn._internals.dataclass import value
from krn.errors import TargetError
from krn.hw.devices.base import Sensors

_REMEDY = (
    "check that the device's driver and its management library (NVML, Sysman, hwmon or IOKit) are installed and "
    "readable by this process; the readings the device does give are still available"
)
_WORK_REMEDY = (
    "it is read from counters at the two ends of a window: readings(during=work) reads it over one run of `work`, and "
    "readings(interval=0.2) over 0.2 s"
)
_SLICES_REMEDY = (
    "slices are counter readings taken while the work runs: readings(during=work, every=0.001) cuts the run into "
    "slices of a millisecond on a device that has counters"
)
_WINDOW_REMEDY = (
    "power is an energy difference over time, so read it over a window: readings(interval=0.2).power_w samples the "
    "energy counter across 0.2 s"
)


@value
class Telemetry:
    """One timestamped look at a device's sensors. Each call makes a new one.

    Each named reading returns its value or raises TargetError, which names the reading, the device, why the device
    gives none and what to do. The raw sensors, where None means no value, stay private to the device.
    """

    name: str
    token: str
    taken_at: datetime
    interval: float | None
    _sensors: Sensors = field(repr=False)

    def __post_init__(self) -> None:
        if self.taken_at.utcoffset() != timedelta(0):
            raise ValueError("taken_at must be an aware UTC datetime")

    @property
    def temperature_c(self) -> float:
        return self._value("temperature_c", self._sensors.temperature_c)

    @property
    def slowdown_temperature_c(self) -> float:
        return self._value("slowdown_temperature_c", self._sensors.slowdown_temperature_c)

    @property
    def fan_percent(self) -> float:
        return self._value("fan_percent", self._sensors.fan_percent)

    @property
    def fan_rpm(self) -> float:
        return self._value("fan_rpm", self._sensors.fan_rpm)

    @property
    def power_w(self) -> float:
        remedy = _WINDOW_REMEDY if self.interval is None else _REMEDY
        return self._value("power_w", self._sensors.power_w, remedy)

    @property
    def energy_j(self) -> float:
        """The energy the device used over the window of this reading."""
        return self._value("energy_j", self._sensors.energy_j, _WORK_REMEDY)

    @property
    def clock_residency(self) -> tuple[tuple[float, float], ...]:
        """(clock in MHz, share of the window) for each clock the device ran at; the clock 0 is powered off."""
        return self._value("clock_residency", self._sensors.clock_residency, _WORK_REMEDY)

    @property
    def slices(self) -> tuple[Telemetry, ...]:
        """The window cut into consecutive readings, in order, each with its own `interval` and end time."""
        parts = self._value("slices", self._sensors.slices, _SLICES_REMEDY)
        ends = accumulate(part.window_s or 0.0 for part in parts)
        began = self.taken_at - timedelta(seconds=self.interval or 0.0)
        return tuple(
            replace(self, taken_at=began + timedelta(seconds=end), interval=part.window_s, _sensors=part)
            for part, end in zip(parts, ends, strict=True)
        )

    @property
    def power_limit_w(self) -> float:
        return self._value("power_limit_w", self._sensors.power_limit_w)

    @property
    def clock_mhz(self) -> float:
        return self._value("clock_mhz", self._sensors.clock_mhz)

    @property
    def max_clock_mhz(self) -> float:
        return self._value("max_clock_mhz", self._sensors.max_clock_mhz)

    @property
    def utilization_percent(self) -> float:
        return self._value("utilization_percent", self._sensors.utilization_percent)

    @property
    def memory_utilization_percent(self) -> float:
        return self._value("memory_utilization_percent", self._sensors.memory_utilization_percent)

    @property
    def throttle_reasons(self) -> tuple[str, ...]:
        return self._value("throttle_reasons", self._sensors.throttle_reasons)

    @property
    def performance_state(self) -> int:
        return self._value("performance_state", self._sensors.performance_state)

    @property
    def memory_free(self) -> int:
        return self._value("memory_free_bytes", self._sensors.memory_free_bytes)

    @property
    def memory_total(self) -> int:
        return self._value("memory_total_bytes", self._sensors.memory_total_bytes)

    @property
    def memory_used(self) -> int:
        return self._value("memory_used_bytes", self._sensors.memory_used_bytes)

    def _value[T](self, reading: str, value: T | None, remedy: str = _REMEDY) -> T:
        """The value of the named reading, or TargetError with the device's cause for its absence and the remedy."""
        if value is None:
            cause = self._sensors.unavailable.get(reading, "no reader of this device gives it")
            raise TargetError(reading, f"{self.name} ({self.token})", cause, remedy)
        return value
