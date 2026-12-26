from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    """What a device's sensors say of one run of work; None is a sensor it does not have.

    clock_mhz: the mean clock over the time the device was on, or the clock at the end where it counts no time.
    clock_residency: (clock in MHz, share of the time) for each clock it ran at; the clock 0 is powered off.
    energy_j: the energy it used. window_s: the time between the two readings of its counters."""

    clock_mhz: float | None = None
    clock_residency: tuple[tuple[float, float], ...] | None = None
    energy_j: float | None = None
    window_s: float | None = None
