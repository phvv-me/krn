"""The clock a device ran at and the energy it used, read around one piece of work and with no privilege

`device.readings(during=work)` runs `work` between two readings of the device's counters, so what it returns describes
exactly that work: `energy_j` is the energy the device used, `power_w` that energy over the time, `clock_mhz` the mean
clock while the device was on, and `clock_residency` the share of the time at each clock, the clock 0 being powered off.
A GPU that sets its clock by its load runs light work slowly: on the Apple M4 Pro a short kernel called back to back
runs at 338 MHz and a heavy one at 1578 MHz (2026-11-14), so the same launch can take almost five times longer by the
clock alone, and a timing means little without the clock beside it. The example reads a light rhythm and a heavy one of
the same kernel. With `every`, a second thread reads the counters while the work runs, and `slices` is the run cut at
those readings: the heavy run shows the clock climbing a step at a time, which takes tens of milliseconds, so work
shorter than that never sees the top clock. A device that gives no such counter raises `TargetError`, which names the
reading, the device, the cause and the remedy, and the example logs it. The figures describe this machine and this
run, so they are logged as observations; the result of the kernel is checked against NumPy.

Milestone: 7
Topics: device readings, clock, energy, power, counters
Needs: 840_launch_split_a_call_into_wait_and_device_time
"""

import logging
import time
from collections.abc import Callable

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.runtime.host import Device

MILLIJOULES = 1e3
SHOWN = 16
TIGHT = 1e-6
SLICE = 0.005
SMALL, LARGE, SECONDS = 1 << 16, 1 << 24, 0.5
log = logging.getLogger("842_launch_read_the_clock_and_energy_of_a_run")


@kernel
def scale(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = 2 * x[i]


def _repeated(call: Callable[[], None], sync: Callable[[], None], calls: list[int]) -> Callable[[], None]:
    """`call` and its sync back to back for SECONDS, counting the calls into `calls`."""

    def work() -> None:
        end = time.perf_counter() + SECONDS
        while time.perf_counter() < end:
            call()
            sync()
            calls.append(1)

    return work


def _report(level: str, name: str, device: Device, size: int) -> None:
    """Run the kernel at `size` back to back, check it, and log the clock and the energy of the run."""
    source = np.arange(size, dtype=np.float32)
    x, out = krn.tensor(source, device=device), krn.empty(size, dtype=T.f32, device=device)
    launch = device.launcher(scale)

    def call() -> None:
        launch(x, out)

    call()  # the first call compiles, outside the reading
    device.sync()
    calls: list[int] = []
    reading = device.readings(during=_repeated(call, device.sync, calls), every=SLICE)
    np.testing.assert_array_equal(out.numpy(), 2 * source)
    assert calls
    assert reading.interval is not None
    assert reading.interval >= SECONDS
    try:
        shares, energy, slices = reading.clock_residency, reading.energy_j, reading.slices
    except TargetError as unavailable:
        log.info("%s %s: %d calls; %s", level, name, len(calls), unavailable)
        return
    assert abs(sum(share for _, share in shares) - 1) < TIGHT  # the shares cover the whole window
    assert energy >= 0
    spent = ", ".join(f"{clock:.0f} MHz {share:.0%}" if clock else f"off {share:.0%}" for clock, share in shares)
    log.info(
        "%s %s: %d calls, %.2f mJ per call, %.2f W",
        level,
        name,
        len(calls),
        MILLIJOULES * energy / len(calls),
        reading.power_w,
    )
    log.info("%s %s: time at each clock: %s", level, name, spent)
    assert abs(sum(part.interval or 0.0 for part in slices) - reading.interval) < TIGHT  # the slices cover the run
    climb = [max(part.clock_residency, key=lambda pair: pair[1], default=(0.0, 0.0))[0] for part in slices[:SHOWN]]
    log.info("%s %s: main clock of the first slices, MHz: %s", level, name, " ".join(f"{clock:.0f}" for clock in climb))


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    _report(level, "light work", device, SMALL)
    _report(level, "heavy work", device, LARGE)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
