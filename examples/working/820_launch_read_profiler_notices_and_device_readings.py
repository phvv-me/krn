"""Profiler notices and device readings: a feature the machine refuses is a notice, a reading it lacks is an error

A default `Profiler` runs on the features its machine gives. Where a feature is refused, it warns `FeatureUnavailable`
with the cause and the remedy, and it still runs, so a session keeps what the machine allows. `warnings.catch_warnings`
records those warnings, so a script can log them, count them or turn them into errors with
`warnings.simplefilter("error", FeatureUnavailable)`. The example logs every notice this card gives, and says so when it
gives none. A direct reading of a device is the other way round: `device.readings()` takes a fresh snapshot, and a
reading the device does not give raises `TargetError` instead of returning `None`, so a missing temperature cannot pass
for a zero.

Milestone: 7
Topics: profiler notices, feature refusals, device readings
Needs: 100_language_write_saxpy_in_the_simt_style
"""

import logging
import warnings

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.errors import TargetError
from krn.profile import FeatureUnavailable, Profiler

log = logging.getLogger("820_launch_read_profiler_notices_and_device_readings")


@kernel
def scale(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = 2 * x[i]


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    source = np.arange(4096, dtype=np.float32)
    x, out = krn.tensor(source, device=device), krn.empty(source.size, dtype=T.f32, device=device)
    launch = device.launcher(scale)
    launch(x, out)  # the first call compiles, outside the profiled session
    device.sync()

    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always", FeatureUnavailable)
        with Profiler() as profiler:
            launch(x, out)
            device.sync()
    for notice in notices:
        log.info("%s notice: %s", level, notice.message)
    if not notices:
        log.info("%s no notices: the profiler collected every feature this machine gives", level)
    log.info("%s %d notices; activity gap: %r", level, len(notices), profiler.activity_gap)
    np.testing.assert_array_equal(out.numpy(), 2 * source)

    try:
        temperature = device.readings().temperature_c
    except TargetError as unavailable:
        log.info("%s %s", level, unavailable)
    else:
        log.info("%s temperature %.0f C", level, temperature)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
