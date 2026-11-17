"""A device notice is raised once per kernel, however many launches a call site makes

A compare on a subnormal float32 value flushes that value to zero on the Apple GPU, so the kernel that makes the compare
emits one `PrecisionWarning` naming it. The same call site launches the kernel three times, and the notice appears once;
the CPU backend does not flush, so it emits none. The example records every warning, counts the ones that name this
kernel, and checks the count on each device.

Milestone: 1
Topics: warnings, once per call site, subnormal flush, device notices
Needs: 820_launch_read_profiler_notices_and_device_readings
"""

import logging
import warnings

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import types as T

log = logging.getLogger("821_launch_warn_once_per_call_site")


@kernel
def mark_subnormal(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = 1.0 if x[i] == 1e-40 else 0.0


def main() -> None:
    for device in krn.devices():
        level = f"[device {device.target.arch}]"
        x = krn.tensor(np.array([1e-40, 0.0], np.float32), device=device)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            for _ in range(3):  # one call site, three launches
                mark_subnormal[device](x, krn.zeros(2, dtype=T.f32, device=device))
                device.sync()
        notices = [warning for warning in seen if "mark_subnormal" in str(warning.message)]
        expected = 1 if device.target.arch == "apple_m4" else 0  # only the Apple GPU flushes subnormal compares
        assert len(notices) == expected, [str(warning.message) for warning in notices]
        log.info("%s three launches from one call site gave %d notice(s)", level, len(notices))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
