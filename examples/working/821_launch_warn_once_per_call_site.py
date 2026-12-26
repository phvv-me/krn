"""A device notice is raised once, however many launches a call site makes

A kernel that stores its values as `f8e4m3fn` converts each with one instruction on an NVIDIA card from sm_89 on. Every
other device composes the conversion from integer steps, and the compiler says so with a `PerformanceWarning` that names
the type, the device and the devices with the instruction. The same call site launches the kernel three times. The
example records every warning and checks that none is repeated.

Milestone: 1
Topics: warnings, once per call site, software conversion, device notices
Needs: 820_launch_read_profiler_notices_and_device_readings
"""

import logging
import warnings

import numpy as np

import krn
from krn import PerformanceWarning, Vector, items, kernel
from krn import types as T

log = logging.getLogger("821_launch_warn_once_per_call_site")


@kernel
def narrowed(x: Vector[T.f32], out: Vector[T.f8e4m3fn]) -> None:
    for i in items(x):
        out[i] = x[i]


def main() -> None:
    for device in krn.devices():
        with device:
            x, out = krn.tensor(np.array([0.3, 1.0], np.float32)), krn.zeros(2, dtype=T.f8e4m3fn)
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                for _ in range(3):
                    narrowed(x, out)
            notices = [str(warning.message) for warning in seen if issubclass(warning.category, PerformanceWarning)]
            assert len(notices) == len(set(notices)), notices
            log.info("[device %s] three launches gave %d notice(s): %s", device.target.arch, len(notices), notices)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
