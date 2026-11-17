"""Run a hash and a float kernel on every device krn can launch on at once, and compare each device with NumPy

`run_on_all_devices` starts one thread per usable device and launches the same kernel on all of them together. Each
device gets its own copy of the NumPy arguments and returns a host copy of the array it wrote, so the arrays passed here
are never modified. An integer hash over `T.vu32` must agree bit for bit on every device, and its multiply wraps
by design, so its multiply is the plain `*`. A float kernel agrees within `rtol=1e-6`: a multiply-add may be
contracted on one device and rounded twice on another, which moves the result by at most one rounding step (about 6e-8
relative). The integers include the edges 0, 1 and 2**32 - 1. `krn.devices()` lists only the GPUs krn can launch on
here. Each of our cards has one such GPU (crimson's GPU 0 belongs to another tenant, and its runs pin GPU 1), so this
example runs on one device per card; on a machine with N usable devices it runs on all N and checks each one. A card
that fails stops the example, so a missing device is never silently replaced by another.

Milestone: 0
Topics: devices, sessions, NumPy copies, launch
Needs: 000_baseline_hash_integers_on_a_device
"""

import logging

import numpy as np

from krn import backends, items, kernel
from krn import types as T

log = logging.getLogger("005_baseline_run_a_hash_and_a_float_kernel_on_every_device")
INTEGERS = np.concatenate(
    [np.array([0, 1, 0xFFFFFFFF], np.uint32), np.arange(997, dtype=np.uint32) * np.uint32(0x9E3779B9)]
)
FLOATS = np.linspace(-2, 2, 1000, dtype=np.float32)


@kernel
def hash_u32(x: T.vu32, out: T.vu32) -> None:
    for i in items(x.shape[0]):
        out[i] = ((x[i] * 40503) >> 4) ^ x[i]


@kernel
def square_plus_one(x: T.vf32, out: T.vf32) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i] * x[i] + 1


def main() -> None:
    untouched = np.zeros_like(INTEGERS)
    hashed = hash_u32.run_on_all_devices(INTEGERS, untouched)
    assert not untouched.any(), "run_on_all_devices writes each device's own copy, never the caller's array"
    squared = square_plus_one.run_on_all_devices(FLOATS, np.zeros_like(FLOATS))
    for device in hashed:
        backend = backends.serving(device.target)
        assert backend.is_available(), backend.unavailable_reason()
        np.testing.assert_array_equal(hashed[device]["out"], ((INTEGERS * np.uint32(40503)) >> np.uint32(4)) ^ INTEGERS)
        np.testing.assert_allclose(squared[device]["out"], FLOATS * FLOATS + 1, rtol=1e-6)
        log.info(
            "[device %s] %d integers agree bit for bit, %d floats within rtol 1e-6; backend=%s adapter=%s",
            device.target.arch,
            INTEGERS.size,
            FLOATS.size,
            backend.name,
            device.adapter.name,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
