"""The written order of a float32 sum runs as written on every device: (a + b) + c and a + (b + c) differ by the
rounding they do

Each device adds 1e8, -1e8 and 1.0 in two written orders. In float32 the 1.0 is absorbed when it meets 1e8 first, so (a
+ b) + c keeps it and a + (b + c) rounds it away. Both the CPU lane and the Apple GPU give [1.0, 0.0], so neither
reassociates a written sum, and a sum of many terms follows the order it was written in. The example runs on every
device the session lists, in float32, which both devices run.

Milestone: 2
Topics: written evaluation order, float32 rounding, no reassociation on any device
Needs: 267_numerics_written_order_and_the_portable_table
"""

import logging

import numpy as np

import krn
from krn import Items, grid, kernel
from krn import types as T

log = logging.getLogger("261_numerics_written_order_on_every_device")


@kernel
def written_orders(a: T.vf32, b: T.vf32, c: T.vf32, out: T.vf32) -> None:
    if grid.thread_rank() == 0:
        out[0] = (a[0] + b[0]) + c[0]
        out[1] = a[0] + (b[0] + c[0])


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    level = f"[device {device.target.arch}]"
    a, b, c = (np.array([value], np.float32) for value in (1e8, -1e8, 1.0))
    out = np.zeros(2, np.float32)
    written_orders[device](a, b, c, out, launch=Items(1))
    np.testing.assert_array_equal(out, np.array([1.0, 0.0], np.float32))
    log.info("%s the written orders give %s: the order runs as written", level, out.tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
