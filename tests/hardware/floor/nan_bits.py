"""The bits of the NaN each device returns from float32 add, multiply, max and min, for numpy's quiet NaN 0x7fc00000
and a NaN of payload 0x7fa00001 in either operand: a device that keeps the operand's payload prints it, and one that
canonicalizes prints its own NaN. A portable request repeats bits only where every listed device prints the same."""

import logging

import numpy as np

import krn
from krn import items, kernel

logging.basicConfig(level=logging.INFO, format="%(message)s")
NANS = np.array([0x7FC00000, 0x7FA00001], np.uint32).view(np.float32)
COLUMNS = ("add", "mul", "max", "min")


@kernel
def nan_ops(x, y, out) -> None:
    for i in items(x):
        out[i, 0] = x[i] + y[i]
        out[i, 1] = x[i] * y[i]
        out[i, 2] = krn.math.max(x[i], y[i])
        out[i, 3] = krn.math.min(x[i], y[i])


x = np.concatenate([NANS, np.full(2, 1.5, np.float32)])
y = np.concatenate([np.full(2, 1.5, np.float32), NANS])
for device in krn.devices():
    with device:
        out = np.zeros((4, len(COLUMNS)), np.float32)
        nan_ops(x, y, out)
    for row, (left, right) in enumerate(zip(x.view(np.uint32), y.view(np.uint32), strict=True)):
        found = " ".join(f"{name} {bits:#010x}" for name, bits in zip(COLUMNS, out[row].view(np.uint32), strict=True))
        logging.info("%s %#010x %#010x: %s", device.target.arch, left, right, found)
