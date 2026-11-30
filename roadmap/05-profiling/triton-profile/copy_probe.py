"""Steady time of a transposing copy of a square matrix (`b.T.copy()`) at tile sizes: python copy_probe.py <type> <m> <th,tw> ..."""

import sys

import numpy as np

import krn
from krn import Matrix, block, kernel
from krn import types as T

from sweep import steady


@kernel
def copy_tiles[E: T.Scalar](x: Matrix[E], out: Matrix[E], th: int, tw: int) -> None:
    rows, cols = block.tile(th, tw)
    out[rows, cols] = x[rows, cols]


name, m = sys.argv[1], int(sys.argv[2])
device = next(d for d in krn.devices() if d.kind == "gpu")
rng = np.random.default_rng(0)
b = krn.tensor(rng.uniform(-1, 1, (m, m)).astype(np.float32), dtype=getattr(T, name), device=device)
view = b.T
out = device._empty(b.dtype, m, m)
nbytes = 2 * m * m * b.dtype.bytes if hasattr(b.dtype, "bytes") else 0
us = steady(lambda: view.copy(), device.sync)
print(f"{name} {m} lib copy (16x16 tiles): {us:8.1f} us")
for schedule in sys.argv[3:]:
    th, tw = (int(x) for x in schedule.split(","))
    us = steady(lambda: copy_tiles[device](view, out, th, tw), device.sync)
    print(f"{name} {m} tiles {schedule}: {us:8.1f} us")
