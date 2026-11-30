"""A transposing copy of a square matrix (`b.T.copy()`) at tile sizes, checked and timed: python copy_probe.py <type> <m> <th,tw> ...

The library's own copy goes first, then a kernel of the same body at each tile."""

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
host = rng.uniform(-1, 1, (m, m)).astype(np.float32)
b = krn.tensor(host, dtype=getattr(T, name), device=device)
import os
view = b if os.environ.get("PLAIN") else b.T
want = b.numpy() if os.environ.get("PLAIN") else b.numpy().T
out = device._empty(b.dtype, m, m)
np.testing.assert_array_equal(view.copy().numpy(), want)
us = steady(lambda: view.copy(), device.sync)
print(f"{name} {m} lib copy: {us:8.1f} us")
for schedule in sys.argv[3:]:
    th, tw = (int(x) for x in schedule.split(","))
    copy_tiles[device](view, out, th, tw)
    np.testing.assert_array_equal(out.numpy(), want)
    us = steady(lambda: copy_tiles[device](view, out, th, tw), device.sync)
    print(f"{name} {m} tiles {schedule}: {us:8.1f} us")
