"""Where the library's copy of a transposed float16 matrix spends the time its own kernel does not: python copy_probe2.py <type> <m>."""

import sys

import numpy as np

import krn
from krn import types as T
from krn.lib.tensor_copy import copy_matrix

from sweep import steady

name, m = sys.argv[1], int(sys.argv[2])
device = next(d for d in krn.devices() if d.kind == "gpu")
host = np.random.default_rng(0).uniform(-1, 1, (m, m)).astype(np.float32)
b = krn.tensor(host, dtype=getattr(T, name), device=device)
view = b.T
out = device._empty(b.dtype, m, m)
print("library kernel, reused out:", f"{steady(lambda: copy_matrix[device](view, out, 64, 64), device.sync):8.1f} us")
print("library kernel, new out each call:", f"{steady(lambda: copy_matrix[device](view, device._empty(b.dtype, m, m), 64, 64), device.sync):8.1f} us")
print("view.copy():", f"{steady(lambda: view.copy(), device.sync):8.1f} us")
print("empty only:", f"{steady(lambda: device._empty(b.dtype, m, m), device.sync):8.1f} us")
