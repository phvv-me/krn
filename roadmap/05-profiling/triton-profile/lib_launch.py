"""krn's `lib.matmul` of two float8_e4m3fn matrices, the leaderboard's krn_library row, for Nsight Compute: python lib_launch.py <m>."""

import sys

import numpy as np

import krn
from krn import lib
from krn import types as T

m = int(sys.argv[1])
device = next(d for d in krn.devices() if d.kind == "gpu")
rng = np.random.default_rng(0)
a, b = (krn.tensor(rng.uniform(-1, 1, (m, m)).astype(np.float32), dtype=T.f8e4m3fn, device=device) for _ in range(2))
out = krn.empty((m, m), dtype=T.f32, device=device)
for _ in range(3):
    lib.matmul(a, b.T.copy().T, out=out)
device.sync()
