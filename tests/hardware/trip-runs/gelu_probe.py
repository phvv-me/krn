"""L1_026's krn GELU at 10,000 squared on a GPU, float32 and bfloat16: its host time over warm launches closed by
one synchronize, its largest error against an erf in float64 on sampled elements, and its PTX, SASS, IL steps and
results (`y-<type>.npy`, to compare two builds byte for byte) kept in the folder argv names."""

import logging
import math
import sys
import time

import ml_dtypes
import numpy as np

import krn
from krn import Tiles
from tests.bench.L1_026_gelu._krn import ACC, SQRT_HALF, TILE, gelu

logging.basicConfig(level=logging.INFO, format="%(message)s")
device = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(1)
krn.configure(**{"debug.keep": frozenset({"ptx", "sass", "steps"}), "debug.dump_dir": sys.argv[1]})
for host in (np.float32, ml_dtypes.bfloat16):
    x = krn.tensor(rng.standard_normal((10000, 10000)).astype(host), device=device)
    y = krn.empty(x.shape, dtype=x.dtype, device=device)
    for _ in range(5):
        gelu(x, y, launch=Tiles(y.shape, TILE), acc=ACC)
    device.sync()
    start = time.perf_counter()
    for _ in range(50):
        gelu(x, y, launch=Tiles(y.shape, TILE), acc=ACC)
    device.sync()
    logging.info("%s: %.1f us a launch", x.dtype.__name__, (time.perf_counter() - start) / 50 * 1e6)
    picked = rng.integers(0, x.shape[0] * x.shape[1], 200000)
    flat_x = x.numpy().astype(np.float64).reshape(-1)[picked]
    expected = 0.5 * flat_x * (1 + np.array([math.erf(v * SQRT_HALF) for v in flat_x]))
    got = y.numpy().astype(np.float64).reshape(-1)[picked]
    logging.info(
        "%s: max relative error %.3g on 200,000 sampled elements",
        x.dtype.__name__,
        np.max(np.abs(got - expected) / np.maximum(np.abs(expected), 1e-30)),
    )
    np.save(f"{sys.argv[1]}/y-{x.dtype.__name__}-{host.__name__}.npy", y.numpy())
