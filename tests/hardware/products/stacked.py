"""Times lib.matmul's stacked products over shapes on one device kind, best of five warm calls, and checks each
against NumPy's float64 product. argv: the device kind (gpu or cpu), then the dtype name."""

import logging
import sys
import time

import ml_dtypes
import numpy as np

import krn
from krn import T, lib

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("stacked")
NUMPY = {"f32": np.float32, "f16": np.float16, "bf16": ml_dtypes.bfloat16}
SHAPES = (
    (1024, 1, 1024, 1),
    (1024, 1, 1, 1024),
    (1024, 10, 1024, 10),
    (1024, 10, 10, 1024),
    (64, 64, 64, 64),
    (8, 256, 256, 256),
    (16, 100, 100, 100),
    (4, 1, 4096, 4096),
    (32, 3, 7, 5),
)
kind, name = sys.argv[1], sys.argv[2]
device = next(device for device in krn.devices() if device.kind == kind)
rng = np.random.default_rng(0)
with device, krn.configure(**{"cache.disk": False}):
    for batches, rows, inner, cols in SHAPES:
        a = rng.uniform(-1, 1, (batches, rows, inner)).astype(NUMPY[name])
        b = rng.uniform(-1, 1, (batches, inner, cols)).astype(NUMPY[name])
        x, y = krn.tensor(a, dtype=getattr(T, name)), krn.tensor(b, dtype=getattr(T, name))
        out = lib.matmul(x, y)
        device.sync()
        best = float("inf")
        for _ in range(5):
            start = time.perf_counter()
            lib.matmul(x, y, out=out)
            device.sync()
            best = min(best, time.perf_counter() - start)
        expected = a.astype(np.float64) @ b.astype(np.float64)
        error = np.abs(out.numpy().astype(np.float64) - expected).max() / max(1.0, np.abs(expected).max())
        log.info("%s %s %dx%dx%dx%d %.1f us error %.1e", kind, name, batches, rows, inner, cols, best * 1e6, error)
