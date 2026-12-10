"""Keeps the LLVM source, assembly and IL of one stacked product, then times it, best of five warm calls, and logs its
rate. argv: the dump folder, the device kind (cpu or gpu), the dtype name, then batches, rows, inner and columns."""

import logging
import sys
import time

import ml_dtypes
import numpy as np

import krn
from krn import T, lib

logging.basicConfig(level=logging.INFO, format="%(message)s")
NUMPY = {"f32": np.float32, "f16": np.float16, "bf16": ml_dtypes.bfloat16}
folder, kind, name = sys.argv[1:4]
batches, rows, inner, cols = map(int, sys.argv[4:8])
device = next(device for device in krn.devices() if device.kind == kind)
rng = np.random.default_rng(0)
a = rng.uniform(-1, 1, (batches, rows, inner)).astype(NUMPY[name])
b = rng.uniform(-1, 1, (batches, inner, cols)).astype(NUMPY[name])
settings = {"cache.disk": False, "debug.keep": ("source", "assembly", "steps"), "debug.dump_dir": folder}
with device, krn.configure(**settings):
    x, y = krn.tensor(a, dtype=getattr(T, name)), krn.tensor(b, dtype=getattr(T, name))
    out = lib.matmul(x, y)
    device.sync()
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        lib.matmul(x, y, out=out)
        device.sync()
        best = min(best, time.perf_counter() - start)
rate = 2 * batches * rows * inner * cols / best / 1e9
logging.info("%s %s %dx%dx%dx%d %.1f us %.1f GFLOP/s", kind, name, batches, rows, inner, cols, best * 1e6, rate)
