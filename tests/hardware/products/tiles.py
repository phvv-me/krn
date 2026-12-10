"""Times the stacked product kernel on one device over tiles given in its brackets, best of five warm calls, and checks
each against NumPy's float64 product. argv: the device kind, the dtype name, batches, rows, inner, columns, then tiles
as high,wide,step."""

import logging
import sys
import time

import ml_dtypes
import numpy as np

import krn
from krn import T
from krn.lib.lib_kernels import batched_matmul
from krn.lib.tiles import launches

logging.basicConfig(level=logging.INFO, format="%(message)s")
NUMPY = {"f32": np.float32, "f16": np.float16, "bf16": ml_dtypes.bfloat16}
kind, name = sys.argv[1:3]
batches, rows, inner, cols = map(int, sys.argv[3:7])
tiles = [tuple(map(int, tile.split(","))) for tile in sys.argv[7:]]
device = next(device for device in krn.devices() if device.kind == kind)
rng = np.random.default_rng(0)
a = rng.uniform(-1, 1, (batches, rows, inner)).astype(NUMPY[name])
b = rng.uniform(-1, 1, (batches, inner, cols)).astype(NUMPY[name])
expected = a.astype(np.float64) @ b.astype(np.float64)
flops = 2 * batches * rows * inner * cols
with device, krn.configure(**{"cache.disk": False}):
    x, y = krn.tensor(a, dtype=getattr(T, name)), krn.tensor(b, dtype=getattr(T, name))
    out = krn.empty((batches, rows, cols), dtype=getattr(T, name))
    for high, wide, step in tiles:
        count = batches * -(-rows // high) * -(-cols // wide)

        def run(high: int = high, wide: int = wide, step: int = step, count: int = count) -> None:
            for first, grid in launches(count, device.adapter.limits.max_grid):
                batched_matmul[grid, high, wide, step](x, y, out, first)

        run()
        device.sync()
        best = float("inf")
        for _ in range(5):
            start = time.perf_counter()
            run()
            device.sync()
            best = min(best, time.perf_counter() - start)
        error = np.abs(out.numpy().astype(np.float64) - expected).max() / max(1.0, np.abs(expected).max())
        logging.info(
            "%s %s %d,%d,%d %.1f us %.1f GFLOP/s error %.1e",
            kind,
            name,
            high,
            wide,
            step,
            best * 1e6,
            flops / best / 1e9,
            error,
        )
