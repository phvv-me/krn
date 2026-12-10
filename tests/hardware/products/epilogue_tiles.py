"""Times krn's own product kernel (`matmul_epilogue`) on one device over tiles, best of five warm calls of a batch,
and checks each against NumPy's float64 product. A tile of `0,0,0` is the kernel's own (16 by 16 by 8). Each line
ends with the chunks a CPU launch fanned out (`one chunk` where it ran on the calling thread).

Run from a tree's root with `PYTHONPATH=src:.`. argv: the device kind, the dtype name, rows, inner, columns, the
calls a batch, then tiles as high,wide,step."""

import logging
import sys
import time

import ml_dtypes
import numpy as np

import krn
from krn import T
from krn.backends import _cpu
from krn.lib.lib_kernels import matmul_epilogue
from tests.hardware.launch_cuts import Chunks

logging.basicConfig(level=logging.INFO, format="%(message)s")
chunks = Chunks()
_cpu.fan_out = lambda: chunks
NUMPY = {"f32": np.float32, "f16": np.float16, "bf16": ml_dtypes.bfloat16}
kind, name = sys.argv[1:3]
rows, inner, cols, calls = map(int, sys.argv[3:7])
tiles = [tuple(map(int, tile.split(","))) for tile in sys.argv[7:]]
device = next(device for device in krn.devices() if device.kind == kind)
rng = np.random.default_rng(0)
a = rng.uniform(-1, 1, (rows, inner)).astype(NUMPY[name])
b = rng.uniform(-1, 1, (inner, cols)).astype(NUMPY[name])
expected = a.astype(np.float64) @ b.astype(np.float64)
with device, krn.configure(**{"cache.disk": False}):
    x, y = krn.tensor(a, dtype=getattr(T, name)), krn.tensor(b, dtype=getattr(T, name))
    out = krn.empty((rows, cols), dtype=T.f32)
    bias = krn.empty((1,), dtype=T.f32)
    for high, wide, step in tiles:
        sizes = {"bm": high, "bn": wide, "bk": step} if high else {}
        matmul_epilogue(x, y, bias, out, **sizes)
        device.sync()
        best = float("inf")
        chunks.seen.clear()
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(calls):
                matmul_epilogue(x, y, bias, out, **sizes)
            device.sync()
            best = min(best, (time.perf_counter() - start) / calls)
        error = np.abs(out.numpy().astype(np.float64) - expected).max() / max(1.0, np.abs(expected).max())
        logging.info(
            "%s %s %dx%dx%d tile %d,%d,%d: %.1f us, %.2f GFLOP/s, error %.1e, %s",
            kind,
            name,
            rows,
            inner,
            cols,
            high,
            wide,
            step,
            best * 1e6,
            2 * rows * inner * cols / best / 1e9,
            error,
            f"{chunks.seen[-1]} chunks" if chunks.seen else "one chunk",
        )
