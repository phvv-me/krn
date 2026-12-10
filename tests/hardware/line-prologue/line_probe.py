"""Each kernel of L1_040's krn layer norm at 100 to the fourth on a GPU, from profiled calls: its best device time,
registers, the blocks a multiprocessor holds and its waves, then the host time to return and to finish over
isolated calls (the board's singles, without their flush).

argv: the element type (float32 or bfloat16)."""

import logging
import sys
import time
from functools import partial
from statistics import median

import ml_dtypes
import numpy as np

import krn
from krn import math
from krn.la import normalize
from krn.profile import Profiler

logging.basicConfig(level=logging.INFO, format="%(message)s")
TYPE = {"float32": np.float32, "bfloat16": ml_dtypes.bfloat16}[sys.argv[1]]
device = next(each for each in krn.devices() if each.kind == "gpu")
x = krn.tensor(np.random.default_rng(1).random((100, 100, 100, 100), dtype=np.float32).astype(TYPE), device=device)
scale = partial(math.rms, eps=1e-5)


def call() -> krn.Tensor:
    return normalize(x, 3, center=math.mean, scale=scale)


for _ in range(3):
    call()
device.sync()
best: dict[str, float] = {}
for _ in range(5):
    _, profile = Profiler.capture(call)
    for row in profile.efficiency().rows:
        best[row.name] = min(best.get(row.name, row.best_ms), row.best_ms)
        logging.info(
            "%s %s: %d blocks of %d threads, %d registers, %s an SM, %s waves, %.3f ms",
            sys.argv[1],
            row.name,
            row.blocks,
            row.block_threads,
            row.registers,
            row.resident_blocks,
            "?" if row.waves is None else f"{row.waves:.2f}",
            row.best_ms,
        )
logging.info("%s best device ms: %s", sys.argv[1], {name: round(ms, 4) for name, ms in best.items()})
returned, finished = [], []
for _ in range(30):
    device.sync()
    began = time.perf_counter_ns()
    y = call()
    returned.append(time.perf_counter_ns() - began)
    device.sync()
    finished.append(time.perf_counter_ns() - began)
    del y
logging.info(
    "%s: returns after %.1f us, finishes after %.1f us (medians of 30 isolated calls)",
    sys.argv[1],
    median(returned) / 1e3,
    median(finished) / 1e3,
)
