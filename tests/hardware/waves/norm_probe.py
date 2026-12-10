"""The launch efficiency of L1_040's krn layer norm at 100 to the fourth in float32 on a GPU, from one profiled call:
each kernel's blocks, the blocks a multiprocessor holds at once, its waves and the part of its last wave left idle."""

import logging
from functools import partial

import numpy as np

import krn
from krn import math
from krn.la import normalize
from krn.profile import Profiler

logging.basicConfig(level=logging.INFO, format="%(message)s")
device = next(each for each in krn.devices() if each.kind == "gpu")
x = krn.tensor(np.random.default_rng(1).standard_normal((100, 100, 100, 100)).astype(np.float32), device=device)


def call() -> krn.Tensor:
    return normalize(x, 3, center=math.mean, scale=partial(math.rms, eps=1e-5))


call()
device.sync()
_, profile = Profiler.capture(call)
report = profile.efficiency()
logging.info("%s compute units", report.sm_count)
for row in report.rows:
    logging.info(
        "%s: %d blocks of %d threads, %d registers, %s resident an SM, %s waves, %s%% of the last idle, best %.3f ms",
        row.name,
        row.blocks,
        row.block_threads,
        row.registers,
        row.resident_blocks,
        "?" if row.waves is None else f"{row.waves:.2f}",
        "?" if row.tail_waste_pct is None else f"{row.tail_waste_pct:.1f}",
        row.best_ms,
    )
