"""The host time of each step of a chunked `normalize` call, as L1_040 makes it, on two lines of 32,768 values (the
path of 100 to the fourth with little device work): each step repeated alone, the launches only enqueued."""

import logging
import time
from collections.abc import Callable
from functools import partial

import numpy as np

import krn
from krn import Blocks, math
from krn.la import normalize
from krn.la.lines import chunks
from krn.la.lines.forms import chunk_forms
from krn.la.lines.partials import allocate, chunk_sums
from krn.runtime.factories import empty

logging.basicConfig(level=logging.INFO, format="%(message)s")
REPEATS, BATCH = 400, 50
device = next(each for each in krn.devices() if each.kind == "gpu")
x = krn.tensor(np.random.default_rng(1).random((2, 1, 1, 32768), dtype=np.float32), device=device)
scale = partial(math.rms, eps=1e-5)
lines = x.reshape(-1, 32768)
out = empty(lines.shape, dtype=lines.dtype, device=device)
center_code, scale_kind = chunk_forms(math.mean, scale)
needs = chunks._needs(center_code, scale_kind)
plan = chunks._plan(2, 32768, 1, chunks.AFFINE, center_code, needs)
parts = allocate(lines, 2, plan.pieces)
launch = Blocks(2, plan.pieces, threads=chunks.LANES)


def timed(name: str, step: Callable[[], object]) -> None:
    for _ in range(10):
        step()
    device.sync()
    spent = 0
    for _ in range(REPEATS // BATCH):
        began = time.perf_counter_ns()
        for _ in range(BATCH):
            step()
        spent += time.perf_counter_ns() - began
        device.sync()
    logging.info("%7.2f us  %s", spent / REPEATS / 1e3, name)


timed("normalize", lambda: normalize(x, 3, center=math.mean, scale=scale))
timed("reshape to lines", lambda: x.reshape(-1, 32768))
timed("empty output", lambda: empty(lines.shape, dtype=lines.dtype, device=device))
timed("chunk_forms", lambda: chunk_forms(math.mean, scale))
timed("_needs", lambda: chunks._needs(center_code, scale_kind))
timed("_plan", lambda: chunks._plan(2, 32768, 1, chunks.AFFINE, center_code, needs))
timed("allocate parts", lambda: allocate(lines, 2, plan.pieces))
timed("Blocks", lambda: Blocks(2, plan.pieces, threads=chunks.LANES))
timed("chunk_sums launch", lambda: chunk_sums(lines, parts, plan, launch=launch))
timed("chunk_write launch", lambda: chunks.chunk_write(lines, parts, out, scale_kind, plan, launch=launch))
timed(
    "chunk_sums with a new plan",
    lambda: chunk_sums(lines, parts, chunks._plan(2, 32768, 1, chunks.AFFINE, center_code, needs), launch=launch),
)
timed("reshape back", lambda: out.reshape(2, 1, 1, 32768))
timed("device.sync", device.sync)
timed("repr of the plan", lambda: repr(plan))
timed("repr of the scale", lambda: repr(scale_kind))
timed("repr of T.f32(1.0)", lambda: repr(krn.T.f32(1.0)))
