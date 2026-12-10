"""The host time of a launch whose kernel keeps raise sites against its twin that keeps none, as C2's block scan makes
them: each enqueued in batches, then synchronized. Before held failure buffers the first is replayed with a buffer
leased each call; after, both are held."""

import logging
import time
from collections.abc import Callable

import numpy as np

import krn
from krn import Blocks, Vector, block, grid, kernel, math, shared_array, thread
from krn import types as T

logging.basicConfig(level=logging.INFO, format="%(message)s")
REPEATS, BATCH = 4000, 100


@kernel
def checked[E: T.fp](x: Vector[E], out: Vector[T.i32]) -> None:
    s = shared_array(T.i32, 256)
    t = thread.index().x
    s[t] = math.floor(x[grid.thread_rank()].to(T.f32)).to(T.i32)
    block.sync()
    out[grid.thread_rank()] = s[t]


@kernel
def plain(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    s = shared_array(T.i32, 256)
    t = thread.index().x
    s[t] = x[grid.thread_rank()]
    block.sync()
    out[grid.thread_rank()] = s[t]


device = next(each for each in krn.devices() if each.kind == "gpu")
launch = Blocks(4, threads=256)
floats = krn.tensor(np.arange(1024, dtype=np.float32), device=device)
ints = krn.tensor(np.arange(1024, dtype=np.int32), device=device)
out = krn.empty(1024, dtype=T.i32, device=device)


def timed(name: str, step: Callable[[], None]) -> None:
    for _ in range(50):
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


for _ in range(3):
    timed("a kernel with raise sites", lambda: checked(floats, out, launch=launch))
    timed("its twin with none", lambda: plain(ints, out, launch=launch))
