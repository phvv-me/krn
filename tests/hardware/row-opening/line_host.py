"""The library's short-line calls at the board's small sizes on one GPU, as L1_040, L1_023 and L1_024 call them: each
call's host time over batches of 100 enqueued calls, and its best and median wall over 200 isolated calls (a call, then
a synchronize: the board's singles without their flush).

argv: the element type (float32 or bfloat16)."""

import logging
import statistics
import sys
import time
from collections.abc import Callable
from functools import partial

import ml_dtypes
import numpy as np

import krn
from krn import math
from krn.la import log_softmax, normalize, softmax

logging.basicConfig(level=logging.INFO, format="%(message)s")
TYPE = {"float32": np.float32, "bfloat16": ml_dtypes.bfloat16}[sys.argv[1]]
device = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(1)


def held(shape: tuple[int, ...]) -> krn.Tensor:
    return krn.tensor(rng.random(shape, dtype=np.float32).astype(TYPE), device=device)


CALLS: dict[str, Callable[[], krn.Tensor]] = {}
for side in (1, 10):
    CALLS[f"layernorm {side}^4"] = partial(
        normalize, held((side,) * 4), 3, center=math.mean, scale=partial(math.rms, eps=1e-5)
    )
for side in (1, 10, 100):
    CALLS[f"softmax {side}^2"] = partial(softmax, held((side, side)))
    CALLS[f"log_softmax {side}^2"] = partial(log_softmax, held((side, side)))


def enqueued_us(call: Callable[[], krn.Tensor]) -> list[float]:
    samples = []
    for _ in range(7):
        device.sync()
        began = time.perf_counter_ns()
        for _ in range(100):
            call()
        samples.append((time.perf_counter_ns() - began) / 100 / 1e3)
    device.sync()
    return samples


def isolated_us(call: Callable[[], krn.Tensor]) -> list[float]:
    samples = []
    for _ in range(200):
        began = time.perf_counter_ns()
        call()
        device.sync()
        samples.append((time.perf_counter_ns() - began) / 1e3)
    return samples


for name, call in CALLS.items():
    for _ in range(5):
        call()
    device.sync()
    host, single = enqueued_us(call), isolated_us(call)
    logging.info(
        "%-18s host best %6.1f median %6.1f us; isolated best %6.1f median %6.1f us",
        name,
        min(host),
        statistics.median(host),
        min(single),
        statistics.median(single),
    )
