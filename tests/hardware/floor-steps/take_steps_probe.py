"""Each step of a held launch's `take`, timed alone on the warm `each` call's held launch: the best mean of five batches
of 1,000 closed by one synchronize, so the steps' sum can be set beside the whole `take`.

argv: n."""

import logging
import sys
import time

import numpy as np

import krn
from krn import T, math
from krn.lib.maps import each, runs
from krn.runtime.launcher import record_launch_device

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("probe")
n = int(sys.argv[1])
device = next(gpu for gpu in krn.devices() if gpu.kind == "gpu")
held = krn.tensor(np.random.default_rng(1).standard_normal(n).astype(np.float32), device=device)
y = krn.empty(held.shape, dtype=held.dtype, device=device)


def sync() -> None:
    y.numpy()


def mean_call(call) -> float:
    for _ in range(50):
        call()
    sync()
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(1000):
            call()
        sync()
        best = min(best, (time.perf_counter() - start) / 1000 * 1e6)
    return best


log.info("each: %.2f us", mean_call(lambda: each(held, y, fn=math.cos, acc=T.f32)))
hot = runs._placed.hots[0]
pinned = hot._pinned
values = [None] * hot._count
for at, tensor, _ in hot._tensors:
    values[at] = tensor()
for at, value in hot._others:
    values[at] = value
values = tuple(values)
args, kwargs, launch = values, {}, hot._launch
operands = hot._replay.operands(values)
stream, name = pinned._stream, pinned._name


def locked() -> None:
    with hot._lock:
        pass


steps = {
    "take": lambda: hot.take(args, launch, kwargs),
    "_shaped": lambda: hot._shaped(values, launch, kwargs),
    "lock": locked,
    "_match": lambda: hot._match(values),
    "_current": hot._current,
    "replay.operands": lambda: hot._replay.operands(values),
    "require_open": hot._device.require_open,
    "stream.admit": lambda: hot._stream.admit(hot._name, operands),
    "record_launch_device": lambda: record_launch_device(hot._device),
    "pinned": lambda: pinned(operands),
    "driver call": pinned._launch,
    "produced": lambda: stream.produced(map(operands.__getitem__, pinned._written)),
    "keep_launch": lambda: stream.keep_launch(name, operands),
}
for label, step in steps.items():
    log.info("%-22s %.2f us", label, mean_call(step))
