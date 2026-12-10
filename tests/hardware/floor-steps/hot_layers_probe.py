"""Where the warm `each` call's host time goes, layer by layer: the whole call, the held launch's `take`, the pinned
launch with its stream bookkeeping, and the bare driver call (`cuLaunchKernel` through cuda-python), each the best mean
of five batches of 1,000 closed by one synchronize.

argv: n."""

import ctypes
import logging
import sys
import time

import numpy as np

import krn
from krn import T, math
from krn.lib.maps import each, runs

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
call_args = hot_args = None
for name in ("_tensors", "_others", "_count", "_keys", "_launch", "_replay"):
    log.info("hot.%s = %s", name, getattr(hot, name))
pinned = hot._pinned
log.info("pinned %s, launch %s", type(pinned).__name__, type(pinned._launch).__name__)
values = [None] * hot._count
for at, tensor, _ in hot._tensors:
    values[at] = tensor()
for at, value in hot._others:
    values[at] = value
values = tuple(values)
args = values[: hot._count - len(hot._keys)]
kwargs = dict(zip(hot._keys, values[len(args) :], strict=True))
log.info("take: %.2f us", mean_call(lambda: hot.take(args, hot._launch, kwargs)))
operands = args if hot._replay is None else hot._replay.operands(values)
log.info("pinned launch with bookkeeping: %.2f us", mean_call(lambda: pinned(operands)))
log.info("bare driver call: %.2f us", mean_call(pinned._launch))

driver = ctypes.CDLL("libcuda.so.1")
launch_kernel = driver.cuLaunchKernel
launch_kernel.restype = ctypes.c_int
launch_kernel.argtypes = [ctypes.c_void_p, *[ctypes.c_uint] * 7, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
call = pinned._launch._call
raw = (int(call[0]), *call[1:8], int(call[8]), call[9], None)
log.info("ctypes driver call: %.2f us", mean_call(lambda: launch_kernel(*raw)))
typed = (
    ctypes.c_void_p(raw[0]),
    *map(ctypes.c_uint, raw[1:8]),
    ctypes.c_void_p(raw[8]),
    ctypes.c_void_p(raw[9]),
    None,
)
log.info("ctypes driver call on ctypes values: %.2f us", mean_call(lambda: launch_kernel(*typed)))
bare = driver.cuLaunchKernel
bare.restype = ctypes.c_int
log.info("ctypes driver call without argtypes: %.2f us", mean_call(lambda: driver.cuLaunchKernel(*typed)))
log.info("a Python call of nothing: %.2f us", mean_call(lambda: None))
