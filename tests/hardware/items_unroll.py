"""The device time of two rank-4 `items` kernels over flash_attention's float32 scores of one size, the scaling and the
split into float16 halves that attention's products route ran before the softmax took them, for each items-a-thread
setting (`schedule.unroll`), to see whether a thread's prologue or its loop bounds them.

argv: the device kind, the queries (= keys), then the settings (`- 8 64 512`, `-` for the default). Run from a tree's
root with `PYTHONPATH=src`."""

import logging
import sys

import numpy as np

import krn
from krn import T, items, kernel
from krn.profile import profile_call
from krn.runtime.settings import configure


@kernel
def scaled(scores, scale: T.f32):
    for batch, head, row, key in items(scores):
        scores[batch, head, row, key] = scores[batch, head, row, key] * scale


@kernel
def split(weights, high, low):
    for batch, head, row, key in items(weights):
        weight = weights[batch, head, row, key]
        rounded = weight.to(high.dtype)
        high[batch, head, row, key] = rounded
        low[batch, head, row, key] = (weight - rounded.to(T.f32)).to(low.dtype)


logging.basicConfig(level=logging.INFO, format="%(message)s")
place, queries, *settings = sys.argv[1:]
n = int(queries)
device = next(each for each in krn.devices() if each.kind == place)
scores = krn.tensor(np.random.default_rng(1).uniform(-1, 1, (1, 2, n, n)).astype(np.float32), device=device)
high, low = (krn.empty(scores.shape, dtype=T.f16, device=device) for _ in range(2))
moved = 8 * 2 * n * n
for setting in settings:
    unroll = None if setting == "-" else int(setting)
    with configure(**{"schedule.unroll": unroll}):
        for name, call in (("scaled", lambda: scaled(scores, 0.125)), ("split", lambda: split(scores, high, low))):
            profile = profile_call(call, device=device, label=f"{name} unroll {setting}", calls=5)
            logging.info(
                "%s unroll %s: %.1f us a call, %.0f GB/s",
                name,
                setting,
                profile.steady.min_us,
                moved / profile.steady.min_us / 1e3,
            )
