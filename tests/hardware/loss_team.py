"""How a CPU maps the loss folder's `mean_of`, a sum over a whole matrix into one element, and what a call costs.

Board 13 has L1_094_mse_loss on Grace at 35.5 us a row of 32,768 from batch 10 to 10,000, one core's speed on 72
cores. This logs, for each CPU device and batch, `explain()`'s account of the kernel and the least time of 10 calls
beside NumPy's for the same sum, so the mapping and its price are read together.

argv: the batches (rows of 32,768 elements).
"""

import logging
import sys
import time

import numpy as np

import krn
from krn import T, kernel
from krn.lib.losses import mean_of

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("loss-team")
DIM = 32768
rng = np.random.default_rng(7)


@kernel
def squared_error(predictions, targets):
    difference = predictions - targets
    return difference * difference


def least(call) -> float:
    spans = []
    for _ in range(10):
        began = time.perf_counter_ns()
        call()
        spans.append(time.perf_counter_ns() - began)
    return min(spans) / 1e3


for device in (each for each in krn.devices() if each.kind == "cpu"):
    for batch in map(int, sys.argv[1:]):
        first = rng.uniform(-1, 1, (batch, DIM)).astype(np.float32)
        second = rng.uniform(-1, 1, (batch, DIM)).astype(np.float32)
        x, y = krn.tensor(first, device=device), krn.tensor(second, device=device)
        total = krn.empty(1, dtype=T.f32, device=device)
        scale = 1.0 / first.size

        def run(x=x, y=y, total=total, scale=scale) -> None:
            mean_of(x, y, total, scale, term=squared_error)
            total.numpy()

        run()
        reference = float(((first.astype(np.float64) - second) ** 2).mean())
        log.info(
            "batch %d: krn %.1f us, numpy %.1f us, relative error %.1e",
            batch,
            least(run),
            least(lambda first=first, second=second: np.square(first - second).mean()),
            abs(float(total.numpy()[0]) - reference) / reference,
        )
        log.info("%s", mean_of.explain(x, y, total, scale, term=squared_error))
