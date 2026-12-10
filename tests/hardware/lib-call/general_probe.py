"""The host time of library calls that go through a `General` at the board's smallest sizes, on each device kind argv
names: a float32 sum over the last axis of 4 x 8, GM_02's `x.cumsum(axis=0)` of one and of 100 values, and
`lib.attention` at L1_097's smallest cell (4 x 32 heads x 1 query x 1,024 wide), each the best of five batches of
2,000 warm calls closed by one synchronize, and the General's `_site` alone for the sum.

argv: the device kinds, such as `gpu cpu`."""

import logging
import sys
import time
from collections.abc import Callable

import numpy as np

import krn
from krn import lib
from krn.compiler.ir import Reduction
from krn.lib.tensor_reduce import _along
from krn.runtime.host import Device

logging.basicConfig(level=logging.INFO, format="%(message)s")
CALLS = 2000
rng = np.random.default_rng(0)


def per_call[R](device: Device, run: Callable[[], R]) -> float:
    run()
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(CALLS):
            run()
        device.sync()
        best = min(best, (time.perf_counter() - start) / CALLS)
    return best * 1e6


def probe(device: Device) -> None:
    rows = krn.tensor(np.ones((4, 8), np.float32), device=device)
    one, hundred = (krn.tensor(rng.random(size).astype(np.float32), device=device) for size in (1, 100))
    q, k, v = (krn.tensor(rng.uniform(-1, 1, (4, 32, 1, 1024)).astype(np.float32), device=device) for _ in range(3))
    for name, run in (
        ("sum 4x8", lambda: rows.sum(axis=1)),
        ("site", lambda: _along._site(rows, Reduction.SUM, 1, False, out=rows.dtype)),
        ("cumsum 1", lambda: one.cumsum(axis=0)),
        ("cumsum 100", lambda: hundred.cumsum(axis=0)),
        ("attention", lambda: lib.attention(q, k, v)),
    ):
        logging.info("%s %s %.2f us", device.kind, name, per_call(device, run))


for kind in sys.argv[1:]:
    probe(next(each for each in krn.devices() if each.kind == kind))
