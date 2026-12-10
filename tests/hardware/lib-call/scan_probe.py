"""The host time of GM_02's call, `x.cumsum(axis=0)` on a float32 device vector, at the board's decades on a GPU, beside
each body of the library's scan alone (krn's row scan and CUDA-Python's device scan) and the body the General kept;
then the profile of the General's calls at the smallest size.

argv: the `.prof` file the profile goes to."""

import cProfile
import logging
import sys
import time
from collections.abc import Callable

import numpy as np

import krn
from krn.lib.tensor_scan import cccl_scan, own_scan, scanned

logging.basicConfig(level=logging.INFO, format="%(message)s")
CALLS = 1000
device = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(1)


def per_call(run: Callable[[], object]) -> float:
    for _ in range(50):
        run()
    device.sync()
    start = time.perf_counter()
    for _ in range(CALLS):
        run()
    device.sync()
    return (time.perf_counter() - start) / CALLS * 1e6


for side in (1000000, 10000, 1000, 100, 10, 1):
    x = krn.tensor(rng.random(side).astype(np.float32), device=device)
    logging.info(
        "%d: cumsum %.1f us, own %.1f us, cccl %.1f us, kept %s",
        side,
        per_call(lambda x=x: x.cumsum(axis=0)),
        per_call(lambda x=x: own_scan(x, 0, x.dtype)),
        per_call(lambda x=x: cccl_scan(x, 0, False, False, False)),
        scanned.route(x, 0, False, False, False),
    )
profile = cProfile.Profile()
profile.enable()
for _ in range(CALLS):
    x.cumsum(axis=0)
device.sync()
profile.disable()
profile.dump_stats(sys.argv[1])
