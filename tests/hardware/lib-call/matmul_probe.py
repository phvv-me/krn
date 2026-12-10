"""The host time of `lib.matmul` at L1_016's smallest decades on a GPU: the transposed view unplanned (the folder's
version), the plain operands unplanned, and a plan, each over warm calls closed by one synchronize; then the profile
of the transposed calls at the smallest side.

argv: the `.prof` file the profile goes to."""

import cProfile
import logging
import sys
import time

import numpy as np

import krn
from krn import lib

logging.basicConfig(level=logging.INFO, format="%(message)s")
CALLS = 2000
device = next(each for each in krn.devices() if each.kind == "gpu")
rng = np.random.default_rng(1)


def per_call(run) -> float:
    for _ in range(50):
        run()
    device.sync()
    start = time.perf_counter()
    for _ in range(CALLS):
        run()
    device.sync()
    return (time.perf_counter() - start) / CALLS * 1e6


for side in (100, 10, 1):
    a = krn.tensor(rng.random((side, side)).astype(np.float32), device=device)
    b = krn.tensor(rng.random((side, side)).astype(np.float32), device=device)
    plan = lib.plan_matmul(a.T, b)
    logging.info(
        "side %d: a.T @ b %.1f us, a @ b %.1f us, plan(a.T, b) %.1f us (%s), a.T alone %.2f us",
        side,
        per_call(lambda a=a, b=b: lib.matmul(a.T, b)),
        per_call(lambda a=a, b=b: lib.matmul(a, b)),
        per_call(plan),
        plan.algorithm,
        per_call(lambda a=a: a.T),
    )
profile = cProfile.Profile()
profile.enable()
for _ in range(CALLS):
    lib.matmul(a.T, b)
device.sync()
profile.disable()
profile.dump_stats(sys.argv[1])
