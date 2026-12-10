"""Each call's seconds of the scan bodies held by themselves, the device waited for after each: a contest's view of
them. argv: the device kind and the vector's length."""

import logging
import sys
from time import perf_counter

import numpy as np

import krn
from krn.lib import tensor_scan
from krn.lib.held import Held

logging.basicConfig(level=logging.INFO, format="%(message)s")
device = next(each for each in krn.devices() if each.kind == sys.argv[1])
x = krn.tensor(np.ones(int(sys.argv[2]), dtype=np.float32), device=device)
bodies = {"cccl": tensor_scan.cccl_scan, "own": lambda s, a, p, e, r: tensor_scan.own_scan(s, a, s.dtype)}
for name, body in bodies.items():
    held = Held(body)
    series = []
    for _ in range(200):
        start = perf_counter()
        held(x, 0, False, False, False)
        device.sync()
        series.append((perf_counter() - start) * 1e6)
    slow = [(i, round(t)) for i, t in enumerate(series) if t > 3 * np.median(series)]
    logging.info("%s: median %.1f us, calls over 3x the median %s", name, np.median(series), slow[:20])
