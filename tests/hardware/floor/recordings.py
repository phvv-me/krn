"""What each held function recorded after warm floor calls on one device kind: its replays' inputs, allocations and
views, launches with the slots each operand takes, and result slot. argv: the device kind."""

import gc
import logging
import sys
from functools import partial

import numpy as np

import krn
from krn import la, lib
from krn.lib.held import Held

logging.basicConfig(level=logging.INFO, format="%(message)s")
rng = np.random.default_rng(0)
device = next(each for each in krn.devices() if each.kind == sys.argv[1])


def tensor(*shape: int) -> krn.Tensor:
    return krn.tensor(rng.uniform(-1, 1, shape).astype(np.float32), device=device)


one, rows, left, column = tensor(1), tensor(4, 8), tensor(4, 4), tensor(4, 1)
for call in (
    partial(la.softmax, rows),
    partial(lib.matmul, left, column),
    partial(rows.sum, axis=1),
    partial(one.cumsum, axis=0),
):
    for _ in range(50):
        call()
device.sync()
for held in (each for each in gc.get_objects() if isinstance(each, Held) and each._calls):
    logging.info("%s: %d replays", getattr(held._function, "__qualname__", held._function), len(held._calls))
    for replay in held._calls:
        logging.info("- inputs %s, result %s", replay._inputs, replay._result)
        for made in replay._made:
            logging.info("- made %s", getattr(made, "shape", None) or f"view of slot {made.base} {made.view.shape}")
        for queued in replay._queued:
            logging.info("- launch %s, operands from slots %s", queued.hot._name, queued.fills)
