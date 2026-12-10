"""A tile kernel launched at sizes on both sides of the device's grid limit along y, in one process and in the order
given: M1_async_copy_pipeline's `row_sums_staged` tiles 8 rows a block, so 100,000 rows are 12,500 blocks along y,
which an NVIDIA GPU launches, and 1,000,000 are 125,000, which it launches only folded onto x (the grid pass). A board
session runs the sizes smallest first, and board 12 refused the largest there while the size alone passed. Logs each
size's result against numpy, or its refusal.

argv: the rows of each call, in order. Run from a tree's root with `PYTHONPATH=tests/bench/harness/src:src:.`."""

import logging
import sys

import numpy as np

import krn
from krn import types as T
from krn.errors import TargetError
from tests.bench.M1_async_copy_pipeline._krn import row_sums_staged

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("grid-key")
COLUMNS = 16
device = next(each for each in krn.devices() if each.kind == "gpu")
for rows in map(int, sys.argv[1:]):
    host = np.random.default_rng(rows).uniform(0, 9, (rows, COLUMNS)).astype(np.float32)
    out = krn.zeros((rows, 8), dtype=T.i32, device=device)
    try:
        row_sums_staged(krn.tensor(host, device=device), out, 3)
    except TargetError as refused:
        log.info("%d rows on %s: refused: %s", rows, device.name, str(refused)[:160])
        continue
    wanted = np.floor(host).astype(np.int32).reshape(rows, COLUMNS // 8, 8).sum(axis=1)
    log.info("%d rows on %s: %s", rows, device.name, "right" if (out.numpy() == wanted).all() else "WRONG")
